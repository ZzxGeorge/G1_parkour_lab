"""Stage 3M.1. Disjoint C.2 and Step35 batches, one physical step and one Actor."""

from types import SimpleNamespace

import torch

from .stage2m1_scene import merge_step
from .stage3m1_config import TASKS
from .stage3m1_metrics import StepMonitor
from .stage3m1_rewards import AlignRates, step_reward
from .transition_match import EdgeState
from .v33c2_stage3 import V33C2State


class Prefix:
    """Live row views for Isaac data and command buffers. Never slice shared lookup tables."""

    def __init__(self, source, stop):
        self.source, self.stop = source, stop

    def __getattr__(self, name):
        value = getattr(self.source, name)
        return value[:self.stop] if torch.is_tensor(value) and not name.startswith("_") else value


class Stage3M1State:
    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config, *, c2_type=V33C2State):
        self.buffer, self.step = buffer, buffer.step35
        self.group = self.task_group = g = buffer.task_group
        self.offset = n = buffer.offset
        self.fractions = tuple(cfg.task_fractions)
        self.cfg, self.v3, self.dt = cfg.transition, cfg.v3, dt
        self.joint_config = joint_config
        self.loco, self.up = g == 0, (g == 1) | (g == 3)
        self.depth, self.span = buffer.terrain.depth, buffer.terrain.span
        # The compact C.2 state cannot see, reset, score or count a single Step35 row.
        old = SimpleNamespace(sample_group=g[:n], terrain=Prefix(buffer.terrain, n),
                              task_group=g[:n], plan=buffer.plan, cache=buffer.cache,
                              edge_origin=buffer.edge_origin[:n], edge_basis=buffer.edge_basis[:n],
                              link_of_interests=buffer.link_of_interests,
                              isaac_joint_names=buffer.isaac_joint_names, start_index=buffer.start_index[:n])
        c = self.c2 = c2_type(old, cfg, dt, limits, origin_z[:n], Prefix(robot_data, n), joint_config)
        buffer.heights, buffer.sizes, buffer.up_ik = old.heights, old.sizes, old.up_ik
        c.walk = self._walk
        self.stats = c.stats
        self.draw, self.fit_ref_noise = c.draw, c.fit_ref_noise
        self.set_warmup, self.warmup_remaining = c.set_warmup, c.warmup_remaining
        self.balanced = c.balanced
        self.monitor = StepMonitor()
        self.changed = False
        self.saved_rsi = None
        self.reward = origin_z.new_zeros(len(g))
        self.walk_scale = origin_z.new_ones(len(g), 1)
        self.tick = torch.zeros_like(g)
        self.loco_type = torch.zeros_like(g)
        self.walk = None  # JointWalk is installed after the Isaac managers have loaded.
        # V3.1 PPO reads these diagnostic tensors directly. Keep the prefix live;
        # the suffix never qualifies for Climb58 trust, replay or skill BC.
        for name in ("core_ticks", "core_duration", "root_error", "joint_rmse", "core_timeout",
                     "just_recovered", "keep", "amp_gate", "amp_progress", "generation"):
            source = getattr(c, name)
            full = source.new_zeros((len(g), *source.shape[1:]))
            full[:n].copy_(source)
            setattr(self, name, full)
            setattr(c, name, full[:n])
        self.core_duration[n:] = 1
        self.amp_progress[n:] = 1.

    def reset(self, ids, starts, local_root, heading):
        self.c2.reset(ids, starts, local_root, heading)
        self.loco_type[ids] = self.c2.loco_type[ids]
        self.tick[ids] = 0

    @property
    def support_z(self):
        if self.step is None:
            return self.c2.support_z
        return torch.cat((self.c2.support_z, self.step.support_z))

    def publish_step(self):
        k, step = slice(self.offset, None), self.step
        self.amp_gate[k] = step.amp_gate
        self.keep[k, 0] = step.walking & step.reliable
        self.walk_scale[k, 0] = step.walk_bc

    def decision_state(self):
        c, s = self.c2, self.step
        old = torch.cat((c.entry_command, c.source[:, None], c.core[:, None]), 1)
        if s is None:
            return old
        return torch.cat((old, torch.cat((s.entry_command, s.source[:, None], (~s.walking)[:, None]), 1)))

    def privileged(self, velocity):
        # Same 16 privileged slots as V3. Include the five-way task ID. The
        # Step35 phase, fractional clock and entry command are never Actor inputs.
        c, s = self.c2, self.step
        remaining = torch.where(c.recovered, c.post_length-c.post_ticks, c.deadline-c.tick)
        clock = (c.core_ticks / c.core_duration).clamp_max(1.)
        old = torch.cat((c.xy, c.heading.cos()[:, None], c.heading.sin()[:, None], c.loads / 300.,
                         c.core[:, None], clock[:, None], c.entry_command, c.group[:, None],
                         remaining[:, None]*self.dt), 1)
        if s is not None:
            frames = (s.end_index - s.start_index).clamp_min(1)
            progress = ((s.frame - s.start_index) / frames).clamp(0., 1.)
            remaining = torch.where(s.recovered, s.post_length-s.follow_steps,
                                    s.core_duration-s.local_steps+s.grace-s.recovery_ticks)
            current = torch.cat((s.xy, s.heading.cos()[:, None], s.heading.sin()[:, None], s.loads / 300.,
                                 s.phase[:, None], progress[:, None], s.entry_command,
                                 self.group[self.offset:, None], remaining[:, None]*self.dt), 1)
            old = torch.cat((old, current))
        return torch.cat((velocity, old), 1)

    def _walk(self, support, first, valid, *, gate_bonuses):
        # C.2 calls this after classifying its contacts. Evaluate the Fusion
        # contract exactly once for both batches, with the outgoing Step35 gate.
        n, row = self.offset, self.outgoing
        if row is None:
            return self.walk(support, first, valid, gate_bonuses=gate_bonuses)
        rates, signals = self.walk(
            torch.cat((support, row["support_z"])), torch.cat((first, row["episode_step"] == 1)),
            torch.cat((valid, row["reliable"].float())), gate_bonuses=gate_bonuses, adjust=self.align,
        )
        self.step_rates = rates[n:]
        return rates[:n], {key: val[:n] for key, val in signals.items()}

    def advance(self, state, top, heading, measured, command, regularizers, *, step_result=None):
        """One outgoing transaction, before either motion buffer can auto-reset."""
        n, c = self.offset, self.c2
        done = torch.empty_like(self.loco)
        self.outgoing = None
        if step_result is not None:
            done[n:], row = step_result
            # The inherited V3.1 timeout mask suppresses bootstrap if a wrapper
            # reports a time limit on the same action as a physical failure.
            self.core_timeout[n:] = row["failed"] | row["aux_support"]
            self.tick[n:] = row["episode_step"]
            self.outgoing = row
            self.align = AlignRates(n, row["beta"], heading[n:], measured[n:], command[n:],
                                    aux_contacts=row.get("align_aux_contacts"))
        if n:
            old = EdgeState(**{k: v[:n] if v is not None else None for k, v in vars(state).items()})
            done[:n] = c.advance(old, top[:n], heading[:n], measured[:n], command[:n],
                                 tuple(a[:n] for a in regularizers))
            self.reward[:n] = c.reward
            self.tick[:n] = c.tick
        if self.buffer.plan is not None:
            info = dict(task_group=self.group, heading=heading, measured=measured, command=command.clone())
            if n:
                for key, value in c.step_info.items():
                    if key != "task_group":
                        info[key] = value.new_zeros(len(done))
                        info[key][:n] = value
            if self.outgoing is not None:
                merge_step(info, self.outgoing, n)
            self.step_info = info
        elif self.outgoing is not None:
            if not n:
                self._walk(c.support_z, c.tick == 1, c.reliable.float(), gate_bonuses=True)
            self.reward[n:] = step_reward(row, self.step_rates, tuple(a[n:] for a in regularizers),
                                          self.cfg.rewards, self.v3, self.dt)
            self.monitor.record(self.step.down, done[n:], row)
        return done

    def metrics(self):
        log = self.c2.metrics() if self.offset else {}
        if self.step is not None:
            log.update(self.step.rsi.update())
            log.update(self.monitor.finish())
        log["Stage3M1/layout/changed_on_resume"] = float(self.changed)
        for name, ratio in zip(TASKS, self.fractions):
            log["Stage3M1/layout/"+name] = ratio
        return log

    def selection(self):
        return None  # V3's three-way selection window is not a five-way score.

    def state_dict(self):
        return dict(c2=self.c2.state_dict(), task_fractions=self.fractions,
                    rsi=self.step.rsi.state_dict() if self.step is not None else self.saved_rsi,
                    recovery_windows=[v.clone() for v in self.monitor.windows])

    def load_state_dict(self, state):
        self.changed = tuple(state["task_fractions"]) != self.fractions
        if not self.changed:
            self.c2.load_state_dict(state["c2"])
            self.monitor.windows = [t.cpu() for t in state["recovery_windows"]]
        else:
            print("[3M.1] New task fractions. Restarting evaluation windows, retaining RSI bins.")
        self.saved_rsi = state["rsi"]
        if self.step is not None and self.saved_rsi is not None:
            self.step.rsi.load_state_dict(self.saved_rsi)
