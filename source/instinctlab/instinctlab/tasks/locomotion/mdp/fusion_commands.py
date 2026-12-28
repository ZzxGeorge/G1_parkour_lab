"""CmdV4 ordinary draws plus in-episode command changes for Fusion training."""

import math

import torch
from isaaclab.utils import configclass

from .amp_commands import AmpVelocityCommand, AmpVelocityCommandCfg


# Group numbers follow CmdV4. Mirroring swaps the signs of the lateral commands
# in the whole row, preserving the direct reversal in C. No joint targets here.
_PLANS = ((0, 5, 0, 6, -1), (0, 1, 0, 5, 0), (0, 6, 7, 2, 1))
_LENGTHS = (4, 5, 5)


class FusionVelocityCommand(AmpVelocityCommand):
    """One sequence coin flip per reset, with a separate clock per environment."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.sequence_fraction <= 1:
            raise ValueError("sequence_fraction must be in [0,1]")
        if (len(cfg.direction_mix) != 3 or min(cfg.direction_mix) < 0
                or not math.isclose(sum(cfg.direction_mix), 1.)):
            raise ValueError("Expected probabilities for slow, anchor and fast directional commands")
        lo, anchor, hi = cfg.direction_speeds
        if not 0 < lo < anchor < hi <= min(-cfg.ranges.lin_vel_x[0], -cfg.ranges.lin_vel_y[0],
                                            cfg.ranges.lin_vel_y[1]):
            raise ValueError("Invalid directional speeds for the configured envelope")
        for speeds, limit in ((cfg.sequence_direction_speed, hi),
                              (cfg.sequence_forward_speed, cfg.ranges.lin_vel_x[1]),
                              (cfg.sequence_yaw_speed, min(-cfg.ranges.ang_vel_z[0], cfg.ranges.ang_vel_z[1]))):
            if not 0 < speeds[0] <= speeds[1] <= limit:
                raise ValueError("Invalid sequence speed range")
        self.sequence = torch.full_like(self.group, -1)  # -1 ordinary, 0..2 A/B/C
        self.segment = self.sequence.clone()
        self.mirror = torch.zeros_like(self.group, dtype=torch.bool)
        self.duration_steps = torch.zeros_like(self.group)
        self.age_steps = torch.zeros_like(self.group)
        self._plans = self.group.new_tensor(_PLANS)
        self._lengths = self.group.new_tensor(_LENGTHS)
        start, move, turn = cfg.prepare_time, cfg.translation_time, cfg.turn_time
        intervals = ((start, move, cfg.pause_a, move, move),
                     (start, move, cfg.pause_b, move, cfg.stop_b),
                     (start, move, move, turn, move))
        # Integer inclusive endpoints give every segment its full number of actions.
        self._durations = (self.vel_command_b.new_tensor(intervals) / env.step_dt).round().long()
        if any(not env.step_dt <= a <= b < math.inf for row in intervals for a, b in row):
            raise ValueError("Invalid Fusion segment duration")
        self._feet = None
        self._pending = None
        self._samples = []
        self._progress = torch.zeros_like(self.time_left)
        self._second = round(1.0 / env.step_dt)

    def _resample(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = self._ids[env_ids]
        if not len(env_ids):
            return
        # Preserve all CmdV4 draws except the magnitude of pure backward/lateral motion.
        super()._resample(env_ids)
        self.age_steps[env_ids] = 0
        reset = self._event[env_ids] == 1
        r = torch.rand((len(env_ids), 8), device=self.device)
        lo, anchor, hi = self.cfg.direction_speeds
        p_low, p_anchor, _ = self.cfg.direction_mix
        mag = torch.where(r[:, 0] < p_low, lo + (anchor - lo) * r[:, 1],
                          torch.where(r[:, 0] < p_low + p_anchor, anchor, anchor + (hi - anchor) * r[:, 1]))
        ordinary = self.vel_command_b[env_ids]
        group = self.group[env_ids]
        directional = (group == 5) | (group == 6) | (group == 7)
        ordinary = torch.where(directional[:, None], ordinary.sign() * mag[:, None], ordinary)
        self._apply_sequence(env_ids, ordinary, group, reset, r)

    def _apply_sequence(self, env_ids, ordinary, group, reset, r):
        if self.cfg.sequence_fraction == 0.0:
            self.vel_command_b[env_ids] = ordinary
            return

        seq = torch.where(reset, torch.where(r[:, 2] < self.cfg.sequence_fraction, (3*r[:, 3]).long(), -1),
                          self.sequence[env_ids])
        stage = torch.where(reset, 0, self.segment[env_ids] + 1)
        active = (seq >= 0) & (stage < self._lengths[seq])
        self.sequence[env_ids] = torch.where(active, seq, -1)
        self.segment[env_ids] = torch.where(active, stage, -1)
        mirror = torch.where(reset, r[:, 4] < .5, self.mirror[env_ids])
        self.mirror[env_ids] = mirror

        # Out-of-range stage means the plan has finished. Keep the CmdV4 draw
        # and its ordinary hold time until the next genuine episode reset.
        stage = stage.clamp_max(4)
        kind = self._plans[seq, stage]
        kind = torch.where(mirror & ((kind == 6) | (kind == 7)), 13 - kind, kind)
        low, high = self._durations[seq, stage].unbind(-1)
        count = low + (r[:, 5] * (high - low + 1)).long()
        self.duration_steps[env_ids] = torch.where(active, count, 0)
        self.time_left[env_ids] = torch.where(active, count * self._env.step_dt, self.time_left[env_ids])

        def draw(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * r[:, 6]

        linear = draw(self.cfg.sequence_direction_speed)
        yaw = draw(self.cfg.sequence_yaw_speed) * torch.where(r[:, 7] < .5, -1., 1.)
        cmd = torch.stack((
            (kind == 1) * draw(self.cfg.sequence_forward_speed) - (kind == 5) * linear,
            (kind == 6) * linear - (kind == 7) * linear,
            (kind == 2) * yaw,
        ), dim=-1)
        self.vel_command_b[env_ids] = torch.where(active[:, None], cmd, ordinary)
        group = torch.where(active, kind, group)
        self.group[env_ids] = group
        self.is_standing_env[env_ids] = group == 0

    def set_keyboard_command(self, velocity):
        """Keep the Play arrows and rewards on the same command as the actor."""
        self.vel_command_b.copy_(velocity)
        # A random standing draw or timer expiry would replace the command
        # during compute(), before the next visualization callback.
        self.is_standing_env.zero_()
        self.time_left.fill_(math.inf)

    def compute(self, dt):
        # Isaac calls this after reward and any auto-reset, before the next obs.
        advanced = self._last_reset != self._env.common_step_counter
        if self._pending is not None:
            self._record_outcome(advanced)
        self.age_steps += advanced
        # Avoid a float32 residual in Isaac's countdown costing an extra action.
        self.time_left.masked_fill_((self.segment >= 0) & (self.age_steps >= self.duration_steps), 0.)
        super().compute(dt)

    def curriculum_state_dict(self):
        state = super().curriculum_state_dict()
        fields = ("sequence_fraction", "group_probabilities", "direction_mix", "direction_speeds",
                  "sequence_direction_speed", "sequence_forward_speed", "sequence_yaw_speed",
                  "prepare_time", "translation_time", "turn_time", "pause_a", "pause_b", "stop_b", "support_force")
        state["fusion_commands"] = {k: getattr(self.cfg, k) for k in fields}
        ranges = self.cfg.ranges
        state["fusion_commands"]["ranges"] = tuple(map(tuple, (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)))
        return state

    def load_curriculum_state_dict(self, state):
        # Only the ordinary timer depends on progress. Never redraw a segment
        # or change the first command after matching a fresh scene to an RSI pose.
        sequence_time = self.time_left.clone()
        super().load_curriculum_state_dict(state)
        self.time_left.copy_(torch.where(self.sequence >= 0, sequence_time, self.time_left))
        self._samples.clear()
        self._pending = None

    def record_sent(self, command):
        """Pair the consumed command and pre-action support with its next valid velocity."""
        super().record_sent(command)
        self._pending = (self.sequence * 5 + self.segment, self.age_steps.clone(),
                         self.duration_steps.clone(), self._support())

    def _support(self):
        sensor = self._env.scene.sensors["contact_forces"]
        if self._feet is None:
            names = ("left_ankle_roll_link", "right_ankle_roll_link")
            self._feet = [sensor.body_names.index(name) for name in names]
        contact = sensor.data.net_forces_w[:, self._feet, 2] > self.cfg.support_force
        return contact[:, 0].long() + 2 * contact[:, 1].long()

    def _record_outcome(self, valid):
        code, age, duration, support = self._pending
        self._pending = None
        command = self._sent[-1][-1]
        data = self._env.scene["robot"].data
        vx, vy = data.root_lin_vel_w[:, :2].unbind(-1)
        c, s = data.heading_w.cos(), data.heading_w.sin()
        along = (c*vx + s*vy) * command[:, 0].sign() + (c*vy - s*vx) * command[:, 1].sign()
        turning = data.root_ang_vel_w[:, 2] * command[:, 2].sign()
        # Stand reports planar path length, pivot signed radians, translation
        # signed metres. Segments shorter than one second report the full segment.
        value = torch.where(command[:, 2] != 0, turning, along)
        value = torch.where((command == 0).all(-1), torch.hypot(vx, vy), value)
        self._progress.masked_fill_(age == 0, 0.)
        self._progress.add_(value.nan_to_num() * self._env.step_dt)
        current = self._support()
        masks = torch.stack((
            age == 0, valid & (age + 1 == duration), ~valid & self._env.reset_time_outs,
            ~valid & self._env.reset_terminated & ~self._env.reset_time_outs,
            valid & (age + 1 == duration.clamp_max(self._second)), valid, current == 0,
            (support == 0) & (current == 3) & (self._last_reset != self._env.common_step_counter - 1),
        ), dim=-1)
        self._samples.append((code, support, masks, self._progress.clone()))

    def rollout_stats(self):
        stats = super().rollout_stats()
        if not self._samples:
            return stats
        code, support, flags, progress = (torch.cat(entries) for entries in zip(*self._samples))
        self._samples.clear()
        started, finished, timeout, fall, measured, valid, air, landed = flags.unbind(-1)
        active = code >= 0
        seq = code.clamp_min(0) // 5
        last = (code % 5 + 1 == self._lengths[seq])
        passed = active & finished & last
        aborted = active & (timeout | fall)
        ended = (passed | aborted).sum().clamp_min(1)
        draws = active & started & (code % 5 == 0)
        results = {
            "starts": draws.sum(), "step_fraction": active.float().mean(),
            "segments_complete": (active & finished).sum(), "complete": passed.sum(),
            "timeouts": (active & timeout).sum(), "falls": (active & fall).sum(),
            "interrupted_fraction": aborted.sum() / ended,
            "timeout_fraction": (active & timeout).sum() / ended, "fall_fraction": (active & fall).sum() / ended,
            "air_fraction": (valid & air).sum() / valid.sum().clamp_min(1),
            "sync_landing_per_s": (valid & landed).sum() / (valid.sum().clamp_min(1) * self._env.step_dt),
        }
        for i, name in enumerate(("air", "left", "right", "double")):
            results["incoming_" + name] = (started & active & (code % 5 != 0) & (support == i)).sum()
        # One segmented reduction instead of indexing variable-size masks per stage.
        bins = code.clamp_min(0)
        sums = progress.new_zeros(15).scatter_add_(0, bins, (active & measured) * progress)
        counts = progress.new_zeros(15).scatter_add_(0, bins, (active & measured).float())
        for i, name in enumerate("ABC"):
            results[f"{name}/starts"] = (draws & (seq == i)).sum()
            for j in range(_LENGTHS[i]):
                k = 5*i+j
                results[f"{name}/s{j}_progress"] = sums[k] / counts[k].clamp_min(1)
                results[f"{name}/s{j}_count"] = counts[k]
        stats.update({"Sequence/" + k: v.float() for k, v in results.items()})
        return stats


@configclass
class FusionVelocityCommandCfg(AmpVelocityCommandCfg):
    class_type: type = FusionVelocityCommand
    sequence_fraction: float = .25
    direction_mix: tuple[float, float, float] = (.5, .25, .25)
    direction_speeds: tuple[float, float, float] = (.15, .5, .7)
    sequence_direction_speed: tuple[float, float] = (.2, .6)
    sequence_forward_speed: tuple[float, float] = (.4, 1.)
    sequence_yaw_speed: tuple[float, float] = (.5, 1.2)
    prepare_time: tuple[float, float] = (1.5, 2.5)
    translation_time: tuple[float, float] = (2., 3.)
    turn_time: tuple[float, float] = (1., 2.)
    pause_a: tuple[float, float] = (1., 2.)
    pause_b: tuple[float, float] = (.5, 1.5)
    stop_b: tuple[float, float] = (1., 1.)
    support_force: float = 10.
