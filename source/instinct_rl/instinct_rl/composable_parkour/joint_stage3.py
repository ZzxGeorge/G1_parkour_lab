"""Stage 3 Joint uses the v1 physical events, success windows and command clock."""

import torch

from .joint_gait import GaitMonitor
from .transition_sampling import EDGE, GROUND, REF
from .transition_stage3 import APPROACH, PREPARE, CORE, FOLLOW, TransitionState


# These v1 terms already include dt. Everything else is a physical event,
# bounded progress increment or time cost and must survive the crossfade intact.
CONTROL = ("velocity", "yaw", "action_rate", "limits", "power")


class JointTransitionState(TransitionState):
    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer.sample_group, cfg.transition, dt, limits)
        self.buffer = buffer
        self.origin_z = origin_z
        self.robot_data = robot_data
        self.joint_config = joint_config
        self.fusion_rewards = cfg.fusion_loco_rewards_enabled
        self.gait = GaitMonitor(cfg.gait, self.group.device)
        self.warm_left = 0
        self.fade_ticks = max(1, round(cfg.gait.prepare_fade_s / dt))
        self.early_ticks = round(cfg.gait.early_recovery_s / dt)
        self.generation = torch.zeros_like(self.group)
        self.entry_tick = torch.zeros_like(self.group)
        self.g = torch.zeros_like(self.vx)
        self.amp_gate = torch.zeros_like(self.vx)
        self.amp_progress = torch.zeros_like(self.vx)
        self.on_top = torch.zeros_like(self.up)
        self.mixed = torch.zeros_like(self.up)
        self.nonwalk = torch.zeros_like(self.up)
        self.erem = None
        self.walk = None  # Bound after Isaac's command and action managers are initialized.

    @property
    def support_z(self):
        return self.origin_z + self.on_top * self.buffer.terrain.top

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        self.generation[ids] += 1
        self.entry_tick[ids] = 0
        self.mixed[ids] = False
        self.nonwalk[ids] = False
        self.g[ids] = 1.
        self.amp_gate[ids] = 1.
        self.amp_progress[ids] = 1.
        self.on_top[ids] = self.down[ids] | (self.loco[ids] & (starts.loco_type != GROUND))
        # Reset poses are known. Do not use stale link readings from the last episode.
        approach = ~self.loco[ids] & (starts.source != REF) & (-local_root[:, 0] > self.prepare[ids])
        self.keep[ids, 0] = ((self.loco[ids] & (starts.loco_type != EDGE)) | approach).float()
        if self.erem is not None:
            self.erem.reset(ids, self.buffer.group[ids], self.buffer.start_index[ids])

    def _update_support(self, s):
        # Retain the last support surface in flight. A pelvis crossing cannot switch
        # a surface, and straddling the two levels cannot produce flat-ground targets.
        upper = s.top_load.amax(1) >= self.limits.min_foot_n
        lower = s.ground_load.amax(1) >= self.limits.min_foot_n
        self.mixed.copy_(upper & lower)
        self.on_top.copy_(torch.where(upper ^ lower, upper, self.on_top))
        # unloaded includes knees and wrists on the ground, where *_top is always false.
        self.nonwalk.copy_(self.mixed | ~s.unloaded | s.hand_top.any(1) | s.knee_top.any(1))

    def _gate(self, s, command, forward):
        self._update_support(s)
        preparing = self.phase == PREPARE
        self.entry_tick.copy_(torch.where(preparing & (self.entry_tick == 0), self.tick, self.entry_tick))
        distance = (-s.root[:, 0] / self.prepare).clamp(0., 1.)
        decay = (1. - (self.tick - self.entry_tick) / self.fade_ticks).clamp(0., 1.)
        prep = torch.minimum(self.g, torch.minimum(distance, decay))
        gate = torch.where(preparing, prep, 1.)
        gate.masked_fill_(self.phase == CORE, 0.)
        gate = torch.where(self.recovered, (self.post_ticks / self.ramp).clamp_max(1.), gate)
        # LOCO has no climbing exemption. Keep the Fusion physical terms active
        # even when the same state is ineligible for tracking, AMP and walking BC.
        self.g.copy_(torch.where(self.loco, 1., gate.masked_fill(self.nonwalk, 0.)))

        # D learns from imperfect gait too. Actual progress scales positive reward
        # only, never the decision to keep a negative example.
        early = self.recovered & (self.post_ticks < self.early_ticks)
        self.amp_gate.copy_(gate.masked_fill(self.nonwalk | early | self.done, 0.))
        initial_wait = (command[:, 0] == 0.) & ~self.entered
        self.amp_progress.copy_(torch.where(self.loco | initial_wait | self.recovered, 1., forward))

    def _reward(self, s, command, error_xy, error_yaw, match, touch, cross, arrival, recover,
                completed, failed, regularizers):
        # Filter only the reward pulses. The v1 physical flags, EREM and metrics
        # still see the actual first crossing and first loaded foot independently.
        controlled = self.down & self.controlled & ~self.jumped
        exit_now = cross & controlled
        # Whichever event comes second completes the pair. Both pulses are
        # one-shot, so a simultaneous crossing and landing also pays just once.
        land_now = controlled & self.reached & (arrival | cross)
        super()._reward(s, command, error_xy, error_yaw, match, touch, exit_now,
                        (arrival & self.up) | land_now, recover, completed, failed, regularizers)

    def _finish_reward(self, terms, s, command, error_xy, error_yaw, forward, completed, failed):
        # Called once after v1 has advanced its physical flags and before auto-reset.
        self._gate(s, command, forward)
        invalid_loco = self.loco & self.nonwalk
        # JointWalk applies progress only to planar and yaw velocity tracking.
        tracking = self.amp_progress.masked_fill(invalid_loco, 0.)
        fusion, signals = self.walk(self.support_z, self.tick == 1, tracking)
        self.gait.record(self.loco & (self.loco_type != EDGE), command, error_xy, error_yaw, signals,
                         self.done, s.body_force >= self.cfg.body_contact_n)
        if self.fusion_rewards:
            # A near/REF reset can already be in PREPARE on step one. Apply the
            # same first-action exemption to the residual v1 fraction in that case.
            terms["action_rate"] = terms["action_rate"].masked_fill(self.tick == 1, 0.)
            for key in CONTROL:
                terms[key] = (1. - self.g) * terms[key]
            terms["fusion_control"] = torch.where(self.g > 0., self.dt * .70 * self.g * fusion, 0.)
        else:
            # The v1-control ablation must not pay for tracking while kneeling either.
            terms["velocity"].masked_fill_(invalid_loco, 0.)
            terms["yaw"].masked_fill_(invalid_loco, 0.)
        if self.erem is not None:
            terms["erem"] = self.erem.step(s, self.robot_data.joint_pos, s.knees, s.wrists, command,
                                           self.buffer.terrain.delta_h, completed, failed)
        self._record_reward(terms)

    def _keep_weights(self, s, trusted, failed):
        # Keep v1's trusted REF clock even when EREM selected a different online phase.
        super()._keep_weights(s, trusted, failed)
        x, y = s.root[:, :2].unbind(1)
        ordinary = self.keep[:, 0].bool()
        approaching = (~self.loco & (self.phase == APPROACH) & (self.source != REF)
                       & (-x > self.prepare))
        # After ascent the entrance is at x=0. Use the same four-sided
        # interior margin as ordinary platform walking before enabling BC.
        follow = (self.phase == FOLLOW) & (self.down | ((x > .55) & (x < 2.45) & (y.abs() < .95)))
        reliable = (s.gravity[:, 2] < -.85) & ~self.nonwalk & ~self.done
        self.keep[:, 0] = ((ordinary | approaching | follow) & reliable).float()
        self.keep[:, 1].masked_fill_(self.mixed | self.done, 0.)

    def warmup_remaining(self, count):
        self.warm_left = count

    def metrics(self):
        result = super().metrics()
        prefix = "Transition/reward/"
        result.setdefault(prefix + "fusion_control", 0.)
        result.setdefault(prefix + "erem", 0.)
        result[prefix + "v1_control"] = sum(result.get(prefix + k, 0.) for k in CONTROL)
        result.update(self.gait.finish(self.warmup, self.warm_left, self.selection() is not None))
        if self.erem is not None:
            result.update(self.erem.metrics())
        return result

    def balanced(self):
        return self.gait.passed

    def state_dict(self):
        return dict(super().state_dict(), gait=self.gait.state_dict())

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.gait.load_state_dict(state["gait"])
