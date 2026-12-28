"""Long ground trials with the original V3.1 skill clock and physics."""

from dataclasses import dataclass, field

import torch

from .transition_sampling import GROUND
from .transition_stage3 import TransitionState
from .v31_stage3 import V31Settings, V31State
from .v32_commands import V32CommandCfg
from .v32_metrics import V32Metrics
from .v32_walk import WalkBCCfg


@dataclass
class V32Settings(V31Settings):
    ground_timeout_s: float = 16.
    loco: V32CommandCfg = field(default_factory=V32CommandCfg)
    walk_bc: WalkBCCfg = field(default_factory=WalkBCCfg)


class V32State(V31State):
    metrics_type = V32Metrics

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        self.group_deadline = self.deadline.clone()
        self.ground_steps = round(self.v3.ground_timeout_s / dt)
        self.command_stats = None
        self.baseline_remaining = 0

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        # Write both branches. A former ground row can draw a short platform trial.
        ground = self.loco[ids] & (starts.loco_type == GROUND)
        self.deadline[ids] = torch.where(ground, self.ground_steps, self.group_deadline[ids])

    def _record_locomotion(self, command, error_xy, error_yaw, signals, fall):
        self.stats.record_locomotion(self, command, error_xy, error_yaw, signals, fall)

    def _record_outcome(self, s, core, tracked, ref, recover, finish, completed, fall, wrong):
        super()._record_outcome(s, core, tracked, ref, recover, finish, completed, fall, wrong)
        if self.command_stats is not None:
            self.command_stats.record_step(fall, wrong)

    def metrics(self):
        # Only the gait monitor can need a new baseline. PPO and the skill
        # promotion windows are live from iteration zero, even during this period.
        result = TransitionState.metrics(self)
        collecting = self.baseline_remaining > 0
        result.update(self.gait.finish(collecting, self.baseline_remaining, self.selection() is not None))
        if collecting:
            self.baseline_remaining -= 1
        result["V32/gait/baseline_remaining"] = self.baseline_remaining
        if self.command_stats is not None:
            result.update(self.command_stats.rollout_metrics())
        return result

    def state_dict(self):
        return dict(super().state_dict(), baseline_remaining=self.baseline_remaining)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.baseline_remaining = state["baseline_remaining"]
