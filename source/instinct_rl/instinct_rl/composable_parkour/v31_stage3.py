"""Stage 3 V3.1. Keep V3's action and clock order, bound stalled climbs."""

from dataclasses import dataclass, field
import math

import torch

from .v3_stage3 import V3ReferenceCfg, V3Settings, V3State
from .v31_metrics import V31Metrics
from .v31_reference import V31Reference


@dataclass
class V31ReferenceCfg(V3ReferenceCfg):
    up_edge_tracking_enabled: bool = True
    up_edge_tracking_alpha: float = .5


@dataclass
class V31Settings(V3Settings):
    reference: V31ReferenceCfg = field(default_factory=V31ReferenceCfg)
    up_core_timeout_enabled: bool = True
    up_core_grace_s: float = .5
    up_early_entry: bool = False

    def __post_init__(self):
        self.configure_entry()

    def configure_entry(self):
        # One ablation switch selects both geometry and the original 60 Hz frame.
        self.trigger_m = (.58 if self.up_early_entry else .40, .20)
        self.reference.source_windows = ((78 if self.up_early_entry else 90, 250), (290, 350))


class V31State(V3State):
    metrics_type = V31Metrics
    reference_type = V31Reference

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        self.grace_ticks = math.ceil(self.v3.up_core_grace_s / dt)
        self.root_error = torch.zeros_like(self.vx)
        self.joint_rmse = torch.zeros_like(self.vx)
        # These two outgoing events are consumed by PPO *after* Isaac's automatic
        # reset. Overwrite all rows once per advance(), never in reset().
        self.just_recovered = torch.zeros_like(self.loco)
        self.core_timeout = torch.zeros_like(self.loco)

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        self.stats.reset(ids)

    def _trusted(self, index):
        trusted, root, joints = self.reference.bc_diagnostics(
            index, self.root, self.robot_data.joint_pos, self.buffer.terrain.delta_h
        )
        self.root_error.copy_(root)
        self.joint_rmse.copy_(joints)
        return trusted

    def _failure(self, core, recover, fall, wrong):
        physical = fall | wrong
        # _transfer has already evaluated the last allowed physical step.
        expired = self.core_ticks >= self.core_duration + self.grace_ticks
        self.core_timeout.copy_(self.up & core & expired & ~recover & ~physical & self.v3.up_core_timeout_enabled)
        return physical | self.core_timeout

    def _record_outcome(self, s, core, tracked, ref, recover, finish, completed, fall, wrong):
        self.just_recovered.copy_(recover)
        self.stats.record_up(self, s, core, tracked, ref, recover, finish, completed, fall, wrong, self.core_timeout)
