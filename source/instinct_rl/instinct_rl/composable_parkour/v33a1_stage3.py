"""Stage 3 V3.3-A.1. Add one physical straight-walking objective to V3.2.1."""

from dataclasses import dataclass, field

import torch

from .transition_sampling import EDGE, PLATFORM
from .v321_stage3 import V321Settings, V321State
from .v33a1_commands import LongStraightCfg
from .v33a1_drift import DriftCfg, HeadingDrift


@dataclass
class V33A1Settings(V321Settings):
    drift: DriftCfg = field(default_factory=DriftCfg)
    long_straight: LongStraightCfg = field(default_factory=LongStraightCfg)


class V33A1State(V321State):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.drift = HeadingDrift(self.v3.drift, self.dt, self.vx)
        self.segment_changed = torch.zeros_like(self.loco)
        self.last_cmd = torch.zeros_like(self.entry_command)

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        # reset_transition has already written the new root. Do not mix the
        # edge-relative reference heading with the measured world heading.
        data = self.robot_data
        self.drift.reset(ids, data.heading_w[ids], data.root_link_pos_w[ids, :2])
        self.segment_changed[ids] = True

    def advance(self, s, top, heading, measured, command, regularizers):
        # The physical recovery decision itself belongs to CORE. Require valid
        # walking at both ends of the action, including after support is updated.
        walk = self.reliable & ~(self.started & ~self.recovered)
        ended = super().advance(s, top, heading, measured, command, regularizers)
        walk &= self.reliable & ~(self.loco & (self.loco_type == EDGE)) & (s.body_force < self.cfg.body_contact_n)

        # A platform plan is continuously reprojected into body axes. A changed
        # projection is not a new segment. True LOCO draws are marked even when
        # the new speed equals the old one. Skills use their published commands.
        self.segment_changed |= ((command != self.last_cmd).any(1)
                                 & ~(self.loco & (self.loco_type == PLATFORM)))
        data = self.robot_data
        penalty = self.drift.step(command, walk, self.segment_changed, data.heading_w,
                                  data.root_link_pos_w[:, :2], measured[:, 2])
        # This is a net per-step return. transition_reward exposes reward/dt
        # to RewardManager, which multiplies by dt again. AMP is added by PPO.
        self.reward.add_(penalty.sum(0))
        self.last_cmd.copy_(command)
        self.segment_changed.zero_()
        return ended

    def metrics(self):
        result = super().metrics()
        result.update(self.drift.metrics())
        return result
