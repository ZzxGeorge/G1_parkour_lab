"""Ground-only episode starts for Stage 3 V3.3-A.1."""

from dataclasses import dataclass

import torch

from .transition_sampling import GROUND
from .v32_commands import CommandCoverage


@dataclass
class LongStraightCfg:
    # Draw once at Ground reset. After either special prefix, return to V3.2.1.
    probabilities: tuple = (.70, .20, .10)  # original, long straight, turn then straight
    speed: tuple = (.4, 1.2)
    anchors: tuple = (.5, .8, 1., 1.2)
    anchor_fraction: float = .5
    duration_s: tuple = (6., 12.)
    turn_s: tuple = (1., 2.)
    turn_rate: tuple = (.30, 1.57)
    forward_turn_fraction: float = .5


class LongCommandCoverage(CommandCoverage):
    """Only count first actions, including neither wrapper redraws nor subsequent segments."""

    def __init__(self, term):
        super().__init__(term)
        self.counts = term.group.new_zeros(3)

    def record_step(self, fall, wrong):
        super().record_step(fall, wrong)
        term = self.term
        s = term.stage
        start = s.loco & (s.loco_type == GROUND) & (s.tick == 1)
        dedicated = start & (term.sequence < 0)
        self.counts.add_(torch.stack((start.sum(), (dedicated & (term.segment == 1)).sum(),
                                     (dedicated & (term.segment == 0)).sum())))

    def rollout_metrics(self):
        total, straight, turn = self.counts.clone().unbind()
        self.counts.zero_()
        return {
            **super().rollout_metrics(),
            "V33A1/ground_start_count": total,
            "V33A1/long_straight_count": straight,
            "V33A1/turn_to_straight_count": turn,
            "V33A1/long_straight_sample_fraction": straight / total.clamp_min(1),
            "V33A1/turn_to_straight_sample_fraction": turn / total.clamp_min(1),
        }
