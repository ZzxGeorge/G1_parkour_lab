"""Stage 3 joint training helpers. None of these controls are part of deployment."""

import torch

from instinct_rl.amp_features import AMP_POLICY_TERMS
from instinct_rl.amp_fusion.learner import WindowHistory
from .height_stage2 import STUDENT_TERMS


# joint_state: clean Fusion state (35), torso height above support, gate, episode id,
# and the incoming transition's effective progress factor. Only the last is a rate multiplier.
SENSOR_HEIGHT, GATE, GENERATION, PROGRESS = range(35, 39)
JOINT_STATE_WIDTH = 39


def walking_input(raw, sensor_height):
    """Rebuild the 368-D teacher observation from the current decision, before any RMS."""
    scan = (sensor_height[:, None] - .5).clamp(-1., 1.).expand(-1, AMP_POLICY_TERMS[0][1])
    parts = raw.split([width * frames for _, width, frames in STUDENT_TERMS], dim=-1)
    current = [part[:, -width:] for part, (_, width, _) in zip(parts[1:], STUDENT_TERMS[1:], strict=True)]
    return torch.cat((scan, *current), 1)


def keep_losses(mean, targets, mask):
    """Independent, valid-sample means. Extra unlabeled rows do not dilute either loss."""
    errors = (mean - targets).square().mean(-1, keepdim=True)
    return (errors * mask).sum(0) / mask.sum(0).clamp_min(1.)


@torch.no_grad()
def grouped_advantages(storage, rows, enabled):
    """Keep GAE targets intact and normalize over time and environments within each group."""
    n = storage.step
    raw = storage.returns[:n] - storage.values[:n]
    advantages = storage.advantages[:n]
    stats = {}
    names = ("loco", "up", "down")
    if len(rows) == 5:
        names += ("step35_up", "step35_down")
    for name, ids in zip(names, rows, strict=True):
        prefix = "Transition/advantage/" + name + "/"
        stats[prefix + "count"] = n * len(ids)
        if not len(ids):
            continue
        values = raw.index_select(1, ids)
        std, mean = torch.std_mean(values, unbiased=False)
        if enabled:
            normed = torch.where(std > 0., (values - mean) / (std + 1.e-8), 0.)
            advantages.index_copy_(1, ids, normed)
        else:
            normed = advantages.index_select(1, ids)
        stats[prefix + "raw_mean"], stats[prefix + "raw_std"] = mean, std
        stats[prefix + "std"], stats[prefix + "mean"] = torch.std_mean(normed, unbiased=False)
    return stats


class WalkingHistory(WindowHistory):
    """Fusion's four poses plus their independent minimum phase gate, across rollouts."""

    def __init__(self, num_envs, device):
        super().__init__(num_envs, device)
        self.gates = self.previous.new_zeros(num_envs, 2)

    def reset(self, ids=slice(None)):
        super().reset(ids)
        self.gates[ids] = 0.

    @torch.no_grad()
    def step(self, current, following, ended):
        gate, next_gate = current[:, GATE], following[:, GATE]
        eligible = (gate > 0.) & (next_gate > 0.) & torch.isfinite(gate) & torch.isfinite(next_gate)
        before = current[:, GENERATION].long()
        after = following[:, GENERATION].long()
        # Break the transition itself. A single invalid frame requires three new
        # valid transitions before any subsequent window may be scored or replayed.
        frames, valid = super().step(current[:, :35], following[:, :35], ended | ~eligible, before, after)
        floor = torch.minimum(self.gates.amin(1), torch.minimum(gate, next_gate))
        self.gates[:, 0].copy_(self.gates[:, 1])
        self.gates[:, 1].copy_(gate)
        broken = self.depth == 0
        self.gates.masked_fill_(broken[:, None], 0.)
        self.previous.masked_fill_(broken[:, None, None], 0.)
        # Even a stalled or shuffling walker contributes a valid negative.
        gain = floor * following[:, PROGRESS].clamp(0., 1.)
        return frames, valid, torch.where(valid & torch.isfinite(gain), gain, 0.)
