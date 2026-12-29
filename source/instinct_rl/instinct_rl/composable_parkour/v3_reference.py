"""Original Climb58 targets for the fixed 50 Hz Stage 3 V3 CORE clock."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .erem import EremCfg, tracking_terms
from .erem_match import EdgeTargets, live_features


@dataclass
class V3ReferenceCfg:
    source_windows: tuple = ((90, 250), (290, 350))  # inclusive original 60 Hz frames
    bc_root_m: float = .35
    bc_joints_rad: float = .45
    track_weights: tuple = (.15, .15, .20, .15, .10, .20, .05)
    track_scales: tuple = EremCfg.track_scales
    down_cross_frames: tuple = EremCfg.down_cross_frames
    down_cross_x_weight: float = EremCfg.down_cross_x_weight


class ReferenceSample(NamedTuple):
    valid: torch.Tensor
    trusted: torch.Tensor
    score: torch.Tensor
    errors: torch.Tensor


class V3Reference(EdgeTargets):
    """Read a caller-owned clock. A BC mismatch never changes its time or tracking weight."""

    def __init__(self, cache, links, cfg, down):
        # MirrorCache group 0 is UP original, group 2 is DOWN original.
        super().__init__(cache, links, slice(0, 4, 2))
        self.cfg, self.down, self.direction = cfg, down, down.long()
        self.weights = self.frames.new_tensor(cfg.track_weights)
        lo, hi = self.frames.new_tensor(cfg.source_windows).unbind(1)
        first = (self.frames < lo[:, None]).sum(1)
        last = torch.minimum(cache.end[::2], (self.frames <= hi[:, None]).sum(1) - 1)
        self.start, self.end = first[self.direction], last[self.direction]

    def _pose_target(self, k, delta_h):
        d = self.direction
        return self.root[d, k] + delta_h[:, None] * self.root_slope[d, k], self.joints[d, k]

    def _tracking_target(self, k, delta_h):
        d = self.direction
        return self.values[d, k] + delta_h[:, None] * self.slope[d, k]

    def _compare(self, index, root, joints, delta_h):
        # Only the memory access is clamped. The first tick past the real
        # endpoint must disable both tracking and BC, even on an unfinished climb.
        valid = (index >= self.start) & (index <= self.end)
        k = index.clamp(self.start, self.end)
        target, q_target = self._pose_target(k, delta_h)
        q_error = joints - q_target
        root_sq = (root - target).square().sum(1)
        joint_mse = q_error.square().mean(1)
        trusted = valid & (root_sq < self.cfg.bc_root_m**2) & (joint_mse < self.cfg.bc_joints_rad**2)
        return k, valid, trusted, q_error, root_sq, joint_mse

    def trusted(self, index, root, joints, delta_h):
        """Pre-action BC only needs edge-relative pelvis position and the 29 joints."""
        return self._compare(index, root, joints, delta_h)[2]

    def _residuals(self, index, s, joints, delta_h):
        k, valid, trusted, q_error, _, _ = self._compare(index, s.root, joints, delta_h)
        d = self.direction
        target = self._tracking_target(k, delta_h)
        diff = live_features(s, s.knees, s.wrists) - target
        valid &= diff.isfinite().all(1) & q_error.isfinite().all(1)
        diff.masked_fill_(~valid[:, None], 0.)
        q_error.masked_fill_(~valid[:, None], 0.)
        return valid, trusted & valid, diff, q_error, self.frames[d, k]

    def evaluate(self, index, s, joints, delta_h):
        """Evaluate the post-action target one control tick after the BC target."""
        valid, trusted, diff, q_error, source = self._residuals(index, s, joints, delta_h)
        errors, score = tracking_terms(diff, q_error, source, self.down, self.cfg, self.weights)
        return ReferenceSample(valid, trusted, score.masked_fill(~valid, 0.), errors.sqrt())
