"""Paired Fusion action diagnostics, independent of Isaac Lab and training."""

import torch

from instinct_rl.amp_features import AMP_POLICY_TERMS
from .stage2_velocity import DIRECTIONS


DISTANCE_BINS = ("flat", "1.2-1.5", "0.9-1.2", "0.6-0.9", "0.55-0.6")
_METRICS = ("action_rms", "action_mae", "max_joint_abs", "changed_ray_fraction")
_RAYS = AMP_POLICY_TERMS[0][1]


class FusionScanStats:
    """One sample per environment and control step, paired before simulation advances."""

    def __init__(self, joint_names, ray_tolerance=1.e-5):
        self.joint_names = tuple(joint_names)
        self.ray_tolerance = ray_tolerance
        self._rows = []

    @torch.no_grad()
    def add(self, real_obs, flat_obs, a_real, a_flat, platform, edge_distance, direction_id):
        # Count changes after native clipping, before normalization. Keep only
        # the compact comparison on device, never references to mutable scene tensors.
        delta = real_obs[:, :_RAYS] - flat_obs[:, :_RAYS]
        changed = (delta.abs() > self.ray_tolerance).float().mean(1)
        metadata = torch.stack((platform, edge_distance, direction_id, changed), dim=1)
        self._rows.append(torch.cat((metadata, (a_real - a_flat).abs()), dim=1))

    def summary(self):
        """Transfer once. Bins include their lower endpoint, with 1.5 m included at the center."""
        rows = torch.cat(self._rows).cpu() if self._rows else torch.empty((0, 4 + len(self.joint_names)))
        platform, d = rows[:, 0].bool(), rows[:, 1]
        masks = (
            ~platform,
            platform & (d >= 1.2) & (d <= 1.5 + 1.e-6),
            platform & (d >= .9) & (d < 1.2),
            platform & (d >= .6) & (d < .9),
            platform & (d >= .55) & (d < .6),
        )
        return {name: self._summarize(rows[mask]) for name, mask in zip(DISTANCE_BINS, masks, strict=True)}

    def _summarize(self, rows):
        counts = torch.bincount(rows[:, 2].long(), minlength=len(DIRECTIONS))
        result = dict(count=len(rows), direction_counts=dict(zip(DIRECTIONS, counts.tolist(), strict=True)))
        if len(rows):
            diff = rows[:, 4:]
            squared = diff.square().mean(1)
            # Distinguish the mean of per-sample RMS values from RMS over all samples and joints.
            result["overall_rms"] = squared.mean().sqrt().item()
            scalars = torch.stack((squared.sqrt(), diff.mean(1), diff.amax(1), rows[:, 3]), dim=1)
            values = torch.cat((scalars, diff), dim=1)
            stats = torch.stack((values.mean(0), values.quantile(.95, dim=0), values.amax(0)), dim=1).tolist()
        else:
            result["overall_rms"] = None
            stats = [[None] * 3] * (len(_METRICS) + len(self.joint_names))
        summaries = [dict(zip(("mean", "p95", "max"), row)) for row in stats]
        result.update(zip(_METRICS, summaries[:len(_METRICS)]))
        result["joint_abs"] = dict(zip(self.joint_names, summaries[len(_METRICS):], strict=True))
        return result
