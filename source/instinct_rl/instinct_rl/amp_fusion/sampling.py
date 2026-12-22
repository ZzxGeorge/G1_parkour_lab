"""Classify real clip-local windows and sample them directly on the learner device."""

import numpy as np
import torch

from .. import amp_motion as motion


SOURCES = ("WR", "MD")
BUCKETS = ("forward", "run", "back_low", "back_other", "left_low", "left_other",
           "right_low", "right_other", "pivot", "turn", "stand", "other")
DEFAULT_BUCKET_PROBS = (.23, .05, .12, .05, .08, .04, .08, .04, .08, .08, .07, .08)
CORE = ("back_low", "left_low", "right_low")


def window_buckets(velocity, labels, sustained):
    """For T frames, classify the middle of each triplet of the T-1 intervals."""
    center = labels[1:-1]
    ok = sustained[1:-1] & (labels[:-2] == center) & (center == labels[2:])
    bins = np.full(len(center), BUCKETS.index("other"), dtype=np.int64)
    for name, kinds in (
        ("forward", (motion.SLOW, motion.FORWARD)), ("run", (motion.RUN,)),
        ("pivot", (motion.PIVOT_L, motion.PIVOT_R)), ("turn", (motion.TURN_L, motion.TURN_R)),
        ("stand", (motion.STAND,)),
    ):
        bins[ok & np.isin(center, kinds)] = BUCKETS.index(name)
    for kind, direction, axis in ((motion.BACK, "back", 0), (motion.LEFT, "left", 1), (motion.RIGHT, "right", 1)):
        speed = np.abs(velocity[1:-1, axis])
        low = (.15 <= speed) & (speed <= .50)
        bins[ok & (center == kind) & low] = BUCKETS.index(direction + "_low")
        bins[ok & (center == kind) & ~low] = BUCKETS.index(direction + "_other")
    return bins


def window_probabilities(source, bucket, expert_sampling="stratified", beta=.5, bucket_probs=None):
    """Return P(window) and observed bin counts. No second clip-level draw."""
    target = np.asarray(DEFAULT_BUCKET_PROBS if bucket_probs is None else bucket_probs, dtype=np.float64)
    if (target.shape != (len(BUCKETS),) or not np.isfinite(target).all()
            or np.any(target < 0) or not np.isclose(target.sum(), 1.)):
        raise ValueError("Expected 12 non-negative Fusion bucket probabilities summing to one.")
    if not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("Fusion beta must lie in [0, 1].")
    counts = np.zeros((len(SOURCES), len(BUCKETS)), dtype=np.int64)
    np.add.at(counts, (source, bucket), 1)
    total = counts.sum(axis=1)
    if np.any(total == 0):
        raise ValueError("Fusion requires both WR and MD windows.")
    empty = counts.sum(axis=0) == 0
    for name in CORE:
        if empty[BUCKETS.index(name)]:
            raise ValueError(f"Missing required low-speed Fusion bucket: {name}.")
    if expert_sampling == "uniform_windows":
        return np.full(len(bucket), 1 / len(bucket)), counts
    if expert_sampling != "stratified":
        raise ValueError(f"Unknown expert_sampling {expert_sampling!r}.")
    target = np.where(empty, 0., target)
    if target.sum() == 0:
        raise ValueError("No available Fusion bucket has positive target probability.")
    target /= target.sum()
    source_scale = total.astype(float) ** beta
    mass = counts / source_scale[:, None]
    # N[s,b] cancels when moving from P(source | bucket) to P(window).
    # Index only occupied cells, so a missing source/bin never divides by zero.
    weights = target[bucket] / (mass.sum(axis=0)[bucket] * source_scale[source])
    return weights / weights.sum(), counts


def _split_counts(values, labels):
    return dict(zip(labels, values.tolist(), strict=True))


class WindowSampler:
    """One entry per eligible window. All random draws and counters stay on-device."""

    def __init__(self, source, bucket, clip, device, expert_sampling="stratified", beta=.5, bucket_probs=None):
        probs, counts = window_probabilities(source, bucket, expert_sampling, beta, bucket_probs)
        self.probabilities = probs
        self.summary = {
            "expert_sampling": expert_sampling, "beta": beta, "window_count": len(probs),
            "bucket_counts": {name: _split_counts(row, BUCKETS) for name, row in zip(SOURCES, counts, strict=True)},
            "missing_buckets": [b for i, b in enumerate(BUCKETS) if not counts[:, i].sum()],
            "source_probabilities": _split_counts(np.bincount(source, probs), SOURCES),
            "bucket_probabilities": _split_counts(np.bincount(bucket, probs, minlength=len(BUCKETS)), BUCKETS),
        }
        cumulative = np.cumsum(probs)
        cumulative /= cumulative[-1]
        self.cdf = torch.as_tensor(cumulative, device=device)
        self.source = torch.as_tensor(source, device=device, dtype=torch.long)
        self.bucket = torch.as_tensor(bucket, device=device, dtype=torch.long)
        self.clip = torch.as_tensor(clip, device=device, dtype=torch.long)
        self.num_clips = int(np.max(clip)) + 1
        self.counts = torch.zeros(len(probs), device=device, dtype=torch.long)

    def draw(self, count):
        if not isinstance(count, int) or count <= 0:
            raise ValueError("Expected a positive integer expert sample count.")
        u = torch.rand(count, device=self.cdf.device, dtype=self.cdf.dtype)
        ids = torch.searchsorted(self.cdf, u, right=True)
        self.counts.scatter_add_(0, ids, torch.ones_like(ids))
        return ids

    def stats(self):
        total = self.counts.sum().float()
        result = {"Fusion/expert_count": total}
        for group, index, names in (("source", self.source, SOURCES), ("bucket", self.bucket, BUCKETS),
                                    ("clip", self.clip, range(self.num_clips))):
            counts = self.counts.new_zeros(len(names)).scatter_add_(0, index, self.counts).float()
            result.update({f"Fusion/{group}_count/{name}": value for name, value in zip(names, counts.unbind())})
            if group == "source":
                for name, ratio in zip(names, (counts / total.clamp_min(1)).unbind()):
                    result[f"Fusion/source_fraction/{name}"] = ratio
            if group == "clip":
                result["Fusion/max_clip_fraction"] = counts.max() / total.clamp_min(1)
        self.counts.zero_()
        return result
