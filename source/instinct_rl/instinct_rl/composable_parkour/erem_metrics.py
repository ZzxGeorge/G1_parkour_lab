"""Rollout diagnostics with episode denominators independent of PPO window boundaries."""

import torch

from .transition_stage3 import CORE


_EVENTS = (
    ("", "last_step", "hand", "knee", "foot_lift"),
    ("", "last_step", "crouch", "swing", "swing_low", "swing_deep", "cross"),
)
_ERRORS = ("root_xz_m", "gravity", "ankles_m", "wrists_m", "knees_m", "joints_rad", "velocity_mps")
_FIELDS = ("bucket", "entered", "core", "without_lock", "locked", "prep_lock", "reason", "source_frame",
           "branch", "distance", "confidence", "track_steps", "release", "crossed", "cross_speed", "support",
           "jumped", "landed", "recovered", "completed")


class EremMetrics:
    def __init__(self, stage):
        self.stage = stage
        self.rows = []
        self.steps = stage.vx.new_zeros(7, 5 + len(_ERRORS))

    def record(self, ref, errors, reward, completed):
        stage = self.stage
        # Bucket 6 drops LOCO without nonzero() or host synchronization.
        bucket = torch.where(stage.loco, 6, (stage.group - 1) * 3 + stage.source)
        active = ref.weight > 0.
        core = stage.phase == CORE
        counts = torch.stack((torch.ones_like(reward), core, core & active, active, reward), 1)
        self.steps.index_add_(0, bucket, torch.cat((counts, errors * active[:, None]), 1))
        # Snapshots survive immediate auto-resets. Compact at rollout end.
        self.rows.append(torch.stack((
            stage.done, bucket, stage.entered, stage.core, ref.unlocked_at_core, ref.locked, ref.prep_lock,
            ref.reason, ref.source_frame, ref.ref_group % 2, ref.lock_cost, ref.confidence, ref.track_steps,
            ref.stop, ref.crossed, ref.cross_speed, ref.cross_support, stage.jumped, stage.reached,
            stage.recovered, completed), 1))

    def finish(self):
        if not self.rows:
            return {}
        steps = self.steps.cpu().clone()
        self.steps.zero_()
        rows = torch.cat(self.rows)
        self.rows.clear()
        ended = rows[rows[:, 0].bool(), 1:].cpu()
        e = dict(zip(_FIELDS, ended.unbind(1), strict=True))
        output = {}
        for bucket in range(6):
            direction, source = divmod(bucket, 3)
            base = "Transition/erem/" + ("up", "down")[direction] + "/" + ("natural", "near", "ref")[source] + "/"
            stats = self._cohort(e, bucket, direction, source, steps[bucket])
            output.update({base + name: value for name, value in stats.items()})
        return output

    def _cohort(self, e, bucket, direction, source, steps):
        # Tracking errors and duty fractions use physical samples from this rollout.
        # Selection and outcome metrics below use only completed attempts.
        n, core, tracked_core, tracked, reward = steps[:5]
        stats = dict(steps=n, core_steps=core, tracked_steps=tracked)
        if n:
            stats["r_ref"] = reward / n
        if core:
            stats["core_tracked_fraction"] = tracked_core / core
        if tracked:
            for name, value in zip(_ERRORS, steps[5:], strict=True):
                stats["error/" + name] = value / tracked
        rows = e["bucket"] == bucket
        locked = rows & e["locked"].bool()
        other = rows & ~locked
        core_rows = rows & e["core"].bool()
        stats.update(attempts=rows.sum(), entered=e["entered"][rows].sum(), core=core_rows.sum(),
                     locks=locked.sum(), unlocked=other.sum())
        if not rows.any():
            return stats
        stats["lock_rate"] = e["locked"][rows].mean()
        if core_rows.any():
            stats["unlocked_at_core_rate"] = e["without_lock"][core_rows].mean()
        if other.any():
            stats["unlocked_success_rate"] = e["completed"][other].mean()
        if locked.any():
            stats.update(locked_success_rate=e["completed"][locked].mean(),
                         track_duration_s=e["track_steps"][locked].mean() * self.stage.dt,
                         mirror_fraction=e["branch"][locked].mean())
            for i, label in enumerate(("mismatch", "exhausted", "terminal", "uncontrolled", "recovery"), 1):
                stats[label + "_release_rate"] = (e["release"][locked] == i).float().mean()
            if source != 2:  # REF starts have known initial frame/branch, no online confidence estimate.
                stats.update(cost=e["distance"][locked].mean(), confidence=e["confidence"][locked].mean(),
                             prep_lock_fraction=e["prep_lock"][locked].mean())
                for i, event in enumerate(_EVENTS[direction][1:], 1):
                    stats["trigger/" + event] = (e["reason"][locked] == i).sum()
            frames = e["source_frame"][locked]
            stats["source_frame"] = frames.mean()
            for percentile in (10, 50, 90):
                stats[f"source_frame_p{percentile}"] = frames.quantile(percentile / 100)
        if direction:
            crossed = rows & e["crossed"].bool()
            landed = rows & e["landed"].bool()
            stats.update(crossings=crossed.sum(), landings=landed.sum(), long_flight_rate=e["jumped"][rows].mean())
            if crossed.any():
                vx = e["cross_speed"][crossed]
                stats.update(cross_speed_mps=vx.mean(), overspeed_rate=(vx > self.stage.cfg.max_exit_speed).float().mean(),
                             supported_exit_rate=e["support"][crossed].mean())
            if landed.any():
                stats["landing_recovery_rate"] = e["recovered"][landed].mean()
        return stats
