"""V3.3-C.2. Sample physical platform slots independently of height and entry levels."""

from dataclasses import dataclass
import math

import torch

from .mirror_terrain import box_geometry
from .transition_sampling import DOWN, GROUND, LOCO, NATURAL, UP
from .v33b_height import PlatformWindows, V33BMetrics


@dataclass
class SizeCfg:
    # Per effective platform reset: fixed, length only, width only, both.
    probabilities: tuple = ((.40, .25, .25, .10), (.25, .20, .20, .35), (.10, .15, .15, .60))
    fixed_levels: tuple = (-1, -1)
    promotion_window: int = 512
    required_windows: int = 2
    min_iterations: int = 100
    thresholds: tuple = (.55, .60)

    @property
    def sizes(self):
        (length, width), _ = box_geometry()
        # The physical shape list and slot encoding both use length-major order.
        return tuple((l, w) for l in (3., 1.5, 1., length) for w in (3., 1.5, 1.2, width))


_CATEGORIES = ("fixed", "length", "width", "both")


class SizeCurriculum(PlatformWindows):
    def __init__(self, cfg, sample_group, initial_levels=(0, 0)):
        super().__init__(cfg, sample_group, initial_levels)
        if len(cfg.probabilities) != 3 or any(
                len(p) != 4 or min(p) < 0 or not math.isclose(sum(p), 1., abs_tol=1.e-6)
                for p in cfg.probabilities):
            raise ValueError("Expected three rows of four platform probabilities summing to one.")
        self.cdf = sample_group.new_tensor(cfg.probabilities, dtype=torch.float32).cumsum(1)[:, :-1]
        self.slot = torch.zeros_like(self.episode_level)
        self.down_limited = torch.zeros_like(sample_group, dtype=torch.bool)
        self.loco_adjusted = torch.zeros_like(self.down_limited)

    @torch.no_grad()
    def sample(self, ids):
        """Draw a category first, then independent uniform non-3m nodes for each varying axis."""
        group = self.group[ids]
        level = torch.where(group == LOCO, self.active.amin(), self.active[(group == DOWN).long()])
        p, u, v = torch.rand(3, len(ids), device=ids.device)
        category = (p[:, None] >= self.cdf[level]).sum(1)
        length = (1 + (u * (level + 1)).long()) * (category & 1)
        width = (1 + (v * (level + 1)).long()) * (category >> 1)
        slot = 4 * length + width
        self.episode_level[ids], self.category[ids], self.slot[ids] = level, category, slot
        self.down_limited[ids] = self.loco_adjusted[ids] = False
        return slot

    def record_starts(self, stage):
        # The motion buffer is reset before LOCO's ground/platform choice. Read
        # the realized type here, not the previous episode's type at draw time.
        use = (stage.tick == 1) & (~stage.loco | (stage.loco_type != GROUND))
        self._draws.append(torch.stack((use, self.group, self.category, self.slot, self.down_limited), 1))

    def finish(self, e, out, warmup):
        draws = torch.cat(self._draws)
        self._draws.clear()
        draws = draws[draws[:, 0].bool(), 1:].cpu()
        out["V33C2/loco/sample_level"] = min(self.levels)
        for group, name in ((LOCO, "loco"), (UP, "up"), (DOWN, "down")):
            prefix = "V33C2/" + name + "/"
            rows = draws[draws[:, 0] == group]
            out[prefix + "reset/count"] = len(rows)
            if len(rows):
                for category, label in enumerate(_CATEGORIES):
                    out[prefix + "reset/" + label + "_fraction"] = (rows[:, 1] == category).float().mean()
                out[prefix + "reset/original_fraction"] = (rows[:, 2] == 15).float().mean()
                if group == DOWN:
                    out[prefix + "start_limited_fraction"] = rows[:, 3].float().mean()
            if group == LOCO:
                active = (e["group"] == LOCO) & (e["loco_surface"] != GROUND)
                out[prefix + "episodes"] = active.sum()
                if active.any():
                    out[prefix + "adjusted_fraction"] = e["loco_adjusted"][active].mean()
                    out[prefix + "unexpected_exit_rate"] = e["wrong"][active].mean()
                continue

            i = int(group == DOWN)
            level = self.levels[i]
            out[prefix + "sample_level"] = level
            attempts = (e["group"] == group) & e["requires"].bool()
            current = attempts & (e["size_level"] == level)
            # Late completions from a prior level still appear in diagnostics.
            stale = attempts & ~current
            if stale.any():
                _outcomes(e, stale, out, prefix + "previous/")
            for category, label in enumerate(_CATEGORIES):
                _outcomes(e, current & (e["size_class"] == category), out, prefix + label + "/")
            original = current & (e["size_slot"] == 15)
            if original.any():
                _outcomes(e, original, out, prefix + "original/")
            if group == UP:
                post = current & e["recovered"].bool()
                out[prefix + "post/episodes"] = post.sum()
                if post.any():
                    out[prefix + "post/unexpected_exit_rate"] = e["wrong"][post].mean()
                stops = post & e["stop_window"].bool()
                out[prefix + "post/stop_count"] = stops.sum()
                if stops.any():
                    dx, dy, yaw = (e[k][stops] for k in ("stop_dx", "stop_dy", "stop_dyaw"))
                    out[prefix + "post/stop_displacement_m"] = torch.hypot(dx, dy).mean()
                    out[prefix + "post/stop_signed_yaw_deg"] = torch.atan2(yaw.sin(), yaw.cos()).rad2deg().mean()

            eligible = current & (e["source"] == NATURAL) & (e["size_class"] != 0)
            if not warmup:
                self._advance(i, e["completed"][eligible])
            self._log_window(i, out, prefix, "size", eligible)


def _outcomes(e, mask, out, prefix):
    out[prefix + "attempts"] = mask.sum()
    if mask.any():
        out[prefix + "recovery_rate"] = e["recovered"][mask].mean()
        out[prefix + "success_rate"] = e["completed"][mask].mean()


class V33C2Metrics(V33BMetrics):
    """Snapshot the outgoing episode before PhysX auto-reset replaces the active slot."""

    episode_fields = V33BMetrics.episode_fields + (
        "size_level", "size_class", "size_slot", "loco_surface", "loco_adjusted",
        "stop_window", "stop_dx", "stop_dy", "stop_dyaw",
    )

    @torch.inference_mode()
    def record_up(self, stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout):
        super().record_up(stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout)
        if not hasattr(self, "origin_xy"):
            self.origin_xy = torch.zeros_like(stage.xy)
            self.origin_yaw = torch.zeros_like(stage.heading)
            self.stopping = torch.zeros_like(recover)
        # The action producing recovery is still CORE. Take the reference pose
        # here and begin testing the executed stop commands on the next tick.
        self.origin_xy.copy_(torch.where(recover[:, None], stage.xy, self.origin_xy))
        self.origin_yaw.copy_(torch.where(recover, stage.heading, self.origin_yaw))
        self.stopping |= recover & stage.up

    def _extra_fields(self, s, core, command):
        sizes = self.sizes
        sizes.record_starts(s)
        # Exclude planned short translations followed by zero from the pure
        # braking cohort. Early departures still count in the exit denominator.
        self.stopping &= s.recovered & ((s.post_ticks == 0) | (command == 0.).all(1))
        stop_window = self.stopping & (s.post_ticks >= s.post_length)
        return (*super()._extra_fields(s, core, command), sizes.episode_level, sizes.category, sizes.slot,
                s.loco_type, sizes.loco_adjusted, stop_window, *(s.xy - self.origin_xy).unbind(1),
                s.heading - self.origin_yaw)

    def _extra_metrics(self, e, out):
        super()._extra_metrics(e, out)
        self.sizes.finish(e, out, self._warmup)

    def state_dict(self):
        return dict(super().state_dict(), size=self.sizes.state_dict())

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.sizes.load_state_dict(state["size"])
