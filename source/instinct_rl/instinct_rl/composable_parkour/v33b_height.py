"""Height sampling and progression for V3.3-B, independent of the entry curriculum."""

from dataclasses import dataclass
import math

import torch

from .transition_sampling import DOWN, LOCO, NATURAL, UP
from .v31_metrics import _EVENTS
from .v321_metrics import V321Metrics


@dataclass
class HeightCfg:
    up_ranges: tuple = ((.54, .62), (.50, .64), (.47, .66))
    down_ranges: tuple = ((.52, .63), (.48, .66), (.45, .70))
    probabilities: tuple = (.30, .50, .10, .10)  # H0, full, low tail, high tail
    edge_fraction: float = .20
    fixed_levels: tuple = (-1, -1)  # UP, DOWN. -1 selects independent automatic promotion.
    promotion_window: int = 512
    required_windows: int = 2
    min_iterations: int = 100
    thresholds: tuple = (.55, .60)


H0_DRAW, FULL_DRAW, LOW_DRAW, HIGH_DRAW = range(4)
_BANDS = ("h0", "low", "middle", "high")
_DIRECTIONS = ((UP, "up"), (DOWN, "down"))


class PlatformWindows:
    """Separate UP/DOWN promotion windows shared by height and size, never their counters."""

    _fields = ("levels", "attempts", "successes", "windows", "last_rates", "last_levels", "streak", "dwell")

    def __init__(self, cfg, sample_group, initial_levels):
        self.cfg, self.group = cfg, sample_group
        if (len(cfg.fixed_levels) != 2 or any(x not in (-1, 0, 1, 2) for x in cfg.fixed_levels)
                or cfg.promotion_window < 1 or cfg.required_windows < 1 or cfg.min_iterations < 0
                or len(cfg.thresholds) != 2):
            raise ValueError("Invalid directional platform promotion settings.")
        self.levels = [x if x >= 0 else int(initial_levels[i]) for i, x in enumerate(cfg.fixed_levels)]
        for key in self._fields[1:]:
            setattr(self, key, [0, 0])
        self.active = sample_group.new_tensor(self.levels, dtype=torch.long)
        self.episode_level = torch.full_like(self.group, -1, dtype=torch.long)
        self.category = torch.zeros_like(self.episode_level)
        self._draws = []

    def state_dict(self):
        return {key: getattr(self, key).copy() for key in self._fields}

    def load_state_dict(self, state):
        for key in self._fields:
            setattr(self, key, list(state[key]))
        self.active.copy_(self.active.new_tensor(self.levels))

    def _advance(self, i, completed):
        """Process the ended, eligible rows in time order on the CPU once per rollout."""
        cfg, level = self.cfg, self.levels[i]
        self.dwell[i] += 1
        offset = 0
        while offset < len(completed):
            n = min(cfg.promotion_window - self.attempts[i], len(completed) - offset)
            self.attempts[i] += n
            self.successes[i] += int(completed[offset:offset+n].sum())
            offset += n
            if self.attempts[i] == cfg.promotion_window:
                self.windows[i] += 1
                self.last_levels[i] = level
                rate = self.last_rates[i] = self.successes[i] / cfg.promotion_window
                self.attempts[i] = self.successes[i] = 0
                if level < 2:
                    self.streak[i] = self.streak[i] + 1 if rate >= cfg.thresholds[level] else 0
                    if (cfg.fixed_levels[i] < 0 and self.streak[i] >= cfg.required_windows
                            and self.dwell[i] >= cfg.min_iterations):
                        break  # the rest of this rollout still belongs to the old level
        if (cfg.fixed_levels[i] < 0 and level < 2 and self.dwell[i] >= cfg.min_iterations
                and self.streak[i] >= cfg.required_windows):
            self.levels[i] += 1
            self.active[i] = self.levels[i]
            self.dwell[i] = self.streak[i] = self.attempts[i] = self.successes[i] = 0

    def _log_window(self, i, out, prefix, axis, eligible):
        out[prefix + axis + "_level"] = self.levels[i]
        out[prefix + "dwell_iterations"] = self.dwell[i]
        out[prefix + "eligible_attempts"] = eligible.sum()
        out[prefix + "window_attempts"] = self.attempts[i]
        out[prefix + "windows"] = self.windows[i]
        out[prefix + "streak"] = self.streak[i]
        if self.windows[i]:
            out[prefix + "last_window_level"] = self.last_levels[i]
            out[prefix + "last_window_success"] = self.last_rates[i]


class HeightCurriculum(PlatformWindows):
    """Keep reset labels until the next actual reset, including across promotions."""

    def __init__(self, cfg, sample_group, h0, initial_levels=(0, 0)):
        super().__init__(cfg, sample_group, initial_levels)
        if (not 0 < cfg.edge_fraction <= .5 or len(cfg.probabilities) != 4 or min(cfg.probabilities) < 0
                or not math.isclose(sum(cfg.probabilities), 1.)):
            raise ValueError("Invalid Stage 3 V3.3-B height curriculum settings.")
        self.h0 = float(h0)
        self.height = torch.full_like(sample_group, self.h0, dtype=torch.float32)
        self.bounds = self.height.new_tensor((cfg.up_ranges, cfg.down_ranges))
        self.cdf = self.height.new_tensor(cfg.probabilities).cumsum(0)[:-1]
        self.band = torch.zeros_like(self.episode_level)

    @torch.no_grad()
    def sample(self, ids):
        """Sample the actual positive rise/drop, not the shared mirror clip index."""
        group = self.group[ids]
        direction = (group == DOWN).long()
        level = self.active[direction]
        lo, hi = self.bounds[direction, level].unbind(1)
        draw, u = torch.rand((2, len(group)), device=group.device)
        category = torch.bucketize(draw, self.cdf, right=True)
        category.masked_fill_(group == LOCO, H0_DRAW)
        edge = self.cfg.edge_fraction
        fraction = torch.where(category == LOW_DRAW, edge * u,
                               torch.where(category == HIGH_DRAW, 1. - edge + edge * u, u))
        z = torch.lerp(lo, hi, fraction).masked_fill_(category == H0_DRAW, self.h0)
        # Uniform draws near either endpoint belong to that physical tail too.
        band = 1 + (z > torch.lerp(lo, hi, edge)).long() + (z >= torch.lerp(lo, hi, 1. - edge)).long()
        band.masked_fill_(category == H0_DRAW, 0)
        level.masked_fill_(group == LOCO, -1)
        self.height[ids], self.episode_level[ids] = z, level
        self.category[ids], self.band[ids] = category, band
        return z

    def record_starts(self, tick):
        # The runner may reset again before its first action. Only count draws
        # consumed by the policy, including a first action that immediately failed.
        self._draws.append(torch.stack((tick == 1, self.group, self.episode_level, self.height, self.band), 1))

    def finish(self, e, out, warmup, steps):
        snapshots = torch.cat(self._draws)
        self._draws.clear()
        draws = snapshots[snapshots[:, 0].bool(), 1:].cpu()
        natural = (e["source"] == NATURAL) & e["requires"].bool()
        for i, (group, name) in enumerate(_DIRECTIONS):
            prefix = f"V33B/{name}/"
            level = self.levels[i]
            out[prefix + "sample_level"] = level
            rows = draws[(draws[:, 0] == group) & (draws[:, 1] == level)]
            if len(rows):
                z = rows[:, 2]
                out[prefix + "reset/count"] = len(rows)
                out[prefix + "reset/mean_m"] = z.mean()
                out[prefix + "reset/min_m"] = z.min()
                out[prefix + "reset/max_m"] = z.max()
                for b, band in enumerate(_BANDS):
                    out[prefix + f"reset/{band}_fraction"] = (rows[:, 3] == b).float().mean()

            # Entry-level transitions never invalidate height attempts. Old-height
            # episodes stay in the original V3 diagnostics but cannot drive promotion.
            current = natural & (e["group"] == group) & (e["height_level"] == level)
            eligible = current & (e["height_category"] != H0_DRAW)
            _diagnostics(e, current, steps[i].sum(0), out, prefix + "all/", group)
            for b, band in enumerate(_BANDS):
                subset = current & (e["height_band"] == b)
                _diagnostics(e, subset, steps[i, b], out, prefix + band + "/", group)
            if not warmup:
                self._advance(i, e["completed"][eligible])
            self._log_window(i, out, prefix, "height", eligible)


def _diagnostics(e, mask, steps, out, prefix, group):
    # Step diagnostics can be available even when no episode has ended yet.
    core, trusted, tracked, *errors = steps.tolist()
    if core:
        out[prefix + "core_steps"] = core
        out[prefix + "skill_bc_valid_fraction"] = trusted / core
    if tracked and group == UP:
        out[prefix + "tracked_steps"] = tracked
        for label, error in zip(("wrist", "right_knee", "ankle"), errors, strict=True):
            out[prefix + f"edge_{label}_xz_m"] = error / tracked

    count = int(mask.sum())
    if not count:
        return
    out[prefix + "attempts"] = count
    out[prefix + "mean_height_m"] = e["height"][mask].mean()
    for tag, key in (("start", "started"), ("recovery", "recovered"), ("success", "completed"),
                     ("fall", "fall"), ("wrong_edge", "wrong")):
        out[prefix + tag + "_rate"] = e[key][mask].mean()
    out[prefix + "timeout_rate"] = torch.maximum(e["timeout"], e["core_timeout"])[mask].mean()

    def conditional(label, condition, value):
        given = mask & e[condition].bool()
        if given.any():
            out[prefix + label] = e[value][given].mean()

    if group == UP:
        conditional("hand_to_knee_rate", "hand", "hand_knee")
        conditional("knee_to_foot_rate", "right_knee", "knee_foot")
        conditional("foot_to_recovery_rate", "top_foot", "recovered")
        out[prefix + "core_timeout_rate"] = e["core_timeout"][mask].mean()
    else:
        out[prefix + "controlled_rate"] = e["controlled"][mask].mean()
        out[prefix + "long_flight_rate"] = e["jumped"][mask].mean()
        conditional("controlled_given_cross_rate", "crossed", "controlled")
        conditional("landing_vz_mps", "reached", "landing_vz")
        conditional("post_response_failure_given_recovery_rate", "recovered", "post_response")


class V33BMetrics(V321Metrics):
    """Piggyback on the V3 pre-reset snapshot instead of polling reset environments."""

    episode_fields = V321Metrics.episode_fields + (
        "height", "height_level", "height_category", "height_band", "right_knee", "top_foot", "knee_foot",
    )

    def __init__(self, device, cfg, dt):
        super().__init__(device, cfg, dt)
        # One row for each (direction, height band). Consume at rollout boundaries.
        self.by_height = torch.zeros(8, 6, device=device)

    @torch.inference_mode()
    def record_up(self, stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout):
        super().record_up(stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout)
        h = self.heights
        direction = stage.down.long()
        active = (core & stage.commands.requires_cross & (stage.source == NATURAL)
                  & (h.episode_level == h.active[direction]))
        # keep is the actual pre-action trust mask at k. Tracking uses k+1.
        values = torch.cat((core[:, None], stage.keep[:, 1:2], tracked[:, None],
                            ref.edge_errors.masked_fill(~tracked[:, None], 0.)), 1)
        self.by_height.index_add_(0, direction * 4 + h.band, values * active[:, None])

    def _record_events(self, stage, cohort, events):
        super()._record_events(stage, cohort, events)
        self.contact_events = tuple(events[:, _EVENTS.index(k)] for k in ("knee", "foot", "knee_foot"))

    def _extra_fields(self, s, core, command):
        h = self.heights
        h.record_starts(s.tick)
        return (*super()._extra_fields(s, core, command), h.height, h.episode_level, h.category, h.band,
                *self.contact_events)

    def _extra_metrics(self, e, out):
        super()._extra_metrics(e, out)
        self.heights.finish(e, out, self._warmup, self.by_height.view(2, 4, 6).cpu())
        self.by_height.zero_()

    def finish_rollout(self, warmup):
        self._warmup = warmup
        super().finish_rollout(warmup)

    def state_dict(self):
        return dict(super().state_dict(), height=self.heights.state_dict())

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.heights.load_state_dict(state["height"])
