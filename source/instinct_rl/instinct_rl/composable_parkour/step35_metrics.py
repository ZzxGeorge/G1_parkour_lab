"""Dynamic Step35 completion and rollout scorecards, sampled before Isaac auto-reset."""

from dataclasses import dataclass

import torch

from .mirror_metrics import MirrorMetrics
from .mirror_motion import CONTROL_HZ, GROUPS
from .mirror_terrain import HEIGHT_BINS


FAILURE_REASONS = (
    "completed", "fall", "tracking_lost", "illegal_reset", "aux_support", "no_start_support",
    "wrong_edge", "no_first_foot", "no_second_foot", "missing_tail_support", "pelvis_height", "not_crossed",
)
ALPHA_BINS = ("below_0.90", "0.90_to_0.95", "0.95_and_above")


@dataclass
class Step35Limits:
    contact_n: float = 10.
    max_gap_m: float = .04
    min_foot_n: float = 30.
    steps: int = 2
    tail_s: float = .12
    up_min_height_m: float = .60
    down_min_height_m: float = .60
    max_height_m: float = 1.
    max_aux_n: float = 30.
    aux_steps: int = 2


class Step35Metrics(MirrorMetrics):
    """Track successive unilateral load events, retaining the shared Rev10 sole classifier."""

    def __init__(self, num_envs, device, limits=Step35Limits()):
        super().__init__(num_envs, device, limits, top=.35234731)
        self.tail_steps = max(1, round(limits.tail_s * CONTROL_HZ))
        self.top_counts = torch.zeros_like(self.foot_streak)
        self.ground_counts = torch.zeros_like(self.foot_streak)
        self.aux_count = torch.zeros_like(self.steps)
        self.aux_loaded = torch.zeros_like(self.crossed)
        self.wrong_edge = torch.zeros_like(self.crossed)
        self.partial = torch.zeros_like(self.crossed)

    def reset(self, ids):
        super().reset(ids)
        for state in (self.top_counts, self.ground_counts, self.aux_count, self.aux_loaded, self.wrong_edge, self.partial):
            state[ids] = 0

    def auxiliary(self, forces):
        """Called once by the failure term before scoring. A transient brush is not support."""
        loaded = forces[:, 2:, 2].amax(-1) > self.limits.max_aux_n
        self.aux_count.add_(1).mul_(loaded)
        self.aux_loaded |= self.aux_count >= self.limits.aux_steps
        return self.aux_loaded.clone()

    @torch.no_grad()
    def update(self, group, root_pos, root_vel, target_pos, foot_pos, foot_quat, forces,
               edge_origin, edge_basis, reason, *, is_full, depth, span, top, offset=None):
        """Update the physical events at 50 Hz. Direction and lead are resolved in the chosen edge frame.

        Reason -1 means live, 0 reached endpoint, 1..4 are physical/tracking terminations.
        Neither a completed reference clock nor any particular source frame implies success.
        """
        down = group >= 2
        self.steps.add_(1)
        self.error_sum.add_(torch.linalg.vector_norm(root_pos - target_pos, dim=-1))
        midpoint = edge_origin if offset is None else edge_origin - offset[:, None] * edge_basis[:, :, 1]
        root = torch.bmm((root_pos - midpoint)[:, None], edge_basis).squeeze(1)
        feet = torch.bmm(foot_pos - midpoint[:, None], edge_basis)
        top_load, ground_load = self._foot_loads(down, feet, foot_quat, forces[:, :2], edge_basis,
                                                 depth=depth, span=span, top=top)
        self.top_counts.add_(1).mul_(top_load >= self.limits.min_foot_n)
        self.ground_counts.add_(1).mul_(ground_load >= self.limits.min_foot_n)
        on_top = self.top_counts >= self.limits.steps
        on_ground = self.ground_counts >= self.limits.steps
        x, y, z = root.unbind(-1)
        lane = y.abs() <= .5 * span
        across = x >= 0
        inside = lane & (x >= -depth) & ~across
        # The first observed side is not evidence of a crossing in a Full episode.
        # A reset already beyond the edge may still provide a remaining-segment RSI diagnostic.
        self.partial |= (self.steps == 1) & ~is_full & across & lane
        self.supported |= on_top.any(1) & (~down | self.inside | inside)
        self.wrong_edge |= down & self.inside & ~self.crossed & (~lane | (x < -depth))
        self.crossed |= self.inside & across & lane & (~down | self.supported)
        self.inside.copy_(torch.where(down, inside, ~across))
        reached = (self.crossed | self.partial) & across
        # On a 0.75 m platform the swinging foot (and even the pelvis) may
        # project past the far edge. Reject a confirmed low landing, not a swing.
        far = (feet[..., 0] > depth[:, None]) | (feet[..., 1].abs() > .5 * span[:, None])
        self.wrong_edge |= ~down & reached & (on_ground & far & (feet[..., 0] > 0)).any(1)
        # A descent must land on the ground *beyond the selected exit*. Do not
        # count a foot on the floor alongside the box or a wall reaction.
        low = on_ground & (feet[..., 0] > 0)
        self.landed |= down & low.any(1)
        event = torch.where(down[:, None], low, on_top)
        self.first.copy_(torch.where(event & (self.first == 0), self.steps[:, None], self.first))
        left, right = self.first.unbind(1)
        first_foot = (left > 0) | (right > 0)
        second_foot = (left > 0) & (right > 0)
        first_step = torch.where(second_foot, torch.minimum(left, right), torch.maximum(left, right))
        second_step = torch.where(second_foot, torch.maximum(left, right), 0)
        # Ties remain unknown. Original UP and DOWN both lead left, mirrored both lead right.
        lead = torch.where(first_foot & (left != right), (first_step == right).long(), -1)
        correct = lead == group.remainder(2)
        self.last_stable_step.copy_(torch.where(on_top.any(1), self.steps, self.last_stable_step))
        recent = (self.last_stable_step > 0) & (self.steps - self.last_stable_step < self.tail_steps)
        height = torch.where(down, z + top, z)
        minimum = torch.where(down, self.limits.down_min_height_m, self.limits.up_min_height_m)
        valid_height = (height >= minimum) & (height <= self.limits.max_height_m)

        # The descent may be airborne on the last tick. A valid first and second
        # strike plus recovered height and no fall suffice; ascent needs recent load.
        code = torch.where(reached, 0, 11)
        code = torch.where(~valid_height, 10, code)
        code = torch.where(~down & ~recent, 9, code)
        code = torch.where(~second_foot, 8, code)
        code = torch.where(~first_foot, 7, code)
        code = torch.where(self.wrong_edge, 6, code)
        code = torch.where(down & ~(self.supported | self.partial), 5, code)
        code = torch.where(self.aux_loaded, 4, code)
        code = torch.where(reason != 0, reason, code)
        return dict(completed=code == 0, correct_side=correct, lead=lead, failure_code=code,
                    reason=reason, pelvis_height=height, pelvis_edge=root, pelvis_error=self.error_sum / self.steps,
                    first_foot=first_foot, second_foot=second_foot, first_foot_step=first_step,
                    second_foot_step=second_step, top_supported=self.supported.clone(), recent_top=recent,
                    crossed=self.crossed.clone(), landed=self.landed.clone(), aux_support=self.aux_loaded.clone(),
                    top_load=top_load, ground_load=ground_load)


class Step35Stats:
    """Accumulate on GPU. Only ended Full episodes of the current level advance the course."""

    def __init__(self, device):
        self.counts = torch.zeros(8, 9, device=device)
        self.reasons = torch.zeros(8, len(FAILURE_REASONS), device=device)
        self.eligible = torch.zeros(4, 3, device=device)
        self.bands = {k: torch.zeros(4 * len(names), 3, device=device) for k, names in self.bucket_names.items()}
        self._details = {}

    bucket_names = {"height": HEIGHT_BINS, "alpha": ALPHA_BINS, "length": ("long", "short")}

    @torch.no_grad()
    def record(self, row, done, level):
        group, full = row["group"], row["is_full"]
        done = done.bool().view(-1)
        complete = done & row["completed"]
        correct = complete & row["correct_side"]
        alpha = row["alpha"]
        source = group + 4 * (~full).long()
        score = torch.stack((done, complete, correct), 1).float()
        extra = torch.stack((row["lead"] < 0, row["pelvis_error"], alpha, alpha.square(),
                             row["first_foot"], row["second_foot"]), 1)
        self.counts.index_add_(0, source, torch.cat((score, extra * done[:, None]), 1))
        reason = source * len(FAILURE_REASONS) + row["failure_code"].clamp_min(0)
        self.reasons.view(-1).index_add_(0, reason, done.float())
        full_score = score * full[:, None]
        self.eligible.index_add_(0, group, full_score * (row["stage"] == level)[:, None])
        bins = dict(height=row["height_bin"], alpha=(alpha >= .90).long() + (alpha >= .95).long(),
                    length=row["short_box"].long())
        for name, index in bins.items():
            self.bands[name].index_add_(0, group * len(self.bucket_names[name]) + index, full_score)

    def update(self, course):
        course.update(self.eligible)
        stats = {"Step35/stage": self.counts.new_tensor(course.level),
                 "Step35/window_min_episodes": course.window[:, 0].amin(),
                 "Step35/worst_window_completed_correct": course.last_correct_rates.amin()}
        log = {}
        # One batched transfer for the breakdown, published via the runner's
        # transition_metrics hook rather than printing every diagnostic to the console.
        values = torch.cat((self.counts, self.reasons), 1).cpu().tolist()
        for i, group in enumerate(GROUPS):
            key = f"Step35/{group}"
            stats[f"{key}/last_window_completion"] = course.last_rates[i].clone()
            stats[f"{key}/last_window_completed_correct"] = course.last_correct_rates[i].clone()
            for source, j in (("full", i), ("rsi", i+4)):
                n, ok, correct, unknown, error, alpha, alpha2, first, second, *causes = values[j]
                prefix = f"{key}/{source}"
                log[f"{prefix}/episodes"] = n
                if n:
                    for metric, numerator in (("completion", ok), ("completed_correct", correct),
                                              ("unknown_side", unknown), ("pelvis_error_m", error),
                                              ("alpha_mean", alpha), ("first_foot_rate", first)):
                        log[f"{prefix}/{metric}"] = numerator / n
                    log[f"{prefix}/alpha_std"] = max(0., alpha2 / n - (alpha / n) ** 2) ** .5
                    if first:
                        log[f"{prefix}/first_to_second"] = second / first
                    for label, count in zip(FAILURE_REASONS[1:], causes[1:]):
                        log[f"{prefix}/failure_{label}"] = count / n
        for name, table in self.bands.items():
            labels = self.bucket_names[name]
            for i, (n, ok, correct) in enumerate(table.cpu().tolist()):
                if n:
                    prefix = f"Step35Full/{GROUPS[i // len(labels)]}/{name}_{labels[i % len(labels)]}"
                    log[f"{prefix}/episodes"] = n
                    log[f"{prefix}/completion"] = ok / n
                    log[f"{prefix}/completed_correct"] = correct / n
            table.zero_()
        self._details = log
        self.counts.zero_()
        self.reasons.zero_()
        self.eligible.zero_()
        return stats

    def details(self):
        return self._details
