"""Step35 physical platform slots, per-direction anchors and Full-only curriculum."""

from dataclasses import dataclass
import math

import torch

from .mirror_terrain import TerrainBatch, TerrainCourse, height_bin


# At +4 cm the Step35 top is 0.392347 m. All active cuboids intersect the ground.
PLATFORM_THICKNESS = .40


@dataclass
class Step35TerrainSettings:
    # Slots are (forward length, lateral width) in metres. Each level retains all
    # earlier slots. The 0.394 m wide PHP demonstration box is for offline checks only.
    early: tuple = ((3., 3.), (1.5, 3.), (3., 1.5), (1.5, 1.5), (2., 2.))
    middle: tuple = ((1., 3.), (3., 1.), (1., 1.))
    late: tuple = ((.75, 3.), (3., .8), (1.25, 1.5), (.75, .8))
    height_ranges: tuple = (0., .02, .04)
    yaw_deg: float = 45.
    offset_m: float = .10
    promotion_rates: tuple = (.65, .75)
    window_per_group: int = 512

    @property
    def sizes(self):
        # Keep checkpoint slot identity stable across Hydra list/tuple conversion.
        return tuple(tuple(size) for level in (self.early, self.middle, self.late) for size in level)


class Step35Course(TerrainCourse):
    """The third column tracks completed-with-correct-lead, separate from promotion."""

    @property
    def last_correct_rates(self):
        return self.last_strict_rates

    def state_dict(self):
        return dict(level=self.level, window=self.window.clone(), last_rates=self.last_rates.clone(),
                    last_correct_rates=self.last_correct_rates.clone())

    def load_state_dict(self, state):
        self.level = state["level"]
        self.window.copy_(state["window"])
        self.last_rates.copy_(state["last_rates"])
        self.last_correct_rates.copy_(state["last_correct_rates"])


class Step35TerrainBatch(TerrainBatch):
    course_type = Step35Course

    def reset(self, ids, initial=False):
        level = self.course.level
        self.stage[ids] = level
        if initial or self.mode in ("square", "short"):
            self.slot[ids] = len(self.sizes) - 1 if self.mode == "short" else 0
            self.yaw[ids] = self.offset[ids] = self.delta_h[ids] = 0.
        else:
            n = len(self.cfg.early) + (len(self.cfg.middle) if level >= 1 else 0)
            if level == 2:
                n += len(self.cfg.late)
            draw = torch.rand((len(ids), 4), device=ids.device)
            self.slot[ids] = (draw[:, 0] * n).long()
            self.yaw[ids] = (2 * draw[:, 1] - 1) * math.radians(self.cfg.yaw_deg)
            self.offset[ids] = (2 * draw[:, 2] - 1) * self.cfg.offset_m
            self.delta_h[ids] = (2 * draw[:, 3] - 1) * self.cfg.height_ranges[level]
        if self.fixed_dh is not None:
            self.delta_h[ids] = self.fixed_dh
        self.height_bin[ids] = height_bin(self.delta_h[ids])
        self.place(ids)
        self.short_box[ids] = self.length[ids] <= 1.

    def _platform_center(self, ids, length, rot):
        # Rotate around the actual interaction edge. UP extends forward from
        # the entrance, DOWN backward from the exit. TerrainBatch.place adds
        # the height once and keeps the reference's vertical translation zero.
        group = self.group[ids]
        forward = torch.bmm(self.cache.edge_basis[group, :, 0].unsqueeze(1), rot).squeeze(1)
        signed_length = torch.where(group < 2, length, -length)
        return self.cache.edge_origin[group] + .5 * signed_length[:, None] * forward
