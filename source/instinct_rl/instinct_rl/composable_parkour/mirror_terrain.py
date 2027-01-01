"""Terrain curriculum and placements shared by the physical scene and motion buffer."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch

from .reference import NPZ


STAGES = ("early", "middle", "late")
DOWN_SUCCESS_RULE = "recent_and_live"
HEIGHT_BINS = ("below_minus2cm", "minus2_to_0cm", "nominal", "0_to_2cm", "above_2cm")


@dataclass
class TerrainSettings:
    # (forward length, lateral width) in metres. The original short box is appended separately.
    easy: tuple = ((3., 3.), (1.5, 1.5), (1.5, 3.), (3., 1.5))
    extra: tuple = ((1., 1.2), (1., 3.), (3., 1.2))
    height_ranges: tuple = (0., .02, .05)
    yaw_deg: float = 45.
    offset_m: float = .10
    short_fraction: float = .10
    promotion_rates: tuple = (.65, .75)
    window_per_group: int = 512
    angular_relaxation: float = .35

    @property
    def sizes(self):
        return tuple(self.easy) + tuple(self.extra) + (box_geometry()[0],)


@lru_cache(maxsize=1)
def box_geometry():
    with np.load(NPZ, allow_pickle=False) as clip:
        width, length, thickness = map(float, clip["obstacle_size"])
    return (length, width), thickness


def height_bin(dh):
    return ((dh >= -.02).long() + (dh >= 0).long() + (dh > 0).long() + (dh > .02).long())


class TerrainCourse:
    """Only completed attempts from a real start at the current level enter a window."""

    def __init__(self, cfg, device, mode):
        self.cfg = cfg
        self.enabled = mode == "curriculum"
        self.level = STAGES.index(mode) if mode in STAGES else 0
        # Per group: full attempts, official successes, old strict successes.
        self.window = torch.zeros(4, 3, device=device)
        self.last_rates = torch.zeros(4, device=device)
        self.last_strict_rates = torch.zeros_like(self.last_rates)

    def update(self, counts):
        # Called once per PPO iteration. Late completions from a preceding level
        # are filtered by the collector, so a promotion never changes a live episode.
        if not self.enabled:
            return
        self.window.add_(counts)
        if self.window[:, 0].amin().item() < self.cfg.window_per_group:
            return
        self.last_rates.copy_(self.window[:, 1] / self.window[:, 0])
        self.last_strict_rates.copy_(self.window[:, 2] / self.window[:, 0])
        # Compare in tensor precision: float32(520/800).item() is just below Python's 0.65.
        if self.level < len(STAGES) - 1 and self.last_rates.amin() >= self.cfg.promotion_rates[self.level]:
            self.level += 1
        self.window.zero_()

    def state_dict(self):
        return dict(level=self.level, down_success_rule=DOWN_SUCCESS_RULE, window=self.window.clone(),
                    last_rates=self.last_rates.clone(), last_strict_rates=self.last_strict_rates.clone())

    def load_state_dict(self, state):
        self.level = state["level"]
        if state.get("down_success_rule") != DOWN_SUCCESS_RULE:
            # Old v2 checkpoints used the last three ticks only. Retain their
            # terrain level but never mix two definitions in one decision.
            self.window.zero_()
            self.last_rates.zero_()
            self.last_strict_rates.zero_()
            return
        self.window.copy_(state["window"])
        self.last_rates.copy_(state["last_rates"])
        self.last_strict_rates.copy_(state["last_strict_rates"])


class TerrainBatch:
    """One GPU row per environment. Only reset rows change their geometry."""

    course_type = TerrainCourse

    def __init__(self, cfg, group, cache):
        self.cfg = cfg.settings
        self.mode = cfg.terrain
        self.thickness = getattr(cfg, "platform_thickness", None)
        if self.thickness is None:
            self.thickness = box_geometry()[1]
        self.fixed_dh = cfg.height_delta
        self.group, self.cache = group, cache
        self.course = self.course_type(self.cfg, group.device, self.mode)
        self.sizes = torch.tensor(self.cfg.sizes, device=group.device)
        self.slots = torch.arange(len(self.sizes), device=group.device)
        self.side_exit = (group >= 2) & (cfg.exit_side != "straight")
        self.stage = torch.zeros_like(group)
        self.slot = torch.zeros_like(group)
        self.short_box = torch.zeros_like(group, dtype=torch.bool)
        self.height_bin = torch.zeros_like(group)
        for name in ("length", "width", "depth", "span", "yaw", "offset", "delta_h", "top"):
            setattr(self, name, torch.zeros_like(group, dtype=torch.float32))
        self.edge_origin = cache.edge_origin[group]
        self.edge_basis = cache.edge_basis[group]
        self.shift = torch.zeros_like(self.edge_origin)
        self.box_pose = self.shift.new_empty(len(group), 7)
        self.object_basis = self.shift.new_empty(len(group), 3, 3)
        self.rotation = self.shift.new_empty(len(group), 3, 3)
        self.quat_rotation = self.shift.new_empty(len(group), 4, 4)
        n = cache.edge_basis[0, :, 0]
        self.base_yaw = torch.atan2(-n[0], n[1])
        self.reset(torch.arange(len(group), device=group.device), initial=True)

    def reset(self, ids, initial=False):
        level = self.course.level
        self.stage[ids] = level
        if initial or self.mode in ("square", "short"):
            self.slot[ids] = len(self.sizes) - 1 if self.mode == "short" else 0
            self.yaw[ids] = self.offset[ids] = self.delta_h[ids] = 0.
        else:
            n = len(self.cfg.easy) + (len(self.cfg.extra) if level else 0)
            draw = torch.rand((len(ids), 5), device=ids.device)
            short = draw[:, 0] < self.cfg.short_fraction
            self.slot[ids] = torch.where(short, len(self.sizes) - 1, (draw[:, 1] * n).long())
            # Keep the original demonstration (including yaw and anchor) as a control.
            random = (2. * draw[:, 2:] - 1.) * (~short[:, None])
            self.yaw[ids] = random[:, 0] * math.radians(self.cfg.yaw_deg)
            self.offset[ids] = random[:, 1] * self.cfg.offset_m
            self.delta_h[ids] = random[:, 2] * self.cfg.height_ranges[level]
        if self.fixed_dh is not None:
            self.delta_h[ids] = self.fixed_dh
        self.short_box[ids] = self.slot[ids] == len(self.sizes) - 1
        self.height_bin[ids] = height_bin(self.delta_h[ids])
        self.place(ids)

    def _platform_center(self, ids, length, rot):
        entry = self.cache.edge_origin[0]
        return entry + .5 * length[:, None] * (self.cache.edge_basis[0, :, 0] @ rot)

    def place(self, ids):
        """Rotate about the approach edge, then bind the segment to the actual selected edge."""
        cache = self.cache
        length, width = self.sizes[self.slot[ids]].unbind(1)
        side = self.side_exit[ids]
        depth = torch.where(side, width, length)
        self.depth[ids], self.span[ids] = depth, torch.where(side, length, width)
        self.length[ids], self.width[ids] = length, width
        yaw = self.yaw[ids]
        c, s = yaw.cos(), yaw.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        # Row-vector rotations for xyz and WXYZ left multiplication.
        rot = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], 1).view(-1, 3, 3)
        w, z = (yaw / 2).cos(), (yaw / 2).sin()
        self.rotation[ids] = rot
        self.quat_rotation[ids] = torch.stack(
            [w, zero, zero, z, zero, w, z, zero, zero, -z, w, zero, -z, zero, zero, w], 1
        ).view(-1, 4, 4)

        center = self._platform_center(ids, length, rot)
        center[:, 2] += self.delta_h[ids]
        self.top[ids] = center[:, 2]
        # The physical cuboid has its own X/Y axes, independent of the exit
        # normal and lateral anchor. Cache its local-to-world basis on reset.
        box_yaw = self.base_yaw + yaw
        cx, sx = box_yaw.cos(), box_yaw.sin()
        self.object_basis[ids] = torch.stack(
            [cx, -sx, zero, sx, cx, zero, zero, zero, one], 1
        ).view(-1, 3, 3)
        half_yaw = box_yaw / 2
        self.box_pose[ids, :3] = center
        self.box_pose[ids, 2] -= self.thickness / 2
        self.box_pose[ids, 3:] = torch.stack([half_yaw.cos(), zero, zero, half_yaw.sin()], 1)

        group = self.group[ids]
        basis = rot.transpose(1, 2) @ cache.edge_basis[group]
        along = torch.where(group >= 2, depth, -depth) / 2
        anchor = center + along[:, None] * basis[:, :, 0] + self.offset[ids, None] * basis[:, :, 1]
        self.edge_basis[ids], self.edge_origin[ids] = basis, anchor
        # Vertical correction is alpha * dh, not a translation of the entire clip.
        self.shift[ids] = anchor - torch.bmm(cache.edge_origin[group, None], rot).squeeze(1)
        self.shift[ids, 2] = 0.

    def poses(self, ids, origins, *, hidden=None):
        """One active physical shape. Other kinematic shapes park below the ground plane."""
        poses = self.box_pose[ids, None].expand(-1, len(self.slots), -1).clone()
        active = self.slot[ids, None] == self.slots
        if hidden is not None:
            active &= ~hidden[:, None]
        poses[..., 2] = torch.where(active, poses[..., 2], -2. - self.slots)
        poses[..., :3] += origins[ids, None]
        return poses

    def snapshot(self):
        # The simulator resets finished slots before returning the step to PPO.
        return {k: getattr(self, k).clone() for k in (
            "stage", "length", "width", "top", "offset", "yaw", "short_box", "delta_h", "height_bin"
        )}
