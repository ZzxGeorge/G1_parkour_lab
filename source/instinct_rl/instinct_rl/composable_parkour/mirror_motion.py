"""Precompute the four independent Climb58 references once, before collection."""

from dataclasses import dataclass

import numpy as np
import torch

from .reference import URDF, WINDOWS, _slerp, build_scenes, conjugate, load_motion, quat_mul, quat_rotate, relocate
from .support_height import height_offsets, support_events


CONTROL_HZ = 50
GROUPS = ("up_original", "up_mirror", "down_original", "down_mirror")


def _segment(motion, platform, part, mirror, joints, links, support):
    """Use the same edge transform and sagittal mirror as the 1B.1 inspector."""
    ref = relocate(motion, platform, part, mirror=mirror)
    lo, hi = WINDOWS[part]
    ticks = np.arange(int(np.ceil((hi - lo) * CONTROL_HZ / motion.fps)) + 1)
    # The last descent interval is shorter than 20 ms. Sample 362 exactly
    # without warping the rest of the segment or reading the other segment.
    frames = np.minimum(lo + ticks * motion.fps / CONTROL_HZ, hi)
    seconds = frames / motion.fps
    a = frames.astype(int)
    b = np.minimum(a + 1, hi)
    t = frames - a

    def linear(values):
        return (1. - t[:, None]) * values[a] + t[:, None] * values[b]

    def velocity(values):
        return np.gradient(values, seconds, axis=0)

    def omega(q):
        return 2 * quat_mul(velocity(q), conjugate(q))[..., 1:]

    ref.root_pos = linear(ref.root_pos)
    ref.root_quat = np.stack([_slerp(ref.root_quat[i], ref.root_quat[j], u)
                              for i, j, u in zip(a, b, t, strict=True)])
    ref.joint_pos = linear(ref.joint_pos)
    # Rebuild body targets at the interpolated angles so the same FK holds
    # for the articulated robot, including the slightly asymmetric wrist mounts.
    positions, rotations = ref._forward_kinematics(URDF)
    link_pos_w = np.stack([positions[k] for k in links], axis=1)
    link_quat_w = np.stack([rotations[k] for k in links], axis=1)
    inv = conjugate(ref.root_quat[:, None])
    link_pos_b = quat_rotate(inv, link_pos_w - ref.root_pos[:, None])
    link_quat_b = quat_mul(inv, link_quat_w)
    joint_pos = ref.joint_pos[:, [ref.joint_names.index(k) for k in joints]]
    data = dict(
        joint_pos=joint_pos, joint_vel=velocity(joint_pos),
        base_pos_w=ref.root_pos, base_quat_w=ref.root_quat,
        base_lin_vel_w=velocity(ref.root_pos), base_ang_vel_w=omega(ref.root_quat),
        link_pos_b=link_pos_b, link_quat_b=link_quat_b,
        link_lin_vel_b=velocity(link_pos_b), link_ang_vel_b=omega(link_quat_b),
        link_pos_w=link_pos_w, link_quat_w=link_quat_w,
        link_lin_vel_w=velocity(link_pos_w), link_ang_vel_w=omega(link_quat_w),
    )
    offsets, mixed = height_offsets(support, frames, motion.fps, links, mirror, inv)
    return frames, data, offsets, mixed


@dataclass
class MirrorCache:
    """Tensors use a common [group, local control index, ...] layout."""

    data: dict[str, torch.Tensor]
    source_frame: torch.Tensor
    source_fps: float
    end: torch.Tensor
    edge_origin: torch.Tensor
    edge_basis: torch.Tensor
    height_delta: dict[str, torch.Tensor]  # per metre of top height change
    mixed: torch.Tensor  # max - min alpha, zero on a single support plane


def build_cache(joints, links, exit_side="straight", device="cpu"):
    motion = load_motion()
    scenes = build_scenes(motion)
    platform = scenes[exit_side]
    support = support_events(motion, scenes["short"])
    edges = (platform.entry, platform.entry, platform.exit, platform.exit)
    frames, segments, offsets, mixed = zip(*(
        _segment(motion, platform, part, mirror, joints, links, support)
        for part in ("up", "down") for mirror in (False, True)
    ))
    ends = [len(f) - 1 for f in frames]

    def tensor(x):
        return torch.as_tensor(np.stack(x), device=device, dtype=torch.float32)

    def packed(values):
        # Rectangular cache: pad shorter rows only with their own endpoint.
        ids = np.arange(max(ends) + 1)
        return tensor([v[np.minimum(ids, last)] for v, last in zip(values, ends, strict=True)])

    return MirrorCache(
        data={name: packed([row[name] for row in segments]) for name in segments[0]},
        height_delta={name: packed([row[name] for row in offsets]) for name in offsets[0]},
        mixed=packed(mixed),
        source_frame=packed(frames),
        source_fps=motion.fps,
        end=torch.tensor(ends, device=device),
        edge_origin=tensor([e.origin for e in edges]),
        edge_basis=tensor([e.basis for e in edges]),
    )


def group_ids(env_ids, group):
    """Environment allocation fixes step proportions independently of episode length."""
    if group == -1:
        return env_ids % 4
    if group == -2:
        return 2 + env_ids % 2
    if not 0 <= group < len(GROUPS):
        raise ValueError(f"Unknown mirror group {group}")
    return torch.full_like(env_ids, group)
