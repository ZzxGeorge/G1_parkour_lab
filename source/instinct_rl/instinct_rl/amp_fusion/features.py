"""Shared G1 Fusion expert / policy features. No simulator or motion files required."""

from functools import lru_cache

import numpy as np
import torch

from ..amp_features import G1_JOINT_ORDER, _rotate
from ..amp_motion import FPS, _local, _mul, _walkandrun_skeleton


FEATURE_VERSION = "g1_fusion_4x58_v1"
ENDPOINT_BODIES = ("left_wrist_roll_link", "right_wrist_roll_link", "left_ankle_roll_link", "right_ankle_roll_link")
JOINT_IDS = tuple(i for i, name in enumerate(G1_JOINT_ORDER) if "_wrist_" not in name)
if JOINT_IDS != tuple(range(23)):
    raise ValueError("Expected the six wrist joints at the end of the G1 Rev10 action order.")
WINDOW = 4
STATE_DIM = len(JOINT_IDS) + 12
FRAME_DIM = STATE_DIM + len(JOINT_IDS)
WINDOW_DIM = WINDOW * FRAME_DIM


@lru_cache(maxsize=8)
def _endpoint_ids(ids, device):
    return torch.tensor(ids, device=device, dtype=torch.long)


def policy_state(data, body_ids):
    """Use clean link origins relative to the pelvis. Velocity is computed later."""
    if isinstance(body_ids, (list, tuple)):
        body_ids = _endpoint_ids(tuple(body_ids), data.joint_pos.device)
    relative = data.body_link_pos_w[:, body_ids] - data.root_link_pos_w[:, None]
    local = _rotate(data.root_link_quat_w[:, None], relative, inverse=True)
    return torch.cat((data.joint_pos[:, :len(JOINT_IDS)], local.flatten(1)), dim=1)


def build_window_features(raw):
    """[...,4,35] -> [...,232]. Difference inside each window, including both edges."""
    if raw.shape[-2:] != (WINDOW, STATE_DIM):
        raise ValueError(f"Expected [..., {WINDOW}, {STATE_DIM}] Fusion state windows, got {raw.shape}.")
    q, endpoints = raw.split((len(JOINT_IDS), 12), dim=-1)
    dq = torch.cat((q[..., 1:2, :] - q[..., :1, :],
                    .5 * (q[..., 2:, :] - q[..., :-2, :]),
                    q[..., -1:, :] - q[..., -2:-1, :]), dim=-2) * FPS
    return torch.cat((q, dq, endpoints), dim=-1).flatten(-2)


def wrist_origins(joints):
    """Rev10 FK of wrist roll origins, in the pelvis frame, before any wrist rotation."""
    names, parents, offsets, rest, axes = _walkandrun_skeleton()
    # Traverse only the two upper-body chains. The legacy FK already computes
    # ankle origins and reset heights, but its hand endpoints include palm offsets.
    poses = {0: (np.zeros((len(joints), 3)), np.broadcast_to([1., 0., 0., 0.], (len(joints), 4)))}

    def pose(body):
        if body not in poses:
            i = body - 1
            pos, quat = pose(parents[i])
            half = joints[:, G1_JOINT_ORDER.index(names[i])] * .5
            rotation = np.column_stack((np.cos(half), np.sin(half[:, None]) * axes[i]))
            poses[body] = (pos + _local(quat * [1., -1., -1., -1.], offsets[i]),
                           _mul(_mul(quat, rest[i]), rotation))
        return poses[body]

    wrists = []
    for link in ENDPOINT_BODIES[:2]:
        i = names.index(link.removesuffix("_link") + "_joint")
        pos, quat = pose(parents[i])
        wrists.append(pos + _local(quat * [1., -1., -1., -1.], offsets[i]))
    return np.column_stack(wrists)
