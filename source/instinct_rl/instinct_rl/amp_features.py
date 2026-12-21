"""Simulator-independent G1 AMP feature contract, also used by the offline audit."""

from functools import lru_cache
from pathlib import Path

import torch


MOTION_BUNDLE_PATH = "data/amp_locomotion"
DEFAULT_MOTION_PATH = MOTION_BUNDLE_PATH
DEFAULT_STYLE_COEF = 0.3  # Before interpolation with the per-step task reward.
DEFAULT_TASK_LERP = 0.7


def training_motion_path(path):
    """Normalize legacy paths to the bundle root. The dataset is selected separately."""
    folder = Path(str(path).strip()).expanduser()
    if folder.name.casefold() == "walkandrun" and ";" not in str(path):
        folder = folder.parent
    return folder.as_posix()


# Mirror the resolved Isaac joint order without importing the simulator during
# offline preprocessing. The AMP environment checks this against OmniLoco.
G1_JOINT_ORDER = tuple(
    f"{side}{name}_joint"
    for name in (
        "hip_pitch", "waist_yaw", "hip_roll", "waist_roll", "hip_yaw", "waist_pitch",
        "knee", "shoulder_pitch", "ankle_pitch", "shoulder_roll", "ankle_roll",
        "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw",
    )
    for side in (("left_", "right_") if not name.startswith("waist") else ("",))
)
FRAME_DIM = 67  # Existing pelvis state for RSI, evaluation and offline audits.

# WalkandRun omits the two fixed hand links. Reconstruct the G1 palm origins
# from the wrist-yaw links using the Rev10 left/right_hand_palm_joint offsets.
ENDPOINT_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
PALM_OFFSETS = ((.0415, .003, 0.), (.0415, -.003, 0.))
DISC_FRAME_DIM = 2 * len(G1_JOINT_ORDER) + 3 * len(ENDPOINT_BODIES)


@lru_cache(maxsize=8)
def _palm_offsets(device, dtype):
    # Avoid a host-to-device copy on every physics observation.
    return torch.tensor(PALM_OFFSETS, device=device, dtype=dtype).unsqueeze(0)


def _rotate(q, v, *, inverse=False):
    """Apply unit wxyz quaternions to broadcastable batches of points."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2 * torch.linalg.cross(xyz, v)
    return v + (-w if inverse else w) * t + torch.linalg.cross(xyz, t)


def disc_frame(data, body_ids):
    """G1 joint positions, velocities and four pelvis-relative endpoints (70-D)."""
    rel = data.body_link_pos_w[:, body_ids] - data.root_link_pos_w[:, None]
    wrists = data.body_link_quat_w[:, body_ids[:2]]
    rel[:, :2] += _rotate(wrists, _palm_offsets(rel.device, rel.dtype))
    local = _rotate(data.root_link_quat_w[:, None], rel, inverse=True)
    return torch.cat((data.joint_pos, data.joint_vel, local.flatten(1)), dim=-1)

# The policy sees a forward height map. None of these rays enter the discriminator.
AMP_POLICY_TERMS = (
    ("height_scan", 16 * 17), ("velocity_command", 3), ("projected_gravity", 3),
    ("base_ang_vel", 3), ("joint_pos_rel", 29), ("joint_vel", 29), ("last_action", 29),
)
AMP_POLICY_DIM = sum(width for _, width in AMP_POLICY_TERMS)
AMP_RUN_NAMES = {
    "mixed": f"amp_obs{AMP_POLICY_DIM}_scale1_php100_walk17_lsgan",
    "walkandrun": f"amp_obs{AMP_POLICY_DIM}_scale1_walk17_lsgan",
}


def validate_front_scan(ray_starts):
    """Check one sensor's local ray origins after the offset, before yaw rotation."""
    # Isaac Lab's xy ordering varies x fastest. Also reject a centred half-size
    # scan, which would have the correct input width but still see behind the base.
    index = torch.arange(16 * 17, device=ray_starts.device)
    xy = torch.stack((index % 16, index // 16 - 8), dim=-1).to(ray_starts.dtype) * 0.1
    if ray_starts.shape != (16 * 17, 3) or not torch.allclose(ray_starts[:, :2], xy, atol=1e-6, rtol=0):
        raise RuntimeError("Expected 272 forward rays in xy order, x=[0, 1.5], y=[-0.8, 0.8] m.")


def amp_frame(lin_vel_b, ang_vel_b, gravity_b, joint_pos, joint_vel):
    """Pelvis-frame velocities, unit down vector and absolute q, qdot (SI)."""
    return torch.cat((lin_vel_b, ang_vel_b, gravity_b, joint_pos, joint_vel), dim=-1)


def robot_frame(data):
    # Expert velocities come from the pelvis origin, not the offset COM.
    return amp_frame(
        data.root_link_lin_vel_b, data.root_link_ang_vel_b, data.projected_gravity_b,
        data.joint_pos, data.joint_vel,
    )
