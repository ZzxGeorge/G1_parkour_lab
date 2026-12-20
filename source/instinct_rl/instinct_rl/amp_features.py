"""Simulator-independent G1 AMP feature contract, also used by the offline audit."""

from pathlib import Path

import torch


MOTION_BUNDLE_PATH = "data/amp_locomotion"
DEFAULT_MOTION_PATH = f"{MOTION_BUNDLE_PATH}/WalkandRun"
DEFAULT_STYLE_COEF = 0.003  # Per 50 Hz step. PPO applies this once, without another dt.


def training_motion_path(path):
    """Older launch commands set AMP_MOTION_DIR to the parent of both sources."""
    folder = Path(str(path).strip()).expanduser()
    if folder.name.casefold() == Path(MOTION_BUNDLE_PATH).name:
        folder = folder / "WalkandRun"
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
FRAME_DIM = 67

# The policy sees a forward height map. None of these rays enter the discriminator.
AMP_POLICY_TERMS = (
    ("height_scan", 16 * 17), ("velocity_command", 3), ("projected_gravity", 3),
    ("base_ang_vel", 3), ("joint_pos_rel", 29), ("joint_vel", 29), ("last_action", 29),
)
AMP_POLICY_DIM = sum(width for _, width in AMP_POLICY_TERMS)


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
