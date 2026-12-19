"""Vectorized locomotion-only rewards for the G1 AMP teacher.

Use Isaac Lab's wxyz link poses, SI velocities and force sensors. No gait
clock, reference phase, reset flags or discriminator information is needed.
"""

import torch


def _rotate(q, vector, inverse=False):
    """Rotate batched 3-vectors by unit wxyz quaternions."""
    xyz = q[..., 1:]
    cross = torch.linalg.cross(xyz, vector)
    w = -q[..., :1] if inverse else q[..., :1]
    return vector + 2.0 * (w * cross + torch.linalg.cross(xyz, cross))


def _command_size(command):
    return command[:, :2].norm(dim=-1) + command[:, 2].abs()


def track_torso_velocity(env, asset_cfg, command_name, std_xy, std_z):
    """Track torso velocity with a zero vertical target in the command's pelvis yaw frame."""
    data = env.scene[asset_cfg.name].data
    cmd = env.command_manager.get_command(command_name)
    vx, vy, vz = data.body_link_lin_vel_w[:, asset_cfg.body_ids[0]].unbind(-1)
    heading = data.heading_w
    c, s = heading.cos(), heading.sin()
    dx = c * vx + s * vy - cmd[:, 0]
    dy = c * vy - s * vx - cmd[:, 1]
    return torch.exp(-(dx.square() + dy.square()) / std_xy**2 - vz.square() / std_z**2)


def track_torso_rotation(env, asset_cfg, command_name, std_yaw, std_tilt):
    """Keep yaw tracking sharp while allowing natural roll/pitch during walking."""
    data = env.scene[asset_cfg.name].data
    torso = asset_cfg.body_ids[0]
    omega = data.body_link_ang_vel_w[:, torso]
    local = _rotate(data.body_link_quat_w[:, torso], omega, inverse=True)
    yaw_error = omega[:, 2] - env.command_manager.get_command(command_name)[:, 2]
    return torch.exp(-yaw_error.square() / std_yaw**2 - local[:, :2].square().sum(-1) / std_tilt**2)


def pelvis_stability(env, std):
    """Bounded pelvis roll/pitch rate reward. Pure yaw is unconstrained."""
    omega = env.scene["robot"].data.root_link_ang_vel_b
    return torch.exp(-omega[:, :2].square().sum(-1) / std**2)


def joint_power(env):
    """L2 norm in watts. Implicit actuators only provide an estimate of torque."""
    data = env.scene["robot"].data
    return (data.applied_torque * data.joint_vel).norm(dim=-1)


def idle_posture(env, asset_cfg, command_name, threshold):
    """Relax the default-pose prior completely during motion, including pivoting."""
    data = env.scene[asset_cfg.name].data
    idle = _command_size(env.command_manager.get_command(command_name)) < threshold
    delta = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    return delta.abs().sum(-1) * idle


def foot_slip(env, asset_cfg, sensor_cfg, command_name, command_threshold, contact_threshold):
    """Squared horizontal speed at the sole centre of each loaded, moving foot.

    Rev10 heel and toe spheres are at x=-0.05 and +0.12 m, bottom z=-0.035 m.
    Use the velocity of their midpoint, not the ankle COM. The contact sensor
    reports net force, so upward load is a proxy for ground contact on the plane.
    """
    data = env.scene[asset_cfg.name].data
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    velocity = data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    omega = data.body_link_ang_vel_w[:, asset_cfg.body_ids]
    offset = torch.zeros_like(velocity)
    offset[..., 0] = 0.035
    offset[..., 2] = -0.035
    lever = _rotate(data.body_link_quat_w[:, asset_cfg.body_ids], offset)
    sole = velocity + torch.linalg.cross(omega, lever)
    slip = (sole[..., :2].square().sum(-1) * (forces > contact_threshold)).sum(-1)
    moving = _command_size(env.command_manager.get_command(command_name)) > command_threshold
    return slip * moving


def excess_foot_load(env, sensor_cfg, threshold, cap):
    """Bound the cost of unusually large vertical loads at the two ankles."""
    fz = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return (fz.norm(dim=-1) - threshold).clamp(min=0.0, max=cap)


def feet_too_close(env, asset_cfg, minimum):
    """Minimum planar separation only. Do not prescribe a fixed step width."""
    pos = env.scene[asset_cfg.name].data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    return (minimum - (pos[:, 0] - pos[:, 1]).norm(dim=-1)).clamp_min(0.0)
