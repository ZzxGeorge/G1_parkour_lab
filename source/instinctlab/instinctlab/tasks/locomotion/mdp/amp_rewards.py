"""Phase-free TienKung-Lab walking terms adapted to Isaac Lab managers.

Reference: Open-X-Humanoid/TienKung-Lab e09a70b, legged_lab/mdp/rewards.py.
G1 uses wxyz rotations and pelvis as its root. Quantities here are unweighted
rates. RewardManager applies the weight and control timestep exactly once.
"""

import torch


def _inverse_rotate(q, vector):
    """Express a world vector in the frame of a unit wxyz quaternion."""
    xyz = q[..., 1:]
    cross = torch.linalg.cross(xyz, vector)
    return vector + 2.0 * (torch.linalg.cross(xyz, cross) - q[..., :1] * cross)


def track_lin_vel_xy_yaw_frame_exp(env, command_name, std):
    """Rotate root COM velocity into the yaw-only frame of the pelvis."""
    data = env.scene["robot"].data
    cmd = env.command_manager.get_command(command_name)
    vx, vy = data.root_lin_vel_w[:, :2].unbind(-1)
    heading = data.heading_w
    c, s = heading.cos(), heading.sin()
    dx = c * vx + s * vy - cmd[:, 0]
    dy = c * vy - s * vx - cmd[:, 1]
    return torch.exp(-(dx.square() + dy.square()) / std**2)


def track_ang_vel_z_world_exp(env, command_name, std):
    yaw_rate = env.scene["robot"].data.root_ang_vel_w[:, 2]
    error = yaw_rate - env.command_manager.get_command(command_name)[:, 2]
    return torch.exp(-error.square() / std**2)


def joint_power(env):
    """L2 norm in watts. Implicit actuators only provide an estimate of torque."""
    data = env.scene["robot"].data
    return (data.applied_torque * data.joint_vel).norm(dim=-1)


def action_rate_l2(env):
    """TienKung's history buffer fills both slots with the first action after reset."""
    actions = env.action_manager
    delta = actions.action - actions.prev_action
    return delta.square().sum(-1).masked_fill(env.amp_first_action, 0.0)


def body_orientation_l2(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    q = data.body_quat_w[:, asset_cfg.body_ids[0]]
    return _inverse_rotate(q, data.GRAVITY_VEC_W)[:, :2].square().sum(-1)


def termination_penalty(env):
    """Exclude timeouts even if a contact triggers on the same step."""
    return (env.reset_terminated & ~env.reset_time_outs).float()


def feet_slide(env, asset_cfg, sensor_cfg):
    """Sum horizontal ankle COM speeds for recent contacts, even at zero command."""
    history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history
    contact = history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1) > 1.0
    velocity = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return (contact * velocity.norm(dim=-1)).sum(-1)


def excess_foot_load(env, sensor_cfg, threshold, cap):
    fz = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return (fz.norm(dim=-1) - threshold).clamp(min=0.0, max=cap)


def feet_too_near(env, asset_cfg, threshold):
    pos = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids]
    return (threshold - (pos[:, 0] - pos[:, 1]).norm(dim=-1)).clamp_min(0.0)


def feet_stumble(env, sensor_cfg):
    """A lateral impact on either foot counts once per step."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
    return (force[..., :2].norm(dim=-1) > 5.0 * force[..., 2].abs()).any(dim=-1).float()


def idle_posture(env, asset_cfg, command_name, threshold, pose_scale=1.0):
    """Shape the rest posture without changing reset poses or PD target offsets."""
    data = env.scene[asset_cfg.name].data
    cmd = env.command_manager.get_command(command_name)
    idle = cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() < threshold
    target = data.default_joint_pos[:, asset_cfg.joint_ids]
    if pose_scale != 1.0:
        target = target * pose_scale
    delta = data.joint_pos[:, asset_cfg.joint_ids] - target
    return delta.abs().sum(-1) * idle


def joint_action_l1(env, asset_cfg):
    """Penalize the selected policy outputs before joint target scaling/offset.

    The AMP teacher checks action order against the articulation at startup.
    TienKung clips these values to ±100. This does not alter G1 control.
    """
    return env.action_manager.action[:, asset_cfg.joint_ids].abs().clamp_max(100.0).sum(-1)


def feet_y_distance(env, asset_cfg, command_name, minimum, maximum, lateral_threshold, yaw_threshold):
    """Penalize signed span outside a band. Crossed feet retain a negative span."""
    data = env.scene[asset_cfg.name].data
    feet = data.body_pos_w[:, asset_cfg.body_ids]
    span = _inverse_rotate(data.root_link_quat_w, feet[:, 0] - feet[:, 1])[:, 1]
    command = env.command_manager.get_command(command_name)
    straight = (command[:, 1].abs() < lateral_threshold) & (command[:, 2].abs() < yaw_threshold)
    return (span - span.clamp(minimum, maximum)).abs() * straight
