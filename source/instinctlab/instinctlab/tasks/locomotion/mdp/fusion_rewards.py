"""Fusion-only rates. The reward manager applies each weight and dt once."""

from functools import lru_cache

import torch
from isaaclab.utils.math import quat_apply


def dual_speed_tracking(env, command_name, narrow_std, broad_std):
    """Yaw-frame planar velocity, with equal emphasis on two tracking scales."""
    data = env.scene["robot"].data
    vx, vy = data.root_lin_vel_w[:, :2].unbind(-1)
    c, s = data.heading_w.cos(), data.heading_w.sin()
    command = env.command_manager.get_command(command_name)
    error2 = (c*vx + s*vy - command[:, 0]).square() + (c*vy - s*vx - command[:, 1]).square()
    return .5 * (torch.exp(-error2 / narrow_std**2) + torch.exp(-error2 / broad_std**2))


def flight_low_speed(env, command_name, sensor_cfg, speed_range, yaw_limit, minimum_air_time):
    """Penalize prolonged double flight only for slow non-turning commands."""
    command = env.command_manager.get_command(command_name)
    speed = command[:, :2].norm(dim=-1)
    walking = (speed >= speed_range[0]) & (speed <= speed_range[1]) & (command[:, 2].abs() < yaw_limit)
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    return (walking & (air > minimum_air_time).all(dim=1)).float()


@lru_cache(maxsize=8)
def _site_vector(offset, device, dtype):
    # Avoid a per-step CPU-to-GPU copy of the constant ankle-frame offset.
    return torch.tensor(offset, device=device, dtype=dtype)


def feet_clearance(env, asset_cfg, command_name, target_height, command_threshold, site_offset):
    """Unitree RL mjlab's flat-ground clearance cost for the two G1 foot sites.

    The reference uses MuJoCo sites. Rev10 has the same sole geometry but
    Isaac Lab exposes ankle links, so reconstruct site pose AND velocity.
    Only a moving foot incurs a cost. No support, gait phase or air-time gate.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    quat = data.body_link_quat_w[:, ids]
    local = _site_vector(tuple(site_offset), quat.device, quat.dtype)
    arm = quat_apply(quat, local.expand(*quat.shape[:-1], 3))
    height = data.body_link_pos_w[:, ids, 2] + arm[..., 2] - env.scene.env_origins[:, 2:3]

    # body_lin_vel_w is the COM velocity. The lever arm here starts at the
    # link origin, so use the link twist, including rotation during pivots.
    twist = data.body_link_vel_w[:, ids]
    velocity = twist[..., :3] + torch.linalg.cross(twist[..., 3:], arm)
    cost = ((height - target_height).abs() * velocity[..., :2].norm(dim=-1)).sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    active = cmd[:, :2].norm(dim=1) + cmd[:, 2].abs() > command_threshold
    return cost * active
