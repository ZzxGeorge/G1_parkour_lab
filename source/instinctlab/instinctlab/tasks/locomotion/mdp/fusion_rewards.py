"""Fusion-only rates. The reward manager applies each weight and dt once."""

import torch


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
