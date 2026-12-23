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


def foot_site_kinematics(env, asset_cfg, site_offset):
    """Sole site heights above the environment origin and world velocities."""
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
    return height, velocity


def feet_clearance(env, asset_cfg, command_name, target_height, command_threshold, site_offset):
    """Unitree RL mjlab's flat-ground clearance cost for the two G1 foot sites.

    The reference uses MuJoCo sites. Rev10 has the same sole geometry but
    Isaac Lab exposes ankle links, so reconstruct site pose AND velocity.
    Only a moving foot incurs a cost. No support, gait phase or air-time gate.
    """
    height, velocity = foot_site_kinematics(env, asset_cfg, site_offset)
    cost = ((height - target_height).abs() * velocity[..., :2].norm(dim=-1)).sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    active = cmd[:, :2].norm(dim=1) + cmd[:, 2].abs() > command_threshold
    return cost * active


def _turn(command, turn_gate):
    max_xy, min_yaw = turn_gate
    return (command[:, :2].norm(dim=1) <= max_xy) & (command[:, 2].abs() >= min_yaw)


def _step_gates(command, turn_gate, side_gate):
    max_x, min_y, max_yaw = side_gate
    x, y, yaw = command.abs().unbind(dim=1)
    side = (x <= max_x) & (y >= min_y) & (yaw <= max_yaw)
    return _turn(command, turn_gate), side


def loaded_foot_spin(env, command_name, sensor_cfg, asset_cfg, turn_gate, side_gate, load_range, deadzone, cap):
    """Suppress vertical-axis rotation under load, including pivots about a stationary site."""
    turn, side = _step_gates(env.command_manager.get_command(command_name), turn_gate, side_gate)
    sensor = env.scene.sensors[sensor_cfg.name].data
    fz = sensor.net_forces_w[:, sensor_cfg.body_ids, 2]
    # Sensor and articulation indices are resolved independently in left/right order.
    omega_z = env.scene[asset_cfg.name].data.body_link_vel_w[:, asset_cfg.body_ids, 5]
    load = ((fz - load_range[0]) / (load_range[1] - load_range[0])).clamp(0., 1.)
    raw = (load * (omega_z.abs() - deadzone).relu()).sum(dim=1)
    cost = (turn | side) * raw.clamp(0., cap)
    # Snapshot only for the opt-in logger. Never reuse data across manager calls:
    # a command can switch or a row can auto-reset immediately after rewards.
    log = getattr(env, "fusion_step_diagnostics", None)
    if isinstance(log, dict):
        log.update(turn=turn, side=side, loaded_foot_spin=cost, spin_unclipped=raw, foot_omega_z=omega_z)
    return cost


def moving_swing_clearance(env, command_name, sensor_cfg, asset_cfg, turn_gate, side_gate, site_offset,
                           support_force, swing_force, min_time, lift_range, yaw_radius, motion_scale,
                           air_window, progress_ratio, progress_floor):
    """Credit a moving, elevated swing foot only while the other foot supports actual progress."""
    command = env.command_manager.get_command(command_name)
    turn, side = _step_gates(command, turn_gate, side_gate)
    sensor = env.scene.sensors[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    fz = sensor.net_forces_w[:, ids, 2]
    contact = sensor.current_contact_time[:, ids]
    air = sensor.current_air_time[:, ids]
    support = (fz > support_force) & (contact >= min_time)
    swing = (fz < swing_force) & (contact == 0.) & (air >= min_time)
    valid = swing & support.flip(1)

    height, velocity = foot_site_kinematics(env, asset_cfg, site_offset)
    lift = ((height - height.flip(1) - lift_range[0]) / (lift_range[1] - lift_range[0])).clamp(0., 1.)
    data = env.scene[asset_cfg.name].data
    omega_z = data.body_link_vel_w[:, asset_cfg.body_ids, 5]
    # Convert yaw rate to an equivalent tangential speed (m/s) for swing reorientation.
    speed = (velocity[..., :2].square().sum(dim=-1) + (yaw_radius * omega_z).square()).sqrt()
    motion = (speed / motion_scale).tanh()
    window = ((air_window[1] - air) / (air_window[1] - air_window[0])).clamp(0., 1.)

    vx, vy = data.root_lin_vel_w[:, :2].unbind(dim=-1)
    lateral = data.heading_w.cos() * vy - data.heading_w.sin() * vx
    actual = torch.where(turn, data.root_ang_vel_w[:, 2], lateral)
    target = torch.where(turn, command[:, 2], command[:, 1])
    progress = (target.sign() * actual / (progress_ratio * target.abs()).clamp_min(progress_floor)).clamp(0., 1.)
    bonus = (turn | side) * progress * (valid * lift * motion * window).sum(dim=1)
    log = getattr(env, "fusion_step_diagnostics", None)
    if isinstance(log, dict):
        # Same contact-clock test as ContactSensor.compute_first_contact(step_dt).
        landing = (contact > 0.) & (contact < env.step_dt + 1.e-8)
        log.update(moving_swing_clearance=bonus, valid_swing=valid, site_z=height, landing=landing)
    return bonus


def turn_flight(env, command_name, sensor_cfg, turn_gate, minimum_air_time):
    """Extend the existing low-speed double-flight guard to pivots alone."""
    turn = _turn(env.command_manager.get_command(command_name), turn_gate)
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    cost = (turn & (air > minimum_air_time).all(dim=1)).float()
    log = getattr(env, "fusion_step_diagnostics", None)
    if isinstance(log, dict):
        log["turn_flight"] = cost
    return cost
