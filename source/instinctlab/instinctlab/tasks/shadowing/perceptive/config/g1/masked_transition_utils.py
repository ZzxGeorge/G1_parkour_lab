"""Simulator-independent state, masks and tracking math for the two-environment task."""

import math

import torch
import torch.nn.functional as F

APPROACH, CLIMB, EXIT, GOAL = 0, 1, 2, 3


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


def conjugate(q):
    result = q.clone()
    result[..., 1:] *= -1
    return result


def quat_rotate(q, vector):
    cross = 2 * torch.cross(q[..., 1:], vector, dim=-1)
    return vector + q[..., :1] * cross + torch.cross(q[..., 1:], cross, dim=-1)


def body_flat_orientation_l2(env, asset_cfg):
    """Squared horizontal gravity in selected link frames; yaw is unpenalized.

    Uses the task's fixed world -Z gravity, matching the root flat-orientation term.
    """
    quat = env.scene[asset_cfg.name].data.body_quat_w[:, asset_cfg.body_ids]
    gravity_w = quat.new_tensor([0., 0., -1.]).expand(*quat.shape[:-1], 3)
    gravity_b = quat_rotate(conjugate(quat), gravity_w)
    return gravity_b[..., :2].square().sum(dim=(-1, -2))


def body_ang_vel_xy_l2(env, asset_cfg):
    """Squared roll/pitch angular velocity in selected links' own frames."""
    data = env.scene[asset_cfg.name].data
    quat = data.body_quat_w[:, asset_cfg.body_ids]
    angular_vel_w = data.body_ang_vel_w[:, asset_cfg.body_ids]
    angular_vel_b = quat_rotate(conjugate(quat), angular_vel_w)
    return angular_vel_b[..., :2].square().sum(dim=(-1, -2))


def loco_env_count(env):
    fraction = float(env.cfg.loco_env_fraction)
    if env.num_envs < 2 or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Need num_envs >= 2 and 0 < loco_env_fraction < 1.")
    return max(1, min(env.num_envs - 1, round(env.num_envs * fraction)))


def group_ids(env):
    return (torch.arange(env.num_envs, device=env.device) >= loco_env_count(env)).long()


def effective_command(env, sampled):
    forward = torch.zeros_like(sampled)
    forward[:, 0] = 1.0
    return torch.where(group_ids(env).bool().unsqueeze(-1), forward, sampled)


def box_frame(env):
    box = env.scene["vault_box"].data
    axis = box.root_pos_w.new_tensor([0., env._motion.approach_sign, 0.]).expand(env.num_envs, -1)
    normal = quat_rotate(box.root_quat_w, axis)
    lateral = torch.stack((-normal[:, 1], normal[:, 0], torch.zeros_like(normal[:, 0])), -1)
    return box.root_pos_w, normal, lateral


def signed_front_distance(env):
    center, normal, _ = box_frame(env)
    return ((env.scene["robot"].data.root_pos_w - center) * normal).sum(-1) + env._motion.box_size[1] / 2


def goal_position(env):
    center, normal, _ = box_frame(env)
    old_quat = center.new_tensor(env._motion.box_quat).expand(env.num_envs, -1)
    delta = quat_mul(env.scene["vault_box"].data.root_quat_w, conjugate(old_quat))
    offset = center.new_tensor(env._motion.end_pos - env._motion.box_pos).expand(env.num_envs, -1)
    return center + quat_rotate(delta, offset) + normal * env.cfg.goal_extra_distance_m


def goal_delta(env):
    delta = goal_position(env) - env.scene["robot"].data.root_pos_w
    delta[:, 2] = 0
    return torch.where(group_ids(env).bool().unsqueeze(-1), delta, torch.zeros_like(delta))


def healthy_landing(env):
    data = env.scene["robot"].data
    height = data.default_root_state[:, 2] + env.scene.env_origins[:, 2]
    supported = env.scene["contact_forces"].data.net_forces_w[:, env._foot_ids].norm(dim=-1).amax(-1) > 1.
    healthy = ((data.root_pos_w[:, 2] - height).abs() < 0.2) & (data.projected_gravity_b[:, 2] < -0.7) & supported
    healthy &= data.joint_vel.abs().amax(-1) <= 50
    illegal = getattr(env, "_goal_illegal_body_ids", [])
    if len(illegal):
        contact = env.scene["contact_forces"].data.net_forces_w[:, illegal].norm(dim=-1) > 1.
        healthy &= ~contact.any(-1)
    return healthy


def refresh_task_state(env):
    """Position-gated, one-way masks; entering CLIMB starts its own reference clock."""
    stamp = getattr(env, "common_step_counter", 0)
    if env._task_state_stamp == stamp:
        return
    transition = group_ids(env).bool()
    progress = signed_front_distance(env)
    entering = transition & (env._phase == APPROACH) & (progress >= env.cfg.mask_entry_s_m)
    env._climb_entry_step[entering] = env.episode_length_buf[entering]
    env._reference_seed_time[entering] = env._motion.start_time
    env._phase[entering] = CLIMB
    leaving = transition & (env._phase == CLIMB) & (progress >= env.cfg.mask_exit_s_m)
    env._phase[leaving] = EXIT
    reached = (transition & (env._phase == EXIT) & (goal_delta(env).norm(dim=-1) < env.cfg.goal_radius_m)
               & healthy_landing(env))
    env._phase[reached] = GOAL
    env._task_state_stamp = stamp


def loco_mask(env):
    refresh_task_state(env)
    return (group_ids(env) == 0) | (env._phase != CLIMB)


def climb_mask(env):
    refresh_task_state(env)
    return (group_ids(env) == 1) & (env._phase == CLIMB)


def success(env):
    refresh_task_state(env)
    return (group_ids(env) == 1) & (env._phase == GOAL)


def reference_time(env):
    refresh_task_state(env)
    elapsed = (env.episode_length_buf - env._climb_entry_step).clamp_min(0) * env.step_dt
    time = env._reference_seed_time + elapsed
    time = torch.where(env._phase == APPROACH, torch.full_like(time, env._motion.start_time), time)
    time = torch.where(env._phase >= EXIT, torch.full_like(time, env._motion.end_time), time)
    return time.clamp(env._motion.start_time, env._motion.end_time)


def action_keep_stage_weights(env):
    """Training-only stage metadata. All loco-mask samples have exactly zero weight."""
    time = reference_time(env)
    split = float(env.cfg.action_keep_split_fraction) * env._motion.duration
    width = float(env.cfg.action_keep_blend_s)
    if not 0 < env.cfg.action_keep_split_fraction < 1 or not math.isfinite(width) or width < 0:
        raise ValueError("Action keeping needs a split fraction in (0,1) and a finite non-negative blend.")
    late = ((time - split) / width + .5).clamp(0, 1) if width > 0 else (time >= split).float()
    active = climb_mask(env).float()
    return torch.stack((active * (1 - late), active * late), -1)


def interpolate_motion(env, time_s):
    scaled = (time_s * env._motion.fps).clamp(0, env._motion.num_frames - 1)
    left = scaled.long()
    right = (left + 1).clamp_max(env._motion.num_frames - 1)
    result = {}
    for key, values in env._motion_tensors.items():
        weight = (scaled - left).reshape((-1,) + (1,) * (values.ndim - 1))
        a, b = values[left], values[right]
        if "quat" in key:
            b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
        result[key] = a * (1 - weight) + b * weight
        if "quat" in key:
            result[key] = F.normalize(result[key], dim=-1)
    return result


def transform_reference(env, sampled):
    result = dict(sampled)
    center = env.scene["vault_box"].data.root_pos_w
    old_quat = center.new_tensor(env._motion.box_quat).expand(len(center), -1)
    delta = quat_mul(env.scene["vault_box"].data.root_quat_w, conjugate(old_quat))
    old_center = center.new_tensor(env._motion.box_pos)
    for key in ("root_pos", "body_pos"):
        extra = sampled[key].ndim == 3
        result[key] = (center[:, None] if extra else center) + quat_rotate(
            delta[:, None] if extra else delta, sampled[key] - old_center)
    for key in ("root_quat", "body_quat"):
        result[key] = quat_mul(delta[:, None] if sampled[key].ndim == 3 else delta, sampled[key])
    for key in ("root_vel", "root_ang_vel", "body_vel"):
        result[key] = quat_rotate(delta[:, None] if sampled[key].ndim == 3 else delta, sampled[key])
    return result


def reference_targets(env):
    stamp = getattr(env, "common_step_counter", 0)
    if env._reference_cache_stamp != stamp:
        env._reference_cache = transform_reference(env, interpolate_motion(env, reference_time(env)))
        env._reference_cache_stamp = stamp
    return env._reference_cache


def group_observation(env):
    return F.one_hot(group_ids(env), 2).float()


def mask_observation(env):
    return torch.stack((loco_mask(env), climb_mask(env), success(env)), -1).float()


def reference_observation(env):
    target = reference_targets(env)
    value = torch.cat((target["joint_pos"], reference_time(env).unsqueeze(-1) / env._motion.duration,
                       target["root_pos"] - env.scene["robot"].data.root_pos_w), -1)
    return torch.where(climb_mask(env).unsqueeze(-1), value, torch.zeros_like(value))


def climb_tracking(env, kind: str, std: float):
    target = reference_targets(env)
    data = env.scene["robot"].data
    if kind == "joint_pos":
        error = (data.joint_pos - target[kind]).square().mean(-1)
    elif kind in ("root_pos", "root_vel"):
        actual = data.root_pos_w if kind == "root_pos" else data.root_lin_vel_w
        error = (actual - target[kind]).square().sum(-1)
    elif kind == "body_pos":
        error = (data.body_pos_w[:, env._tracked_body_ids] - target[kind]).square().sum(-1).mean(-1)
    elif kind in ("root_quat", "body_quat"):
        actual = data.root_quat_w if kind == "root_quat" else data.body_quat_w[:, env._tracked_body_ids]
        angle = 2 * torch.acos((actual * target[kind]).sum(-1).abs().clamp(max=1))
        error = angle.square() if kind == "root_quat" else angle.square().mean(-1)
    else:
        raise ValueError(f"Unknown tracking term: {kind}")
    return torch.exp(-error / std**2)


def task_proximity(env):
    return torch.where(group_ids(env).bool(), torch.exp(-goal_delta(env).norm(dim=-1) / 2),
                       torch.zeros(env.num_envs, device=env.device))


def goal_reward(env):
    return success(env).float() / env.step_dt


def failure_signal(env):
    return (env.termination_manager.terminated & ~success(env)).float()


def transition_failure_penalty(env):
    return failure_signal(env) * group_ids(env).float() / env.step_dt


def transition_fallen(env):
    data = env.scene["robot"].data
    return group_ids(env).bool() & ((data.projected_gravity_b[:, 2] > -0.1)
        | (data.root_pos_w[:, 2] < env.scene.env_origins[:, 2] + 0.18)
        | (data.joint_vel.abs().amax(-1) > 50))


def transition_outside_corridor(env):
    center, _, lateral = box_frame(env)
    distance = ((env.scene["robot"].data.root_pos_w - center) * lateral).sum(-1).abs()
    return group_ids(env).bool() & (distance > env._motion.box_size[0] / 2 - env.cfg.corridor_margin_m)


def climb_stalled(env):
    elapsed = (env.episode_length_buf - env._climb_entry_step) * env.step_dt
    return climb_mask(env) & (elapsed > env.cfg.max_climb_time_s)


def yaw_quaternion(yaw):
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), -1)


def reset_transition(env, env_ids):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    groups = group_ids(env)
    transition = ids[groups[ids] == 1]
    env._phase[ids] = APPROACH
    env._reset_stage[ids] = -1
    env._climb_entry_step[ids] = 0
    env._reference_seed_time[ids] = env._motion.start_time
    box = env.scene["vault_box"]
    pose = box.data.default_root_state[ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[ids]
    pose[groups[ids] == 0, 2] -= 100.
    randomize = env.cfg.reset_randomization
    if randomize and transition.numel():
        active = groups[ids] == 1
        xy = env.cfg.box_xy_jitter_m
        pose[active, :2] += torch.empty((len(transition), 2), device=env.device).uniform_(-xy, xy)
        yaw = torch.empty(len(transition), device=env.device).uniform_(-env.cfg.box_yaw_jitter_rad,
                                                                 env.cfg.box_yaw_jitter_rad)
        pose[active, 3:7] = quat_mul(yaw_quaternion(yaw), pose[active, 3:7])
    box.write_root_pose_to_sim(pose, env_ids=ids)
    box.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), env_ids=ids)
    if transition.numel():
        if env.cfg.reset_front_only:
            stages = torch.zeros(len(transition), device=env.device, dtype=torch.long)
        else:
            weights = torch.tensor(env.cfg.reset_stage_weights, device=env.device)
            stages = torch.multinomial(weights, len(transition), replacement=True)
        env._reset_stage[transition] = stages
        env._phase[transition] = torch.where(stages == 1, CLIMB,
                                             torch.where(stages >= 2, EXIT, APPROACH))
        low, high = env.cfg.climb_reset_fraction_range
        fractions = low + (high - low) * torch.rand(len(transition), device=env.device)
        env._reference_seed_time[transition[stages == 1]] = fractions[stages == 1] * env._motion.duration
        sampled = interpolate_motion(env, env._reference_seed_time)
        targets = transform_reference(env, sampled)
        robot = env.scene["robot"]
        seeded = transition[stages == 1]
        if seeded.numel():
            robot.write_root_pose_to_sim(torch.cat((targets["root_pos"][seeded], targets["root_quat"][seeded]), -1),
                                        env_ids=seeded)
            robot.write_root_velocity_to_sim(torch.cat((targets["root_vel"][seeded], targets["root_ang_vel"][seeded]), -1),
                                            env_ids=seeded)
            robot.write_joint_state_to_sim(targets["joint_pos"][seeded], targets["joint_vel"][seeded], env_ids=seeded)
        center, normal, lateral = box_frame(env)
        # Standing reset stages use locomotion's default joints, never the slow terminal reference pose.
        for stage in (0, 2, 3):
            selected = transition[stages == stage]
            if not selected.numel():
                continue
            bounds = (env.cfg.front_extra_distance_range_m if stage == 0 else
                      env.cfg.exit_extra_distance_range_m if stage == 2 else env.cfg.goal_reset_distance_range_m)
            distance = (torch.empty(len(selected), device=env.device).uniform_(*bounds) if randomize else
                        torch.full((len(selected),), sum(bounds) / 2, device=env.device))
            if stage == 0:
                position = targets["root_pos"][selected] - normal[selected] * distance.unsqueeze(-1)
            else:
                end_time = torch.full((env.num_envs,), env._motion.end_time, device=env.device)
                end = transform_reference(env, interpolate_motion(env, end_time))["root_pos"]
                position = (end[selected] + normal[selected] * distance.unsqueeze(-1) if stage == 2 else
                            goal_position(env)[selected] - normal[selected] * distance.unsqueeze(-1))
            root = robot.data.default_root_state[selected, :7].clone()
            root[:, :3] += env.scene.env_origins[selected]
            root[:, :2] = position[:, :2]
            if randomize:
                jitter = torch.empty(len(selected), 1, device=env.device).uniform_(-env.cfg.reset_lateral_jitter_m,
                                                                               env.cfg.reset_lateral_jitter_m)
                root[:, :2] += lateral[selected, :2] * jitter
            yaw = torch.atan2(normal[selected, 1], normal[selected, 0])
            root[:, 3:7] = yaw_quaternion(yaw)
            robot.write_root_pose_to_sim(root, env_ids=selected)
            robot.write_root_velocity_to_sim(torch.zeros(len(selected), 6, device=env.device), env_ids=selected)
            joints = robot.data.default_joint_pos[selected]
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=selected)
    env._task_state_stamp = env._reference_cache_stamp = -1
