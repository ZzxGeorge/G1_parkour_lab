"""Tensor-only Stage III rewards and routing, importable without the simulator."""

import math

import torch
import torch.nn.functional as F

LOCO, SKILL, TRANSITION = 0, 1, 2


def quat_rotate(quat, vector):
    cross = 2 * torch.cross(quat[:, 1:], vector, dim=-1)
    return vector + quat[:, :1] * cross + torch.cross(quat[:, 1:], cross, dim=-1)


def yaw_frame_velocity(quat, velocity):
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cosine, sine = yaw.cos(), yaw.sin()
    vx, vy, vz = velocity.unbind(-1)
    return torch.stack((cosine * vx + sine * vy, -sine * vx + cosine * vy, vz), dim=-1)


def group_ids(env):
    ids = torch.arange(env.num_envs, device=env.device)
    return torch.where(ids < env.num_envs // 4, LOCO,
                       torch.where(ids < env.num_envs // 2, SKILL, TRANSITION))


def group_one_hot(env):
    return F.one_hot(group_ids(env), 3).float()


def velocity_command(env):
    """Effective actor/reward command: sampled Loco, constant [1, 0, 0] for Skill/Transition."""
    sampled = env.command_manager.get_command("base_velocity")
    forward = torch.zeros_like(sampled)
    forward[:, 0] = 1.0
    return torch.where((group_ids(env) == LOCO).unsqueeze(-1), sampled, forward)


def velocity_arrow_data(env, command=None):
    """Green commanded / blue measured planar velocity arrows, in world space above each robot."""
    data = env.scene["robot"].data
    command_xy = (velocity_command(env) if command is None else command)[:, :2]
    actual_xy = data.root_lin_vel_w[:, :2]
    w, x, y, z = data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    headings = torch.cat((yaw + torch.atan2(command_xy[:, 1], command_xy[:, 0]),
                          torch.atan2(actual_xy[:, 1], actual_xy[:, 0])))
    speeds = torch.cat((command_xy.norm(dim=-1), actual_xy.norm(dim=-1)))
    orientations = data.root_quat_w.new_zeros((2 * env.num_envs, 4))
    orientations[:, 0] = torch.cos(headings / 2)
    orientations[:, 3] = torch.sin(headings / 2)
    scales = data.root_pos_w.new_full((2 * env.num_envs, 3), 0.10)
    scales[:, 0] = speeds * env.cfg.stage3_velocity_arrow_scale
    scales[speeds < 1e-4] = 0.0  # Hide stopped arrows without undefined direction/NaNs.
    command_pos = data.root_pos_w.clone()
    command_pos[:, 2] += env.cfg.stage3_velocity_arrow_height
    actual_pos = command_pos.clone()
    actual_pos[:, 2] += env.cfg.stage3_velocity_arrow_separation
    return {"translations": torch.cat((command_pos, actual_pos)), "orientations": orientations,
            "scales": scales, "marker_indices": torch.cat((
                torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
                torch.ones(env.num_envs, dtype=torch.long, device=env.device)))}


def validate_reset_distances(cfg):
    for name in ("stage3_front_distance_range", "stage3_exit_distance_range"):
        bounds = getattr(cfg, name)
        if len(bounds) != 2 or not all(math.isfinite(float(value)) for value in bounds):
            raise ValueError(f"{name} must contain two finite distances in meters.")
        if not 0.0 <= bounds[0] <= bounds[1]:
            raise ValueError(f"{name} requires 0 <= minimum <= maximum.")
    for name in ("stage3_play_front_distance", "stage3_play_exit_distance"):
        value = getattr(cfg, name)
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative distance in meters.")


def standing_face_distances(env, front_mask, randomize: bool = True):
    """Positive pelvis-to-face clearance, configured independently on each side."""
    validate_reset_distances(env.cfg)
    if randomize:
        front_min, front_max = env.cfg.stage3_front_distance_range
        exit_min, exit_max = env.cfg.stage3_exit_distance_range
        lower = torch.where(front_mask, float(front_min), float(exit_min))
        upper = torch.where(front_mask, float(front_max), float(exit_max))
        return lower + (upper - lower) * torch.rand(front_mask.shape, device=front_mask.device)
    return torch.where(front_mask, float(env.cfg.stage3_play_front_distance),
                       float(env.cfg.stage3_play_exit_distance))


def env_marker_positions(env):
    positions = env.scene["robot"].data.root_pos_w.clone()
    positions[:, 2] = torch.maximum(positions[:, 2] + 0.95, env.scene.env_origins[:, 2] + 1.7)
    return positions


def box_frame(env):
    box = env.scene["vault_box"]
    axis = box.data.root_pos_w.new_tensor([0.0, env.cfg.stage3_approach_sign, 0.0]).expand(env.num_envs, -1)
    normal = quat_rotate(box.data.root_quat_w, axis)
    lateral = torch.stack((-normal[:, 1], normal[:, 0], torch.zeros_like(normal[:, 0])), dim=-1)
    return box.data.root_pos_w, normal, lateral


def goal_delta(env, offset: float = 1.5, skill_offset: float = 0.5):
    center, normal, _ = box_frame(env)
    # The skill goal stays near the recorded landing; transition goals require a longer exit.
    offsets = torch.where(group_ids(env) == SKILL, skill_offset, offset)
    goal = center + normal * (env.cfg.stage3_box_size[1] / 2 + offsets).unsqueeze(-1)
    delta = goal - env.scene["robot"].data.root_pos_w
    delta[:, 2] = 0.0
    return torch.where((group_ids(env) != LOCO).unsqueeze(-1), delta, torch.zeros_like(delta))


def reference_state(env):
    """Critic-only joint target and remaining time; zero outside the skill anchor."""
    ref = env.scene["motion_reference"]
    valid = group_ids(env) == SKILL
    remaining = (ref.assigned_motion_lengths - ref._timestamp).clamp_min(0).unsqueeze(-1)
    state = torch.cat((ref.reference_frame.joint_pos[:, 0], remaining), dim=-1)
    return torch.where(valid.unsqueeze(-1), state, torch.zeros_like(state))


def goal_status(env):
    elapsed = (env.episode_length_buf - env._stage3_goal_step).float() * env.step_dt
    reached = env._stage3_goal_reached
    return torch.stack((reached.float(), torch.where(reached, elapsed, torch.zeros_like(elapsed))), -1)


def track_velocity(env, angular: bool = False, std: float = 0.5):
    robot = env.scene["robot"]
    command = velocity_command(env)
    if angular:
        error = (robot.data.root_ang_vel_w[:, 2] - command[:, 2]).square()
    else:
        vel = yaw_frame_velocity(robot.data.root_quat_w, robot.data.root_lin_vel_w)
        error = (vel[:, :2] - command[:, :2]).square().sum(-1)
    return torch.exp(-error / std**2)


def proximity(env, sigma: float = 2.0, terminal: bool = False):
    # Eq. (9)/(10) use distance, not squared distance.
    reward = torch.exp(-goal_delta(env).norm(dim=-1) / sigma)
    if terminal:
        ref = env.scene["motion_reference"]
        # Match dataset_exhausted exactly; do not pay on both the last valid frame and the end step.
        finished = ~ref.data.validity[ref.ALL_INDICES, ref.aiming_frame_idx]
        finished &= ~env.termination_manager.terminated
        reward = reward * finished / env.step_dt  # one-shot magnitude, independent of control dt
    return reward


def goal_bonus(env, radius: float = 0.35):
    robot = env.scene["robot"]
    ground_z = env.scene.env_origins[:, 2]
    standing_z = robot.data.default_root_state[:, 2] + ground_z
    landed = ((robot.data.root_pos_w[:, 2] - standing_z).abs() < 0.2)
    upright = robot.data.projected_gravity_b[:, 2] < -0.7
    forces = env.scene["contact_forces"].data.net_forces_w[:, env._stage3_foot_ids]
    supported = forces.norm(dim=-1).amax(dim=-1) > 1.0
    reached = (goal_delta(env).norm(dim=-1) < radius) & landed & upright & supported
    reached &= group_ids(env) == TRANSITION
    reached &= ~env.termination_manager.terminated
    pulse = reached & ~env._stage3_goal_reached
    env._stage3_goal_step[pulse] = env.episode_length_buf[pulse]
    env._stage3_goal_reached |= reached
    return pulse.float() / env.step_dt


def recovered(env, recovery_s: float = 2.0):
    return ((group_ids(env) == TRANSITION) & env._stage3_goal_reached
            & ((env.episode_length_buf - env._stage3_goal_step) * env.step_dt >= recovery_s))


def fallen(env):
    data = env.scene["robot"].data
    return ((data.projected_gravity_b[:, 2] > -0.1)
            | (data.root_pos_w[:, 2] < env.scene.env_origins[:, 2] + 0.18)
            | (data.joint_vel.abs().amax(-1) > 50.0))


def outside_corridor(env, margin: float = 0.05):
    center, _, lateral = box_frame(env)
    side = ((env.scene["robot"].data.root_pos_w - center) * lateral).sum(-1).abs()
    return (group_ids(env) == TRANSITION) & (side > env.cfg.stage3_box_size[0] / 2 - margin)
