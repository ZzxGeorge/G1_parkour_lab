"""Observation and routing contract shared by the Composable height student and evaluation."""

import torch

# Each term is flattened independently, oldest frame first.
STUDENT_TERMS = (
    ("height_scan", 527, 1),
    ("velocity_command", 3, 1),
    ("projected_gravity", 3, 5),
    ("base_ang_vel", 3, 5),
    ("joint_pos_rel", 29, 5),
    ("joint_vel", 29, 5),
    ("last_action", 29, 5),
)
STUDENT_SCHEMA = tuple((name, dim * frames) for name, dim, frames in STUDENT_TERMS)
STUDENT_DIM = sum(dim for _, dim in STUDENT_SCHEMA)
GROUPS = ("loco", "up_original", "up_mirror", "down_original", "down_mirror")
GROUP_WEIGHTS = (0.5, 0.125, 0.125, 0.125, 0.125)


def sample_groups(ids: torch.Tensor, mode: str = "all") -> torch.Tensor:
    """Keep the sampling ratio independent of episode length and reset order."""
    if mode == "all":
        return torch.where(ids % 2 == 0, 0, (ids % 8 + 1) // 2)
    if mode == "skills":
        return ids % 4 + 1
    return torch.full_like(ids, GROUPS.index(mode))


def native_scan(raw_heights: torch.Tensor, teacher: str) -> torch.Tensor:
    """Project raw torso rays, before observation clipping, history or normalization.

    GridPattern(ordering='xy') varies x fastest. The three 10 cm grids share
    the same torso/yaw transform and vertical offset.
    """
    rays = raw_heights.reshape(-1, 17, 31)
    if teacher == "loco":     # x=[0, 1.5], y=[-.8, .8]
        return rays[:, :, 15:].flatten(1)
    if teacher == "mirror":   # x=[-1.5, 1.5], y=[-.4, .4]
        return rays[:, 4:13, :].flatten(1)
    raise ValueError(teacher)


def loco_platforms(poses, origins, loco, platform, top, thickness):
    """Keep all skill placements. Park every box on flat rows, use slot 0 (3x3) on platform rows."""
    z = poses[..., 2]
    parked = origins[:, 2:3] - 2. - torch.arange(z.shape[1], device=z.device)
    z.copy_(torch.where(loco[:, None], parked, z))
    centered = torch.zeros_like(poses[:, 0])
    centered[:, :3] = origins
    centered[:, 2] += top - thickness / 2
    centered[:, 3] = 1.
    poses[:, 0] = torch.where(platform[:, None], centered, poses[:, 0])
    return poses


def end_reason(group, at_end, timed_out, boundary, fall, lost, illegal):
    """Choose one outcome per outgoing row, giving physical failures priority."""
    skill = group != 0
    done = torch.where(skill, at_end, timed_out)
    reason = torch.where(done, 0, -1)
    reason = torch.where(~skill & boundary, 4, reason)
    reason = torch.where(skill & illegal, 3, reason)
    reason = torch.where(skill & lost, 2, reason)
    return torch.where(fall, 1, reason)


def supervision_end(group, start_index, score, reason, in_exit_lane, illegal):
    """End a training segment as soon as the *measured* support gate succeeds.

    A descent starting mid-step or in flight may have no measurable initial
    double support. Only for those interior starts, accept a stable recovery
    beyond the selected exit in its lane. Full starts retain the ordered gates.
    """
    down = group >= 3
    partial = (start_index > 0) & ~score["top_supported"] & in_exit_lane
    descent = score["beyond_exit"] & (score["landed"] | partial)
    success = (group > 0) & score["recovered"] & (~down | descent)
    success &= ~illegal & (reason != 1)
    # An illegal spawn can fire both contact terms. A successful transfer on
    # the same tick as tracking loss does not need further supervision.
    reason = torch.where(success, 0, reason)
    reason = torch.where(illegal, 3, reason)
    failure = (group > 0) & ~success & ((reason == 1) | (reason == 0))
    return reason, success, failure


@torch.no_grad()
def check_initial_batch(runner, env):
    """Opt-in server smoke probe. Check both frozen native policies before learning."""
    obs, info = env.get_observations()
    pack = info["observations"]
    group = pack["sample_group"].flatten().long()
    valid = pack["teacher_valid_mask"].flatten().bool()
    counts = torch.bincount(group[valid], minlength=len(GROUPS))
    if not (counts > 0).all() or obs.shape != (env.num_envs, STUDENT_DIM) or not torch.isfinite(obs).all():
        raise RuntimeError(f"Expected finite 995D observations and all five valid groups, got {obs.shape}, {counts}")
    print(f"[Height DAgger] valid rows {dict(zip(GROUPS, counts.tolist()))}")
    actions = obs.new_zeros((env.num_envs, 29))
    for teacher in runner.alg.teacher_adapters:
        spec = teacher.spec
        rows = valid & ((group > 0) == spec.route_id)
        native = pack[spec.obs_group][rows]
        norm = teacher.normalizer
        expected = teacher.actor.actor((native - norm.mean) / (norm.std + norm.eps))
        actual = teacher.act(native)
        torch.testing.assert_close(actual, expected)
        actions[rows] = actual
        print(f"[Height DAgger] {spec.name} {native.shape[1]}D: native mean matches adapter")
    next_obs, _, done, _ = env.step(actions)
    # The last term has five 29D slots. Only live rows keep the executed action.
    history = next_obs[:, -STUDENT_SCHEMA[-1][1]:].reshape(env.num_envs, 5, 29)
    torch.testing.assert_close(history[:, :-1], torch.zeros_like(history[:, :-1]))
    torch.testing.assert_close(history[:, -1], actions * (~done.bool())[:, None])
    env.reset()
