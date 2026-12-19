"""Evaluate an exact G1 PPO or AMP checkpoint under the same 50 Hz locomotion protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import amp_eval_utils as metrics
else:
    import amp_eval_utils as metrics


TASKS = {
    "Instinct-Unified-OmniLoco-G1-Play-v0": "g1_unified_omni_loco",
    "Instinct-Unified-OmniLoco-AMP-G1-Play-v0": "g1_unified_omni_loco_amp",
}
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def parse_args(launcher):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Exact model_*.pt with params/agent.yaml")
    parser.add_argument("--replicas", type=int, default=32, help="Number of environments per command sequence")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path, help="New JSON report")
    parser.add_argument("--states", type=Path, help="Optional new NPZ for supported forward walking states")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.replicas < 1 or not 0 <= args.seed < 2**32:
        parser.error("Expected --replicas >= 1 and --seed in [0, 2**32)")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file() or not args.checkpoint.match("model_*.pt"):
        parser.error("Specify one existing model_*.pt")
    for path, suffix in [(args.output, ".json"), (args.states, ".npz")]:
        if path is not None and (path.exists() or path.suffix != suffix):
            parser.error(f"Expected a new {suffix} file, got {path}")
    return args


def check_teacher(env, policy, normalizer, checkpoint):
    """Exercise the generic Stage 2 adapter on this Play task's observation."""
    import torch
    from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec

    obs, _ = env.get_observations()
    teacher = TeacherAdapter(
        TeacherSpec("loco", 0, str(checkpoint), "teacher_loco", obs.shape[-1], 29, require_normalizer=True),
        env.device,
    )
    teacher.configure_action_order(list(env.unwrapped.action_manager.get_term("joint_pos")._joint_names))
    obs_play, obs_teacher = normalizer(obs), teacher.normalizer(obs)
    play = policy(obs)
    label = teacher.act(obs)
    torch.testing.assert_close(obs_play, obs_teacher, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(play, label, rtol=1e-5, atol=1e-6)
    return {
        "policy_dim": obs.shape[-1],
        "height_scan_dim": env.get_obs_format()["policy"]["height_scan"][0],
        "normalizer_max_abs_diff": float((obs_play - obs_teacher).abs().max()),
        "action_max_abs_diff": float((play - label).abs().max()),
    }


def rollout(env, policy, args, commands, kicks):
    import torch
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat

    base = env.unwrapped
    robot, sensor = base.scene["robot"], base.scene["contact_forces"]
    foot_ids, _ = robot.find_bodies(FEET, preserve_order=True)
    sensor_ids, _ = sensor.find_bodies(FEET, preserve_order=True)
    term = base.command_manager.get_term("base_velocity")
    walk = metrics.case_slice("forward", args.replicas)
    push = metrics.case_slice("push", args.replicas)
    push_ids = torch.arange(push.start, push.stop, device=env.device)
    env.seed(args.seed)
    obs, _ = env.reset()
    data = robot.data
    initial = torch.cat((data.root_state_w, data.joint_pos, data.joint_vel), dim=-1)
    digest = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    previous = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    frames, states = [], []
    for step in range(metrics.STEPS):
        if step == metrics.CHANGE:
            velocity = data.root_state_w[push_ids, 7:13].clone()
            velocity[:, :2] += torch.as_tensor(kicks, device=env.device)
            robot.write_root_velocity_to_sim(velocity, env_ids=push_ids)
        if step in (0, metrics.CHANGE, metrics.RESUME):
            term.vel_command_b.copy_(torch.as_tensor(commands[step], device=env.device))
            term.is_standing_env.fill_(False)
            term.is_heading_env.fill_(False)
            term.time_left.fill_(metrics.STEPS * metrics.DT + 1)
            obs, _ = env.get_observations()

        action = policy(obs)
        invalid = ~torch.isfinite(action).all(dim=1) | ~torch.isfinite(obs).all(dim=1)
        action = action.masked_fill(invalid[:, None], 0)
        obs, reward, done, info = env.step(action)
        linear = quat_apply_inverse(yaw_quat(data.root_quat_w), data.root_lin_vel_w)
        velocity = torch.cat((linear[:, :2], data.root_ang_vel_w[:, 2:3]), dim=1)
        pose = torch.cat((data.root_pos_w[:, :2], data.heading_w[:, None]), dim=1)
        force_z = sensor.data.net_forces_w[:, sensor_ids, 2]
        speed = data.body_lin_vel_w[:, foot_ids, :2].norm(dim=-1)
        delta_sq = (action - previous).square().mean(dim=-1)
        finite = torch.isfinite(torch.cat((
            data.root_state_w, data.joint_pos, data.joint_vel, velocity, pose, force_z,
            speed, delta_sq[:, None], reward,
        ), dim=1)).all(dim=1)
        timeout = info["time_outs"] if "time_outs" in info else base.reset_time_outs
        frames.append({
            "velocity": velocity, "pose": pose, "force_z": force_z, "foot_speed": speed,
            "delta_sq": delta_sq, "reward": reward[:, 0].clone(), "done": done.bool(),
            "timeout": timeout.clone(), "invalid": invalid | ~finite,
        })
        if args.states:
            states.append({
                "base_pos_env": data.root_pos_w[walk] - base.scene.env_origins[walk],
                "base_quat_wxyz": data.root_quat_w[walk].clone(),
                # COM for reset_root_state, pelvis origin for AMP comparisons.
                "base_lin_vel_w": data.root_lin_vel_w[walk].clone(),
                "base_link_lin_vel_w": data.root_link_lin_vel_w[walk].clone(),
                "base_ang_vel_w": data.root_ang_vel_w[walk].clone(),
                "gravity_z": data.projected_gravity_b[walk, 2].clone(),
                "joint_pos": data.joint_pos[walk].clone(), "joint_vel": data.joint_vel[walk].clone(),
                "last_action": action[walk].clone(),
            })
        previous = action

    def stack(records):
        return {key: torch.stack([row[key] for row in records]).cpu().numpy() for key in records[0]}

    return digest, stack(frames), stack(states) if states else None


def run(args):
    import gymnasium as gym
    import torch
    import yaml
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from instinct_rl.runners import OnPolicyRunner
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    agent_file = args.checkpoint.parent / "params" / "agent.yaml"
    saved_cfg = yaml.safe_load(agent_file.read_text(encoding="utf-8"))
    if saved_cfg.get("experiment_name") != TASKS[args.task]:
        raise ValueError(f"Expected {TASKS[args.task]} in {agent_file}")
    commands, kicks = metrics.protocol(args.replicas, args.seed)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=commands.shape[1])
    cfg.seed = args.seed
    cfg.commands.base_velocity.debug_vis = False
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = None
    # The two teachers share the evaluation protocol, not a task-return scale.
    reward_definition = {
        "config": type(cfg.rewards).__name__,
        "weights": {name: term.weight for name, term in vars(cfg.rewards).items() if hasattr(term, "weight")},
        "includes_style": False,
    }
    agent = load_cfg_from_registry(args.task, "instinct_rl_cfg_entry_point")
    env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=env.device)
        joint_names = list(env.unwrapped.scene["robot"].joint_names)
        with torch.no_grad():
            comparison = check_teacher(env, policy, runner.normalizers["policy"], args.checkpoint)
            digest, trace, states = rollout(env, policy, args, commands, kicks)
    finally:
        env.close()

    report = {
        "task": args.task, "checkpoint": str(args.checkpoint), "stage2_adapter": comparison,
        "task_reward": reward_definition,
        "seed": args.seed, "replicas": args.replicas, "initial_state_sha256": digest,
        "push_delta_v_xy_world": kicks.tolist(), "dt_s": metrics.DT, "contact_threshold_n": metrics.CONTACT_N,
        "phase_edges_s": [0, metrics.CHANGE * metrics.DT, metrics.RESUME * metrics.DT, metrics.STEPS * metrics.DT],
        "cases": {},
    }
    for name in metrics.CASES:
        group = metrics.case_slice(name, args.replicas)
        case_trace = {key: value[:, group] for key, value in trace.items()}
        result, valid = metrics.summarize(name, case_trace, commands[:, group])
        report["cases"][name] = result
        if name == "forward" and states is not None:
            samples = metrics.walking_samples(states, case_trace, commands[:, group], valid)
            counts = np.bincount(samples["support"], minlength=4)[1:].tolist()
            report["states"] = {"path": str(args.states), "counts_left_right_double": counts}
            args.states.parent.mkdir(parents=True, exist_ok=True)
            with args.states.open("xb") as stream:
                np.savez_compressed(stream, **samples, joint_names=joint_names, seed=args.seed,
                                    checkpoint=str(args.checkpoint), dt_s=metrics.DT)
            if 0 in counts:
                print(f"[WARN] Incomplete support coverage (left/right/double): {counts}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"[G1] report={args.output} Stage 2={comparison}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    args = parse_args(AppLauncher)
    launcher = AppLauncher(args)
    try:
        run(args)
    finally:
        launcher.app.close()
