"""Play a 995D student or compare Stage 2M.1 and 3M.1 actors on paired Isaac starts."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.composable_parkour.evaluate_mirror import ROOT, launch_app


TASK = "Instinct-Composable-Stage3M1-PPO-995D-G1-Play-v0"


def parse_args(launcher, argv=None):
    from instinct_rl.composable_parkour.stage3m1_eval import CASES, GROUPS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", help="One or more student files")
    parser.add_argument("--baseline", type=Path, help="Stage 2M.1 student to re-evaluate on the same starts")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--play", choices=CASES, help="Watch one case and one student")
    selection.add_argument("--group", choices=GROUPS + CASES, default="all")
    parser.add_argument("--episodes", type=int, help="Per case, default 32 in evaluation or unlimited in GUI Play")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON report with each replica and paired changes")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if not args.checkpoint:
        parser.error("Specify --checkpoint with at least one student")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.play:
        if len(args.checkpoint) != 1 or args.baseline or args.output:
            parser.error("Use --play with one checkpoint, without --baseline or --output")
        if args.episodes is None and getattr(args, "headless", False):
            args.episodes = 1
    else:
        args.episodes = args.episodes or 32
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.output = args.output or ROOT / "logs/evaluation" / f"stage3m1_{stamp}.json"
        if args.output.exists():
            parser.error(f"Specify a new --output file, {args.output} exists")
    return args


def actor(state, device):
    """Use exactly the player Actor and frozen policy RMS. No optimizer or teacher is loaded."""
    from scripts.sim2sim.policy import height_actor

    if state.get("stage2m1_version") != 1 and state.get("stage3m1_version") != 1:
        raise ValueError("Expected a Stage 2M.1 or Stage 3M.1 995D student.")
    return height_actor(state).to(device)


def play(env, args, app, policy):
    env.seed(args.seed)
    obs, _ = env.reset()
    count = 0
    while app.is_running() and (args.episodes is None or count < args.episodes):
        start = time.monotonic()
        obs, _, done, info = env.step(policy(obs))
        if done[0].item():
            count += 1
            row = info["stage3m1"]
            fields = ("completed", "recovered", "follow_available", "follow_success", "cancel_success",
                      "aux_support", "fall", "timeout")
            print(f"{args.play} #{count}", {k: row[k][0].item() for k in fields if k in row})
        if not args.headless:
            time.sleep(max(0., env.unwrapped.step_dt - (time.monotonic() - start)))


def screen(env, seed, policy, initial):
    import torch
    from instinct_rl.composable_parkour.stage3m1_eval import FirstAttempts

    env.seed(seed)
    torch.manual_seed(seed)
    obs, _ = env.reset()
    raw = env.unwrapped
    robot = raw.scene["robot"].data
    terrain = raw.transition.buffer.terrain
    # Reset has already filled all five history frames. Recomputing observations here
    # would insert a phantom step before the first real action.
    start = torch.cat((robot.root_link_pos_w, robot.root_link_quat_w, robot.root_com_vel_w,
                       robot.joint_pos, robot.joint_vel, terrain.box_pose, terrain.slot[:, None], obs), 1)
    step = raw.step35
    if step is not None:
        reference = start.new_zeros((len(obs), 4))
        reference[-len(step.group):] = torch.stack((step.source, step.group, step.start_index, step.speed), 1)
        start = torch.cat((start, reference), 1)
    if initial is None:
        initial = start
    elif not torch.allclose(initial, start, atol=1.e-4, rtol=1.e-5):
        raise RuntimeError("Initial robot, platform, Step35 reference or policy observations differ between checkpoints.")
    slots, poses = terrain.slot.tolist(), terrain.box_pose.tolist()
    initial_commands = obs[:, 527:530].tolist()
    scores = FirstAttempts(raw.plan, raw.step_dt)
    for tick in range(1, env.max_episode_length + 2):
        obs, _, done, info = env.step(policy(obs))
        if scores.step(info["stage3m1"], done, tick):
            rows = sorted(scores.rows, key=lambda r: r["env_id"])
            for r in rows:
                i = r["env_id"]
                r.update(platform_slot=slots[i], box_pose=poses[i], initial_command=initial_commands[i])
            return initial, rows
    raise RuntimeError(f"{scores.pending.sum().item()} replicas did not terminate at the environment limit")


def evaluate(env, args, cases, first):
    from instinct_rl.composable_parkour.stage2m1_config import _read
    from instinct_rl.composable_parkour.stage3m1_eval import compare, summarize

    report = dict(task=TASK, seed=args.seed, episodes_per_case=args.episodes, cases=cases, students=[])
    inputs = [("student", path) for path in args.checkpoint]
    if args.baseline:
        inputs.insert(0, ("baseline", args.baseline))
    initial = None
    for role, path in inputs:
        print(f"[3M.1] Evaluating {role}  {path}")
        state = first if path == args.checkpoint[0] else _read(path)
        if role == "baseline" and state.get("stage2m1_version") != 1:
            raise ValueError("--baseline requires a Stage 2M.1 student.")
        initial, rows = screen(env, args.seed, actor(state, env.device), initial)
        result = dict(checkpoint=str(path.resolve()), metrics=summarize(rows), rows=rows)
        for case, stats in result["metrics"].items():
            text = f"  {case:30s}  n={stats['n']:4d}"
            if "physical_completion_rate" in stats:
                text += (f"  completed={stats['physical_completion_rate']:.1%}  recovered={stats['recovery_rate']:.1%}"
                         f"  follow={stats['follow_success_rate']:.1%}  aux={stats['aux_support_rate']:.1%}")
            else:
                text += f"  success={stats['success_rate']:.1%}"
            print(text)
        if role == "baseline":
            report[role] = result
        else:
            if args.baseline:
                result["vs_2m1"] = compare(report["baseline"], result)
                print("  Review LOCO or Climb58 drops >=5 pp", result["vs_2m1"]["review_drops"])
            report["students"].append(result)
    return report


def run(args, app):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
    from instinct_rl.composable_parkour.stage2m1_config import _read
    from instinct_rl.composable_parkour.stage3m1_config import configure_play
    from instinct_rl.composable_parkour.stage3m1_eval import select_cases

    cases = select_cases(args.play or args.group)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1 if args.play else len(cases)*args.episodes)
    first = _read(args.checkpoint[0])
    configure_play(cfg, first)
    cfg.eval_cases, cfg.seed = cases, args.seed
    env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
    try:
        with torch.no_grad():
            if args.play:
                return play(env, args, app, actor(first, env.device))
            report = evaluate(env, args, cases, first)
            report["step35_level"] = cfg.step35_level
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Report  {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
