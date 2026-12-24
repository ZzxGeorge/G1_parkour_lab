"""Play or evaluate a 995D Stage 2 student without loading either teacher."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.composable_parkour import evaluate_mirror as mirror
from instinct_rl.composable_parkour.adaptive_rsi import FULL
from instinct_rl.composable_parkour.height_stage2 import GROUPS, STUDENT_DIM
from instinct_rl.composable_parkour.stage2_velocity import DIRECTIONS, DIRECTION_COMMANDS

TASK = "Instinct-Composable-Height-DAgger-995D-G1-Play-v0"
ERRORS = ("error_vx", "error_vy", "error_wz")


def parse_args(launcher, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Student model_*.pt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", choices=GROUPS, help="Watch one group in real time")
    mode.add_argument("--group", choices=("all", "skills", *GROUPS), default="all", help="Evaluation subset")
    parser.add_argument("--up_start_frame", type=int, choices=(0, 44), default=44,
                        help="Ascent NPZ start frame for evaluation or Play (44 matches training, 0 includes the wait)")
    parser.add_argument("--direction", choices=(*DIRECTIONS, "random"), help="For --play loco (default forward)")
    parser.add_argument("--loco-surface", choices=("mixed", "flat", "platform"), default="mixed")
    parser.add_argument("--episodes", type=int, help="Per skill and direction (128 for evaluation, continuous for GUI)")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--check-scan", action="store_true", help="Check skill rays against physical platform poses")
    parser.add_argument("--output", type=Path, help="New evaluation report (.json)")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.checkpoint is None or not args.checkpoint.expanduser().is_file():
        parser.error("Supply an existing student --checkpoint")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.direction and args.play != "loco":
        parser.error("--direction requires --play loco. Evaluation covers every fixed direction.")
    if args.play:
        if args.output:
            parser.error("--output is for evaluation only")
        if args.headless and args.episodes is None:
            args.episodes = 1
    else:
        args.episodes = args.episodes or 128
        folder = ROOT / "logs/composable_parkour/height_995_eval"
        args.output = args.output or folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f.json")
        if args.output.exists():
            parser.error(f"Specify a new --output file, {args.output} exists")
    return args


def load_policy(runner, path):
    import torch
    from instinct_rl.algorithms.composable_dagger import validate_student_checkpoint

    state = torch.load(path, map_location="cpu", weights_only=True)
    validate_student_checkpoint(state)
    runner.alg.actor_critic.load_state_dict(state["model_state_dict"], strict=True)
    runner.normalizers["policy"].load_state_dict(state["policy_normalizer_state_dict"], strict=True)
    # Sets both modules to eval() and uses act_inference (the action mean).
    return runner.get_inference_policy()


def record(snapshot, index, env_id, steps, direction):
    row = {key: value[index].item() for key, value in snapshot.items()}
    if row["start_source"] != FULL:
        raise RuntimeError("Expected a full-start evaluation episode, received RSI")
    row.update(group=GROUPS[row["group"]], env_id=env_id, steps=steps)
    if row["group"] == "loco":
        # Fixed direction is assigned by environment index at command reset.
        row["direction"] = DIRECTIONS[env_id % len(DIRECTIONS)] if direction == "all" else direction
        row["reason"] = ("timeout", "fall", "tracking_lost", "other", "boundary")[row["reason"]]
        keys = ("env_id", "group", "direction", "platform_loco", "steps", "fall", "boundary", "reason", *ERRORS)
        return {k: row[k] for k in keys}
    row["reason"] = mirror.REASONS[row["reason"]]
    row["lead"] = {-1: "unclear", 0: "left", 1: "right"}[row["lead"]]
    return row


def evaluate(env, policy, seed, direction="all", check_scan=False):
    """Include early failures. A replica's subsequent auto-resets never enter the scores."""
    import torch

    env.seed(seed)
    obs, _ = env.reset()
    if check_scan:
        mirror.check_scan(env.unwrapped)
    pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    totals = torch.zeros((env.num_envs, len(ERRORS)), device=env.device)
    rows = []
    for step in range(1, env.max_episode_length + 2):
        obs, _, done, _ = env.step(policy(obs))
        frame = env.unwrapped.stage2_step
        totals += torch.stack([frame[k] for k in ERRORS], dim=-1)
        ids = (done.bool() & pending).nonzero(as_tuple=True)[0]
        if ids.numel():
            snapshot = {k: v[ids].cpu() for k, v in frame.items() if k not in ERRORS}
            snapshot.update(zip(ERRORS, (totals[ids].cpu() / step).unbind(1)))
            rows.extend(record(snapshot, i, idx, step, direction) for i, idx in enumerate(ids.tolist()))
            pending[ids] = False
            if len(rows) == env.num_envs:
                return sorted(rows, key=lambda row: row["env_id"])
    raise RuntimeError(f"Only {len(rows)}/{env.num_envs} replicas terminated within the episode limit")


def summarize(rows):
    """Physical completion and matching the teacher lead are independent metrics."""
    n = len(rows)
    falls = sum(r["fall"] for r in rows)
    result = dict(episodes=n, falls=falls, fall_rate=falls / n, reasons=dict(Counter(r["reason"] for r in rows)))
    if rows[0]["group"] == "loco":
        steps = sum(r["steps"] for r in rows)
        result.update(
            steps=steps,
            platform_episodes=sum(r["platform_loco"] for r in rows),
            # Step-weighted MAE in m/s, m/s and rad/s, including the final step.
            **{key: sum(r[key] * r["steps"] for r in rows) / steps for key in ERRORS},
        )
    else:
        correct = sum(r["correct_side"] for r in rows)
        result.update(
            completed=sum(r["completed"] for r in rows),
            correct_lead=correct, correct_lead_rate=correct / n,
            leads=dict(Counter(r["lead"] for r in rows)),
        )
        result["completion_rate"] = result["completed"] / n
    return result


def score(rows, group, episodes):
    loco = group == "loco"
    key = "direction" if loco else "group"
    scores = {}
    skills = GROUPS[1:] if group == "skills" else (group,)
    for name in DIRECTIONS if loco else skills:
        sample = [r for r in rows if r[key] == name]
        if len(sample) != episodes:
            raise RuntimeError(f"Expected {episodes} {name} episodes, got {len(sample)}")
        s = scores[name] = summarize(sample)
        if loco:
            s["command"] = DIRECTION_COMMANDS[name]
            message = f"MAE vx={s['error_vx']:.3f} vy={s['error_vy']:.3f} m/s wz={s['error_wz']:.3f} rad/s"
        else:
            s.update(start_index=sample[0]["start_index"], start_source_frame=sample[0]["start_source_frame"])
            message = (f"complete={s['completed']}/{episodes} ({s['completion_rate']:.1%}) "
                       f"lead match={s['correct_lead_rate']:.1%} leads={s['leads']} "
                       f"start={s['start_source_frame']:.1f} (tick {s['start_index']})")
        print(f"{name}: {message}, falls={s['falls']}/{episodes}", flush=True)
    if loco:
        return {"overall": summarize(rows), "directions": scores, "records": rows}
    aggregate = {side: summarize([r for r in rows if r["group"].startswith(side)])
                 for side in ("up", "down") if any(name.startswith(side) for name in skills)}
    return {"overall": aggregate, "groups": scores, "records": rows}


def play(env, policy, direction, args, app):
    import torch

    env.seed(args.seed)
    obs, _ = env.reset()
    episode = steps = 0
    totals = torch.zeros(len(ERRORS), device=env.device)
    while app.is_running() and (args.episodes is None or episode < args.episodes):
        if not steps and not args.headless and args.play != "loco":
            mirror.focus_camera(env.unwrapped)
        start = time.monotonic()
        obs, _, done, _ = env.step(policy(obs))
        frame = env.unwrapped.stage2_step
        totals += torch.stack([frame[k][0] for k in ERRORS])
        steps += 1
        if done[0]:
            episode += 1
            snapshot = dict(frame, **dict(zip(ERRORS, (totals / steps).split(1))))
            print(f"Episode {episode}: {record(snapshot, 0, 0, steps, direction)}", flush=True)
            steps = 0
            totals.zero_()
        if not args.headless:
            time.sleep(max(0., env.unwrapped.step_dt - (time.monotonic() - start)))


def run_group(args, app, group):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from instinct_rl.runners import OnPolicyRunner
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    size = {"loco": len(DIRECTIONS), "skills": len(GROUPS) - 1}.get(group, 1)
    direction = "random"
    if group == "loco":
        direction = (args.direction or "forward") if args.play else "all"
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1 if args.play else size * args.episodes)
    cfg.seed = args.seed
    cfg.configure(group=group, direction=direction, loco_surface=args.loco_surface, up_start_frame=args.up_start_frame)
    if args.play == "loco":
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"
        cfg.viewer.eye, cfg.viewer.lookat = (2.5, 2.5, 1.7), (0., 0., 0.)
    agent = load_cfg_from_registry(TASK, "instinct_rl_cfg_entry_point")
    env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
        with torch.no_grad():
            policy = load_policy(runner, args.checkpoint)
            if args.play:
                return play(env, policy, direction, args, app)
            rows = evaluate(env, policy, args.seed, direction, check_scan=args.check_scan and group != "loco")
            return score(rows, group, args.episodes)
    finally:
        env.close()


def run(args, app):
    import omni.timeline
    from isaaclab.sim import create_new_stage

    groups = ("skills", "loco") if args.group == "all" else (args.group,)
    report = dict(
        task=TASK, checkpoint=str(args.checkpoint), student_obs_dim=STUDENT_DIM,
        seed=args.seed, terrain="late", rsi=False, loco_surface=args.loco_surface,
        episodes_per_case=args.episodes, up_start_frame=args.up_start_frame,
    )
    timeline = omni.timeline.get_timeline_interface()
    for i, group in enumerate((args.play,) if args.play else groups):
        # As in Mirror evaluation, let the new scene own the first PLAY event.
        if not timeline.is_stopped():
            timeline.stop()
            app.update()
        if i:
            create_new_stage()
        report[group] = run_group(args, app, group)
    if not args.play:
        report["total_episodes"] = sum(len(report[group]["records"]) for group in groups)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        print(f"Report ({report['total_episodes']} episodes): {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = mirror.launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
