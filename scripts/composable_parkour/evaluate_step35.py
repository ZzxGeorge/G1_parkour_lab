"""Play or score Step35 teachers from Full starts on fixed or randomized physical platforms."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.composable_parkour.evaluate_mirror import (
    GROUPS, HEIGHT_BINS, ROOT, check_scan, focus_camera, launch_app,
)


TASK = "Instinct-Composable-Step35-Mirror-G1-Play-v0"
REASONS = ("segment_end", "fall", "tracking_lost", "illegal_reset", "aux_support")


def parse_args(launcher, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", help="One or more Step35 models")
    parser.add_argument("--play", choices=GROUPS, help="Watch one group, no reset perturbation by default")
    parser.add_argument("--coordinate_frame", choices=("edge", "object", "global"),
                        help="Require a match to this frame instead of accepting the saved frame")
    parser.add_argument("--terrain", choices=("square", "short", "early", "middle", "late"), default="square",
                        help="Fixed 3x3, fixed 0.75x0.8 or a frozen curriculum level")
    height = parser.add_mutually_exclusive_group()
    height.add_argument("--height-delta", type=float, help="Fixed height change from the PHP box in metres")
    # AppLauncher validates "height" as an integer render resolution even when the flag is omitted.
    height.add_argument("--platform-height", "--height", dest="platform_height", type=float,
                        help="Fixed absolute top height above the ground in metres")
    parser.add_argument("--alpha", default="random",
                        help="Fixed speed multiplier, min, random or sweep (1.0, per-direction min, random)")
    parser.add_argument("--perturb", action=argparse.BooleanOptionalAction,
                        help="Enable bounded reset perturbation (default on for scoring, off for Play)")
    parser.add_argument("--check-scan", action="store_true", help="Verify physical platform and real ray alignment")
    parser.add_argument("--episodes", type=int, help="Attempts per group per speed, default 32 for scoring")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON file for all terminal events and group comparisons")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if not args.checkpoint:
        parser.error("Provide at least one --checkpoint")
    args.checkpoint = [p.expanduser().resolve() for p in args.checkpoint]
    for path in args.checkpoint:
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    if args.height_delta is not None and not -.04 <= args.height_delta <= .04:
        parser.error("--height-delta must be in [-0.04, 0.04] m")
    if args.alpha not in ("random", "min", "sweep"):
        try:
            args.alpha = float(args.alpha)
        except ValueError:
            parser.error("--alpha expects a number, min, random or sweep")
        if not .85 <= args.alpha <= 1.:
            parser.error("Use --alpha between 0.85 and 1.0")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.perturb is None:
        args.perturb = not args.play
    if args.play:
        if len(args.checkpoint) != 1 or args.alpha == "sweep" or args.output:
            parser.error("Use --play with one model, one speed setting and without --output")
        if args.headless and not args.episodes:
            args.episodes = 1
    else:
        args.episodes = args.episodes or 32
        args.output = args.output or ROOT / "logs/composable_parkour/step35_eval" / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f.json"
        )
        if args.output.exists():
            parser.error(f"Choose a new --output file, {args.output} exists")
    return args


def speed_cases(alpha, cfg):
    """Resolve the slow endpoints from the checkpoint, separately for UP and DOWN."""
    labels = (1., "min", "random") if alpha == "sweep" else (alpha,)
    fixed = {"min": (cfg.up_alpha[0], cfg.down_alpha[0]), "random": None}
    return [(str(label), fixed.get(label, label)) for label in labels]


def record(snapshot, index, steps, env_id=0):
    from instinct_rl.composable_parkour.step35_metrics import FAILURE_REASONS

    row = {key: value[index].tolist() for key, value in snapshot.items()}
    if not row["is_full"]:
        raise RuntimeError("Step35 evaluation received an RSI start")
    row["group"] = GROUPS[row["group"]]
    row["reason"] = REASONS[row["reason"]]
    row["outcome"] = FAILURE_REASONS[row["failure_code"]]
    row["lead"] = {-1: "unknown", 0: "left", 1: "right"}[row["lead"]]
    row.update(env_id=env_id, steps=steps, completed_correct=row["completed"] and row["correct_side"])
    return row


def evaluate(env, policy, seed, verify_scan=False):
    """Count the first ended attempt per replica, including early failures before auto-reset."""
    import torch

    env.seed(seed)
    obs, _ = env.reset()
    if verify_scan:
        check_scan(env.unwrapped)
    pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows = []
    for step in range(1, env.max_episode_length + 2):
        obs, _, done, _ = env.step(policy(obs))
        ids = (pending & done.view(-1).bool()).nonzero(as_tuple=True)[0]
        if ids.numel():
            snapshot = {k: v[ids].cpu() for k, v in env.unwrapped.step35_step.items()}
            rows.extend(record(snapshot, i, step, env_id) for i, env_id in enumerate(ids.tolist()))
            pending[ids] = False
            if len(rows) == env.num_envs:
                return sorted(rows, key=lambda row: row["env_id"])
    raise RuntimeError(f"Only {len(rows)}/{env.num_envs} Step35 replicas terminated within the episode limit")


def performance(rows):
    n = len(rows)
    completed = sum(r["completed"] for r in rows)
    correct = sum(r["completed_correct"] for r in rows)
    unknown = sum(r["lead"] == "unknown" for r in rows)
    first = sum(r["first_foot"] for r in rows)
    second = sum(r["second_foot"] for r in rows)
    return dict(episodes=n, completed=completed, completed_correct=correct,
                completion_rate=completed / n if n else None, completed_correct_rate=correct / n if n else None,
                unknown_lead=unknown, unknown_lead_rate=unknown / n if n else None,
                first_foot=first, second_foot=second, first_to_second=second / first if first else None,
                mean_pelvis_error_m=sum(r["pelvis_error"] for r in rows) / n if n else None)


def score_groups(rows, episodes):
    from instinct_rl.composable_parkour.step35_metrics import ALPHA_BINS

    groups = {}
    for name in GROUPS:
        sample = [r for r in rows if r["group"] == name]
        if len(sample) != episodes:
            raise RuntimeError(f"Expected {episodes} {name} episodes, got {len(sample)}")
        # Float32 representations of 0.90 and 0.95 fall just below their decimal thresholds.
        bins = [int(round(r["alpha"], 6) >= .9) + int(round(r["alpha"], 6) >= .95) for r in sample]
        stats = groups[name] = dict(
            **performance(sample),
            by_height_delta_m={k: performance([r for r in sample if r["height_bin"] == i])
                               for i, k in enumerate(HEIGHT_BINS)},
            by_alpha={k: performance([r for r, b in zip(sample, bins) if b == i]) for i, k in enumerate(ALPHA_BINS)},
            by_length={k: performance([r for r in sample if r["short_box"] == short])
                       for k, short in (("up_to_1m", True), ("above_1m", False))},
            leads=dict(Counter(r["lead"] for r in sample)),
            failures=dict(Counter(r["outcome"] for r in sample if not r["completed"])),
            records=sample,
        )
        print(f"{name}: completed={stats['completed']}/{episodes}, "
              f"completed+correct={stats['completed_correct']}/{episodes}, "
              f"unknown={stats['unknown_lead']}, failures={stats['failures']}", flush=True)
    return groups


def play(env, policy, args, app):
    env.seed(args.seed)
    obs, _ = env.reset()
    if args.check_scan:
        check_scan(env.unwrapped)
    if not args.headless:
        focus_camera(env.unwrapped)
    episode = steps = 0
    while app.is_running() and (args.episodes is None or episode < args.episodes):
        start = time.monotonic()
        obs, _, done, _ = env.step(policy(obs))
        steps += 1
        if done[0]:
            episode += 1
            print(f"Episode {episode}: {record(env.unwrapped.step35_step, 0, steps)}", flush=True)
            steps = 0
            if not args.headless:
                focus_camera(env.unwrapped)
        if not args.headless:
            time.sleep(max(0., env.unwrapped.step_dt - (time.monotonic() - start)))


def run_model(args, app, path):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from instinct_rl.composable_parkour.step35_motion import configure_step35
    from instinct_rl.runners import OnPolicyRunner
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1 if args.play else 4 * args.episodes)
    cfg.seed = args.seed
    configure_step35(cfg, state, requested=args.coordinate_frame, evaluation=True)
    cfg.configure(group=GROUPS.index(args.play) if args.play else -1, perturb=args.perturb,
                  terrain=args.terrain, height_delta=args.height_delta, alpha=None)
    agent = load_cfg_from_registry(TASK, "instinct_rl_cfg_entry_point")
    env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
        runner.alg.actor_critic.load_state_dict(state["model_state_dict"], strict=True)
        runner.normalizers["policy"].load_state_dict(state["policy_normalizer_state_dict"], strict=True)
        policy = runner.get_inference_policy()  # eval() freezes normalizers and act_inference uses means.
        buf = env.unwrapped.scene["motion_reference"].motion_buffers["mirror"].cfg
        buf.variable_speed = True
        result = dict(checkpoint=str(path), coordinate_frame=cfg.coordinate_frame,
                      reset_xy_limit_m=buf.xy_noise, up_alpha=buf.up_alpha, down_alpha=buf.down_alpha, cases={})
        with torch.no_grad():
            for label, fixed in speed_cases(args.alpha, buf):
                buf.fixed_alpha = fixed
                print(f"{path}  coordinate_frame={cfg.coordinate_frame}  alpha={label}", flush=True)
                if args.play:
                    return play(env, policy, args, app)
                rows = evaluate(env, policy, args.seed, args.check_scan)
                groups = score_groups(rows, args.episodes)
                result["cases"][label] = dict(groups=groups, fixed_alpha=fixed,
                                              min_completed_correct_rate=min(g["completed_correct_rate"]
                                                                             for g in groups.values()))
        result["min_completed_correct_rate"] = min(c["min_completed_correct_rate"] for c in result["cases"].values())
        return result
    finally:
        env.close()


def run(args, app):
    import numpy as np
    import omni.timeline
    from isaaclab.sim import create_new_stage
    import instinctlab.tasks  # noqa: F401
    from instinct_rl.composable_parkour.step35_ik import raw_path

    if args.platform_height is not None:
        with np.load(raw_path("up")) as source:
            h0 = float(source["obstacle_pos"][2]) + float(source["obstacle_size"][2]) * .5
        delta = args.platform_height - h0
        if not abs(delta) <= .040001:
            raise ValueError(f"--platform-height must be within 0.04 m of {h0:.6f} m")
        args.height_delta = 0. if abs(delta) < 1.e-6 else min(.04, max(-.04, delta))
    results = []
    timeline = omni.timeline.get_timeline_interface()
    for i, path in enumerate(args.checkpoint):
        # Recreate the scene to apply each checkpoint's settings before manager construction.
        if not timeline.is_stopped():
            timeline.stop()
            app.update()
        if i:
            create_new_stage()
        results.append(run_model(args, app, path))
    if args.play:
        return
    best = max(results, key=lambda model: model["min_completed_correct_rate"])
    report = dict(task=TASK, seed=args.seed, episodes_per_group_per_speed=args.episodes,
                  terrain=args.terrain, height_delta_override_m=args.height_delta, alpha=args.alpha,
                  perturbed=args.perturb, rsi=False, results=results, best_checkpoint=best["checkpoint"],
                  best_min_completed_correct_rate=best["min_completed_correct_rate"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Best worst-group completed+correct: {best['min_completed_correct_rate']:.1%}  {best['checkpoint']}")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
