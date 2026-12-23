"""Play a single Climb58 skill or compare mirror teachers on perturbed, full-start episodes."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "source/instinctlab"), str(ROOT / "source/instinct_rl")]
TASK = "Instinct-Composable-Climb58-Mirror-G1-Play-v0"
GROUPS = ("up_original", "up_mirror", "down_original", "down_mirror")
REASONS = ("segment_end", "fall", "tracking_lost", "other")
# Indices are assigned by the sampler so the boundaries agree with training.
HEIGHT_BINS = ("<-0.02", "[-0.02,0)", "0", "(0,0.02]", ">0.02")


def parse_args(launcher, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", help="One or more model_*.pt paths")
    parser.add_argument("--coordinate_frame", choices=("global", "object", "edge"),
                        help="Require a specific pelvis frame. By default each checkpoint selects its own frame.")
    parser.add_argument("--play", choices=GROUPS, help="Watch one skill at 50 Hz without reset perturbations")
    parser.add_argument("--exit", choices=("straight", "left", "right"), default="straight",
                        help="Select the edge for --play down_* independently of the lead foot")
    parser.add_argument("--side-exits", action="store_true", help="Also score left and right descents separately")
    parser.add_argument("--terrain", choices=("square", "short", "early", "middle", "late"), default="square",
                        help="Fixed 3 m square, original short box, or a frozen curriculum stage")
    parser.add_argument("--height-delta", type=float, metavar="METRES",
                        help="Override the sampled height difference from the original platform, e.g. -0.05")
    parser.add_argument("--check-scan", action="store_true", help="Compare the initial real scan with platform poses")
    parser.add_argument("--episodes", type=int, help="Per case (32 for scoring, continuous for GUI playback)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON file for scores and all episode records")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if not args.checkpoint:  # AppLauncher does a preliminary parse before enabling --help.
        parser.error("Specify --checkpoint with at least one model path")
    if args.height_delta is not None and not -.05 <= args.height_delta <= .05:
        parser.error("--height-delta is in metres and must be within [-0.05, 0.05]")
    if args.exit != "straight" and args.play not in GROUPS[2:]:
        parser.error("--exit left/right requires --play down_original or down_mirror")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.play:
        if len(args.checkpoint) != 1 or args.side_exits or args.output:
            parser.error("Use --play with one checkpoint, without --side-exits or --output")
        if args.episodes is None and args.headless:
            args.episodes = 1
    else:
        args.episodes = args.episodes or 32
        output = ROOT / "logs/composable_parkour/mirror_eval" / datetime.now().strftime("%Y%m%d_%H%M%S_%f.json")
        args.output = args.output or output
        if args.output.exists():
            parser.error(f"Specify a new --output file, {args.output} exists")
    args.checkpoint = [p.expanduser().resolve() for p in args.checkpoint]
    for path in args.checkpoint:
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    return args


def launch_app(launcher, args):
    # SimulationApp also parses sys.argv and forwards unknown flags to Kit.
    # Keep --play, --exit and checkpoint paths local to this script. AppLauncher
    # receives its parsed options and forwards explicit --kit_args itself.
    sys.argv = [sys.argv[0], *(arg for arg in sys.argv[1:] if arg in ("--info", "--verbose"))]
    return launcher(args)


def load_policy(runner, path, *, cfg=None, coordinate_frame=None):
    """The original global-frame Climb58 teacher also has 448 inputs. Check semantics explicitly."""
    import torch
    from instinct_rl.composable_parkour.mirror_frames import configure_frame

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("mirror_teacher_version") != 2:
        raise ValueError(f"Expected a Stage 1B.2 terrain mirror teacher (version 2): {path}")
    # The same environment can evaluate ablations in sequence. Switch before reset.
    configure_frame(runner.alg.env_cfg if cfg is None else cfg, coordinate_frame, state)
    runner.alg.actor_critic.load_state_dict(state["model_state_dict"], strict=True)
    runner.normalizers["policy"].load_state_dict(state["policy_normalizer_state_dict"], strict=True)
    return runner.get_inference_policy()


def record(snapshot, index, steps, env_id=0):
    row = {key: value[index].item() for key, value in snapshot.items()}
    if row["start_index"] != 0:
        raise RuntimeError("Evaluation requires full-start episodes, received RSI")
    row["group"] = GROUPS[row["group"]]
    row["reason"] = REASONS[row["reason"]]
    row["lead"] = {-1: "unclear", 0: "left", 1: "right"}[row["lead"]]
    row["steps"] = steps
    row["env_id"] = env_id
    return row


def check_scan(raw):
    """Smoke diagnostic only. The policy always consumes the real ray caster."""
    import torch

    scene = raw.scene
    terrain = scene["motion_reference"].motion_buffers["mirror"].terrain
    ids = torch.arange(raw.num_envs, device=raw.device)
    pose = scene["platforms"].data.object_link_pose_w[ids, terrain.slot]
    torch.testing.assert_close(pose[:, :3] - scene.env_origins, terrain.box_pose[:, :3], atol=.001, rtol=0.)
    alignment = (pose[:, 3:] * terrain.box_pose[:, 3:]).sum(-1).abs()
    torch.testing.assert_close(alignment, torch.ones_like(alignment), atol=1.e-5, rtol=0.)
    hits = scene["height_scanner"].data.ray_hits_w
    delta = hits - pose[:, None, :3]
    edge_xy = torch.bmm(delta, terrain.edge_basis)[..., :2]
    half_size = torch.stack((terrain.depth, terrain.span), dim=1) / 2
    margin = (half_size[:, None] - edge_xy.abs()).amin(-1)
    valid = margin.abs() > .003  # disregard hits exactly on a rim
    top = margin > 0.
    z = hits[..., 2] - scene.env_origins[:, None, 2]
    expected = torch.where(top, terrain.top[:, None], 0.)
    if not torch.isfinite(hits).all() or not (top & valid).any():
        raise RuntimeError("Expected finite ray hits including the platform top in the smoke scene.")
    torch.testing.assert_close(z[valid], expected[valid], atol=.003, rtol=0.)
    print(f"Real scan matches physical platforms ({int(valid.sum())} rays away from the rims).", flush=True)


def evaluate(env, policy, seed, verify_scan=False):
    """Score the first episode of every replica, including early failures.

    A short descent can end and auto-reset several times while ascents continue.
    Read only the first pre-reset terminal snapshot, never a later attempt.
    """
    import torch

    env.seed(seed)
    obs, _ = env.reset()
    if verify_scan:
        check_scan(env.unwrapped)
    pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows = []
    for step in range(1, env.max_episode_length + 2):
        obs, _, done, _ = env.step(policy(obs))
        finished = (done.bool() & pending).nonzero(as_tuple=True)[0]
        if finished.numel():
            snapshot = {k: v[finished].cpu() for k, v in env.unwrapped.mirror_step.items()}
            rows.extend(record(snapshot, i, step, env_id) for i, env_id in enumerate(finished.tolist()))
            pending[finished] = False
            if len(rows) == env.num_envs:
                return sorted(rows, key=lambda row: row["env_id"])
    raise RuntimeError(f"Only {len(rows)}/{env.num_envs} replicas terminated within the episode limit")


def performance(rows):
    """Each episode counts once, even after a fall. Empty bins have no measured rate."""
    n = len(rows)
    completed = sum(r["completed"] for r in rows)
    # Older evaluation records only contain the strict completion flag.
    strict = sum(r.get("strict_completed", r["completed"]) for r in rows)
    controlled = sum(r["completed"] and r["correct_side"] for r in rows)
    return dict(
        episodes=n, completed=completed, completion_rate=completed / n if n else None,
        strict_completed=strict, strict_completion_rate=strict / n if n else None,
        completed_correct=controlled, completed_correct_rate=controlled / n if n else None,
        unclear_lead=sum(r["lead"] == "unclear" for r in rows),
        short_box_episodes=sum(r["short_box"] for r in rows),
        mean_pelvis_error_m=sum(r["pelvis_error"] for r in rows) / n if n else None,
    )


def summarize(rows):
    """Bin failed completion locations in 0.25 s source intervals. Preserve all raw terminal frames."""
    failures = Counter()
    bins = Counter()
    for row in rows:
        if row["completed"]:
            continue
        reason = row["reason"]
        if reason == "segment_end":
            reason = "tail_unrecovered"
            if not row["top_supported"]:
                reason = "no_top_support"
            elif row["group"].startswith("down"):
                if not row["crossed"]:
                    reason = "exit_not_crossed"
                elif not row["landed"]:
                    reason = "no_ground_support"
        failures[reason] += 1
        lo = int(row["source_frame"] // 15) * 15
        bins[f"{lo}-{lo+14}"] += 1
    return dict(
        **performance(rows),
        by_height_delta_m={name: performance([r for r in rows if r["height_bin"] == i])
                           for i, name in enumerate(HEIGHT_BINS)},
        recovered_at_tail=sum(r["recovered"] and r["reason"] == "segment_end" for r in rows),
        leads=dict(Counter(r["lead"] for r in rows)),
        failures=dict(failures.most_common()), failure_source_frames=dict(bins.most_common()),
        records=rows,
    )


def score_groups(rows, side, episodes):
    names = GROUPS if side == "straight" else GROUPS[2:]
    groups = {}
    for name in names:
        sample = [row for row in rows if row["group"] == name]
        if len(sample) != episodes:
            raise RuntimeError(f"Expected {episodes} {side}/{name} episodes, got {len(sample)}")
        stats = groups[name] = summarize(sample)
        comparison = f"strict={stats['strict_completed']}/{episodes}, " if name.startswith("down") else ""
        print(f"{side}/{name}: complete={stats['completed']}/{episodes}, {comparison}"
              f"complete+lead={stats['completed_correct']}/{episodes}, unclear={stats['unclear_lead']}, "
              f"recovered={stats['recovered_at_tail']}, pelvis={stats['mean_pelvis_error_m']:.3f} m, "
              f"failures={stats['failures']}, frames={stats['failure_source_frames']}", flush=True)
        for band, sample_stats in stats["by_height_delta_m"].items():
            if sample_stats["episodes"]:
                print(f"  dh={band} m  n={sample_stats['episodes']}  "
                      f"complete={sample_stats['completion_rate']:.1%}  "
                      f"complete+lead={sample_stats['completed_correct_rate']:.1%}  "
                      f"pelvis={sample_stats['mean_pelvis_error_m']:.3f} m")
    return groups


def rank(results):
    """Side exits are transfer diagnostics. Tied checkpoints retain CLI order."""
    for model in results:
        model["min_completed_correct_rate"] = min(
            model["straight"][name]["completed_correct_rate"] for name in GROUPS
        )
    return max(results, key=lambda item: item["min_completed_correct_rate"])


def focus_camera(raw):
    """Follow the new edge on reset, leaving the viewer free during the episode."""
    ref = raw.scene["motion_reference"].motion_buffers["mirror"]
    origin = (raw.scene.env_origins[0] + ref.edge_origin[0]).cpu().numpy()
    forward, left, up = ref.edge_basis[0].cpu().numpy().T
    target = origin + .3 * up
    eye = target + 3.8 * left + 1.2 * forward + 1.2 * up
    raw.sim.set_camera_view(tuple(eye), tuple(target))


def play(env, policy, args, app):
    obs, _ = env.reset()
    if args.check_scan:
        check_scan(env.unwrapped)
    if not args.headless:
        focus_camera(env.unwrapped)
    episode = steps = 0
    while app.is_running() and (args.episodes is None or episode < args.episodes):
        t = time.monotonic()
        obs, _, done, _ = env.step(policy(obs))
        steps += 1
        if done[0]:
            episode += 1
            print(f"Episode {episode}: {record(env.unwrapped.mirror_step, 0, steps)}", flush=True)
            steps = 0
            if not args.headless and args.terrain in ("early", "middle", "late"):
                focus_camera(env.unwrapped)
        if not args.headless:
            time.sleep(max(0., env.unwrapped.step_dt - (time.monotonic() - t)))


def run(args, app):
    import gymnasium as gym
    import omni.timeline
    import torch
    from isaaclab.sim import create_new_stage
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from instinct_rl.runners import OnPolicyRunner
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    results = [{"checkpoint": str(path)} for path in args.checkpoint]
    sides = ("straight", "left", "right") if args.side_exits else (args.exit,)
    timeline = omni.timeline.get_timeline_interface()
    for i, side in enumerate(sides):
        # Issuing PLAY on an already running timeline can skip initialization
        # of the new scene. Let gym.make own the first physics reset.
        if not timeline.is_stopped():
            timeline.stop()
            app.update()
        if i:
            create_new_stage()
        n = 1 if args.play else args.episodes * (4 if side == "straight" else 2)
        cfg = parse_env_cfg(TASK, device=args.device, num_envs=n)
        cfg.seed = args.seed
        group = GROUPS.index(args.play) if args.play else (-1 if side == "straight" else -2)
        cfg.configure(group=group, exit_side=side, perturb=not args.play,
                      terrain=args.terrain, height_delta=args.height_delta)
        agent = load_cfg_from_registry(TASK, "instinct_rl_cfg_entry_point")
        env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
        try:
            runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
            with torch.no_grad():
                for path, result in zip(args.checkpoint, results, strict=True):
                    policy = load_policy(runner, path, cfg=env.unwrapped.cfg, coordinate_frame=args.coordinate_frame)
                    result["coordinate_frame"] = env.unwrapped.cfg.coordinate_frame
                    print(f"[{side}] {path}  coordinate_frame={result['coordinate_frame']}", flush=True)
                    if args.play:
                        return play(env, policy, args, app)
                    rows = evaluate(env, policy, args.seed, args.check_scan)
                    result[side] = score_groups(rows, side, args.episodes)
        finally:
            env.close()

    best = rank(results)
    report = dict(task=TASK, seed=args.seed, episodes_per_group=args.episodes, perturbed=True,
                  descent_criterion="recent_and_live",
                  terrain=args.terrain, height_delta_override_m=args.height_delta,
                  height_bins_m=HEIGHT_BINS,
                  reset_noise=cfg.events.reset_robot.params,
                  rsi=False, results=results, best_checkpoint=best["checkpoint"],
                  best_min_completed_correct_rate=best["min_completed_correct_rate"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Best minimum completed+correct rate {best['min_completed_correct_rate']:.1%}: {best['checkpoint']}")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
