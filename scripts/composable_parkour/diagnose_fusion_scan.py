"""Compare frozen Fusion actions on physical and support-plane scans in Stage 2."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.composable_parkour import evaluate_mirror as mirror
from scripts.composable_parkour.evaluate_height_995 import TASK
from instinct_rl.composable_parkour.fusion_scan_stats import FusionScanStats
from instinct_rl.composable_parkour.stage2_velocity import DIRECTIONS, DIRECTION_COMMANDS


def parse_args(launcher, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Override the Stage 2 Fusion teacher (model_31000.pt)")
    parser.add_argument("--num_envs", type=int, default=160, help="40 per edge covers every distance and command")
    parser.add_argument("--steps", type=int, default=250, help="Control steps per environment")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, help="New JSON report path")
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if min(args.num_envs, args.steps) < 1:
        parser.error("--num_envs and --steps must be positive")
    folder = ROOT / "logs/composable_parkour/fusion_scan"
    args.output = args.output or folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f.json")
    if args.output.exists():
        parser.error(f"Choose a new --output path, {args.output} already exists")
    return args


def probe_layout(ids, half_extent):
    """Cross the eight fixed commands with flat ground and four edge distances.

    Interleave the starts so small probes still see all five surfaces/distances.
    With 160 replicas every command is tested facing towards, away from and
    parallel to the nearest edge. The collision box itself stays centered.
    """
    import torch

    # Five bins and eight commands (id % 8 in ComposableVelocity) are coprime.
    starts = torch.tensor([half_extent, 1.35, 1.05, .75, .575], device=ids.device)
    axes = torch.tensor([(1., 0.), (0., 1.), (-1., 0.), (0., -1.)], device=ids.device)
    band = ids % len(starts)
    axis = axes[(ids // (len(DIRECTIONS) * len(starts))) % len(axes)]
    return band != 0, axis * (half_extent - starts[band])[:, None]


def collect(env, teacher, stats, steps):
    """The wrapper supplies one clipped 368D observation per replica and step."""
    import torch

    raw = env.unwrapped
    buffer = raw.scene["motion_reference"].motion_buffers["mirror"]
    scan = raw.cfg.observations.teacher_loco.height_scan
    half_extent = .5 * min(buffer.terrain.cfg.sizes[0])
    directions = torch.arange(env.num_envs, device=env.device) % len(DIRECTIONS)
    _, info = env.reset()
    for _ in range(steps):
        flat = info["observations"]["teacher_loco"]
        # Re-read the same sensor cache without recomputing history or advancing physics.
        rays = scan.func(raw, **scan.params, mode="real").clamp(*scan.clip)
        real = torch.cat((rays, flat[:, rays.shape[1]:]), dim=1)
        a_real = teacher.act(real)
        a_flat = teacher.act(flat)
        xy = raw.scene["robot"].data.root_link_pos_w[:, :2] - raw.scene.env_origins[:, :2]
        distance = half_extent - xy.abs().amax(1)
        stats.add(real, flat, a_real, a_flat, buffer.platform_loco, distance, directions)
        _, _, _, info = env.step(a_flat)


def run(args, app):
    import gymnasium as gym
    import omni.timeline
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec
    from instinctlab.tasks.shadowing.perceptive.config.g1 import composable_height_cfg as height
    from instinctlab.tasks.shadowing.perceptive.config.g1.agents.instinct_rl_composable_height_cfg import (
        ComposableHeightRunnerCfg,
    )
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    # Use the training spec, including the checkpoint override and normalizer requirement.
    specs = ComposableHeightRunnerCfg().algorithm.teachers
    spec = next(s.copy() for s in specs if s["name"] == "loco")
    checkpoint = (args.checkpoint or ROOT / spec["checkpoint"]).expanduser().resolve()
    spec["checkpoint"] = str(checkpoint)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.configure(group="loco", direction="all")
    cfg.fusion_height_scan_mode = "support_plane"
    cfg.observations.teacher_loco = height.teacher_policy(height.AmpPolicyCfg(), "loco")
    teacher = TeacherAdapter(TeacherSpec.from_config(spec), cfg.sim.device)

    # Stratification is local to this diagnostic. Use the regular reset to place
    # the same physical box and robot together, including on partial auto-resets.
    settings = cfg.scene.motion_reference.motion_buffers["mirror"].settings
    ids = torch.arange(args.num_envs, device=cfg.sim.device)
    platform, xy = probe_layout(ids, .5 * min(settings.sizes[0]))

    def reset_probe(env, env_ids, xy_noise, joint_noise):
        height._buffer(env).platform_loco[env_ids] = platform[env_ids]
        height.reset_height(env, env_ids, xy_noise, joint_noise, loco_xy=xy[env_ids])

    cfg.events.reset_robot.func = reset_probe
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_stopped():
        timeline.stop()
        app.update()
    env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
    try:
        names = list(env.unwrapped.action_manager.get_term("joint_pos")._joint_names)
        teacher.configure_action_order(names)
        stats = FusionScanStats(names)
        with torch.no_grad():
            collect(env, teacher, stats, args.steps)
    finally:
        env.close()

    bins = stats.summary()
    report = dict(checkpoint=str(checkpoint), seed=args.seed, num_envs=args.num_envs, steps=args.steps,
                  executed_mode="support_plane", ray_tolerance_m=stats.ray_tolerance,
                  commands=DIRECTION_COMMANDS, bins=bins)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print("Distance (m) and sample count | mean / p95 / max")
    for name, row in bins.items():
        print(f"{name}  n={row['count']}")
        if row["count"]:
            for key in ("action_rms", "action_mae", "max_joint_abs", "changed_ray_fraction"):
                m = row[key]
                print(f"  {key:22s} {m['mean']:.6g} / {m['p95']:.6g} / {m['max']:.6g}")
    print(f"Report including per-joint differences: {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = mirror.launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
