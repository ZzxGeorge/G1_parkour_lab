"""Headless open-loop heading stability comparison on one obstacle-free MuJoCo plane."""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .heading_report import CASES, HORIZONS, write_report
from .play_mujoco import select_checkpoint
from .policy import load_height_policy, load_policy


def lateral_at(forward, lateral, distance):
    """First crossing of a start-frame X station. A curved path need not ever reach it."""
    indices = np.flatnonzero(forward >= distance)
    if not len(indices):
        return None
    i = indices[0]
    f = (distance - forward[i-1]) / (forward[i] - forward[i-1])
    return float(lateral[i-1] + f * (lateral[i] - lateral[i-1]))


def analyze(trace, start, dt, fell):
    """Use the pose just BEFORE the first straight action as the zero of time and position."""
    yaw = np.unwrap(trace.pop("yaw_rad"))
    trace["heading_deg"] = np.rad2deg(yaw)
    trace["straight_drift_deg"] = np.full(len(yaw), np.nan)
    trace["forward_m"] = np.full(len(yaw), np.nan)
    trace["lateral_m"] = np.full(len(yaw), np.nan)
    if start < len(yaw):
        c, s = math.cos(yaw[start]), math.sin(yaw[start])
        dx = trace["world_x_m"][start:] - trace["world_x_m"][start]
        dy = trace["world_y_m"][start:] - trace["world_y_m"][start]
        trace["forward_m"][start:] = c*dx + s*dy
        trace["lateral_m"][start:] = c*dy - s*dx
        trace["straight_drift_deg"][start:] = np.rad2deg(yaw[start:] - yaw[start])

    # Keep the fall in the raw trace, but never score the fall itself as a valid endpoint.
    end = len(yaw) - int(fell)
    n = max(0, end - start - 1)
    valid = slice(start + 1, end)
    wz = trace["actual_wz_radps"][valid]
    vx = trace["actual_vx_mps"][valid]
    metrics = dict(fallen=bool(fell), fall_time_s=float(trace["time_s"][-1]) if fell else None,
                   straight_duration_s=n * dt, straight_samples=n,
                   mean_signed_yaw_rate=float(wz.mean()) if n else None,
                   mean_abs_yaw_rate=float(np.abs(wz).mean()) if n else None,
                   mean_vx_mps=float(vx.mean()) if n else None,
                   vx_mae_mps=float(np.abs(vx - trace["command_vx_mps"][valid]).mean()) if n else None)
    for seconds in HORIZONS:
        k = round(seconds / dt)
        value = float(trace["straight_drift_deg"][start+k]) if k <= n else None
        metrics[f"heading_drift_{seconds}s_deg"] = value
        metrics[f"abs_heading_drift_{seconds}s_deg"] = abs(value) if value is not None else None
    for distance in (5, 10):
        value = lateral_at(trace["forward_m"][start:end], trace["lateral_m"][start:end], distance)
        metrics[f"lateral_deviation_{distance}m"] = value
        metrics[f"abs_lateral_deviation_{distance}m"] = abs(value) if value is not None else None
    return metrics


def run_case(robot, policy, speed, sign, args, dt):
    """Reset once per case. The command schedule never reads the pose or policy output."""
    robot.reset()
    warmup = round(args.warmup / dt)
    turn = round(args.turn_seconds / dt) if sign else 0
    start = warmup + turn
    schedule = (("warmup", warmup, (0., 0., 0.)),
                ("turn", turn, (args.turn_speed, 0., sign * args.turn_rate)),
                ("straight", round(args.seconds / dt), (speed, 0., 0.)))
    phases = ["reset"]
    samples = []

    def record(cmd):
        yaw = math.atan2(robot.rotation[1, 0], robot.rotation[0, 0])
        samples.append((*robot.position, yaw, cmd[0], cmd[2], *robot.velocity()))

    record((0., 0., 0.))
    for phase, steps, command in schedule:
        target = np.asarray(command, dtype=np.float32)
        for _ in range(steps):
            robot.step(policy(robot.observe(target)))
            record(command)
            phases.append(phase)
            if robot.fallen:
                break
        if robot.fallen:
            break

    ticks = np.arange(len(samples))
    trace = dict(time_s=ticks * dt, straight_time_s=(ticks - start) * dt, phase=phases)
    keys = ("world_x_m", "world_y_m", "world_z_m", "yaw_rad", "command_vx_mps", "command_wz_radps",
            "actual_vx_mps", "actual_vy_mps", "actual_wz_radps")
    trace.update(zip(keys, np.asarray(samples).T, strict=True))
    metrics = analyze(trace, start, dt, robot.fallen)
    return metrics, trace


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, action="extend", nargs="+", default=[],
                   help="One or more 995D checkpoint paths or run directories.")
    p.add_argument("--fusion-checkpoint", type=Path, action="extend", nargs="+", default=[],
                   help="Native 368D Stage 1A checkpoint(s), listed after the 995D policies.")
    p.add_argument("--labels", nargs="+", help="Unique display names, 995D first and Fusion last.")
    p.add_argument("--speeds", type=float, nargs="+", default=[.5, .8, 1., 1.2])
    p.add_argument("--seconds", type=float, default=25., help="Straight portion in seconds (minimum 25).")
    p.add_argument("--warmup", type=float, default=.4, help="Initial zero command in seconds.")
    p.add_argument("--turn-seconds", type=float, default=1.5)
    p.add_argument("--turn-rate", type=float, default=1., help="Turn magnitude in rad/s.")
    p.add_argument("--turn-speed", type=float, default=0., help="Turning vx in m/s. Zero for in-place turns.")
    p.add_argument("--friction", type=float, default=.6)
    p.add_argument("--output-dir", type=Path, default=Path("logs/heading_eval"), help="Parent for a new run.")
    args = p.parse_args(argv)
    count = len(args.checkpoint) + len(args.fusion_checkpoint)
    if not count:
        p.error("Supply --checkpoint or --fusion-checkpoint.")
    if args.labels and (len(args.labels) != count or len(set(args.labels)) != count):
        p.error("Supply one unique --labels name per checkpoint.")
    if len(set(args.speeds)) != len(args.speeds) or any(not 0 < s <= 1.2 for s in args.speeds):
        p.error("Select distinct forward speeds in (0, 1.2].")
    if not (0. < args.turn_rate <= 1.57 and 0. <= args.turn_speed <= 1.2):
        p.error("Use turn-rate in (0, 1.57] and turn-speed in [0, 1.2].")
    if not (np.isfinite([args.seconds, args.warmup, args.turn_seconds]).all()
            and args.seconds >= 25. and args.warmup >= 0. and args.turn_seconds >= .02):
        p.error("Use >=25 s straight, >=0 s warmup and >=0.02 s turning.")
    return args


def run(args, *, run_dir=None):
    os.environ["MUJOCO_GL"] = "disable"
    import torch
    from .height_robot import HeightG1
    from .robot import DT, G1, build_model

    torch.set_num_threads(1)
    paths = [select_checkpoint(path) for path in args.checkpoint + args.fusion_checkpoint]
    labels = args.labels or [f"P{i+1} {path.stem}" for i, path in enumerate(paths)]
    model = build_model(friction=args.friction)
    out = run_dir or args.output_dir.expanduser() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {out.resolve()}", flush=True)
    rows, traces = [], {}
    with (out / "trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for i, (label, path) in enumerate(zip(labels, paths, strict=True)):
            native = i >= len(args.checkpoint)
            robot = G1(model) if native else HeightG1(model, spawn="flat")
            policy = (load_policy if native else load_height_policy)(path)
            for case, sign in CASES.items():
                for speed in args.speeds:
                    metrics, trace = run_case(robot, policy, speed, sign, args, DT)
                    key = (label, case, speed)
                    if not rows:
                        writer.writerow(("policy", "case", "speed_mps", *trace.keys()))
                    writer.writerows((*key, *sample) for sample in zip(*trace.values(), strict=True))
                    rows.append(dict(policy=label, case=case, speed_mps=speed, **metrics))
                    traces[key] = trace
                    print(f"[{len(rows)}/{len(labels)*len(args.speeds)*len(CASES)}] {label} {case} "
                          f"{speed:g} m/s: {metrics['straight_duration_s']:.2f} s straight, "
                          f"fallen={metrics['fallen']}", flush=True)

    config = dict(control_dt=DT, speeds=args.speeds, straight_seconds=args.seconds, warmup_s=args.warmup,
                  turn_seconds=args.turn_seconds, turn_speed=args.turn_speed, turn_rate=args.turn_rate,
                  friction=args.friction, checkpoints=[dict(label=name, path=str(path),
                      obs_dim=995 if i < len(args.checkpoint) else 368) for i, (name, path) in enumerate(zip(labels, paths))])
    (out / "summary.json").write_text(json.dumps(dict(config=config, results=rows), ensure_ascii=False,
                                                  indent=2, allow_nan=False), encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(out, rows, traces, config)
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Heading evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
