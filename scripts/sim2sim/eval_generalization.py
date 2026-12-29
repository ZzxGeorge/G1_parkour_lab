"""Evaluate compatible 995D Actors on paired, reproducible MuJoCo generalization trials."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .generalization_plan import Protocol, make_plan
from .generalization_results import paired_comparison, write_results


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help="995D checkpoint or run directory.")
    p.add_argument("--output-dir", type=Path, default=Path("logs/generalization_eval"),
                   help="Parent directory. Each new run gets its own timestamped directory.")
    p.add_argument("--workers", type=int, default=1, help="Independent CPU processes, one Actor per process.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Complete an interrupted run in the same directory.")
    mode.add_argument("--cases-from", type=Path, help="Reuse another run's exact settings and initial poses.")
    mode.add_argument("--replay", type=Path, help="Run directory, config.json or failures/TRIAL_ID.json.")
    p.add_argument("--trial-id", help="Trial to reproduce in --replay mode.")
    p.add_argument("--visualize", action="store_true", help="Show a replay in a MuJoCo window.")
    p.add_argument("--scale", "--preset", choices=("quick", "full"), help="Default full, 20 trials per condition.")
    p.add_argument("--config", type=Path, help="JSON Protocol overrides. CLI parameters take precedence.")
    p.add_argument("--experiments", nargs="+", help="all or IDs separated by spaces or commas, e.g. 3,7.")
    for name in ("trials", "seed"):
        p.add_argument("--" + name, type=int)
    for name in ("friction", "speed", "bridge-length", "bridge-width"):
        p.add_argument("--" + name, type=float)
    for name in ("lengths", "widths", "heights", "angles", "sizes", "up-heights", "down-heights"):
        p.add_argument("--" + name, type=float, nargs="+")
    p.add_argument("--exit-edges", help="Comma-separated target edges, e.g. --exit-edges=+X,+Y,-Y,-X.")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Use at least one worker.")
    if not (args.checkpoint or args.resume or args.replay):
        p.error("--checkpoint is required for new runs.")
    if (args.trial_id or args.visualize) and not args.replay:
        p.error("--trial-id and --visualize require --replay.")
    if args.resume or args.cases_from or args.replay:
        if args.config or args.scale or any(getattr(args, k, None) is not None for k in asdict(Protocol())):
            p.error("A saved plan already defines its conditions. Omit scale and protocol overrides.")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    # Each record is the restart unit. Never count an incomplete write as a trial.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()),
                    encoding="utf-8")
    temp.replace(path)


def protocol(args):
    fields = asdict(Protocol.preset(args.scale or "full"))
    if args.config:
        overrides = read_json(args.config)
        fields.update(overrides.get("protocol", overrides))
    if args.experiments:
        names = ",".join(args.experiments)
        args.experiments = list(range(1, 8)) if names == "all" else list(dict.fromkeys(map(int, names.split(","))))
    if args.exit_edges:
        args.exit_edges = args.exit_edges.split(",")
    for key in fields:
        value = getattr(args, key, None)
        if value is not None:
            fields[key] = value
    return Protocol(**fields)


def checkpoint_info(path):
    from .play_mujoco import select_checkpoint

    path = select_checkpoint(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=path.stat().st_size)


def prepare(args):
    source = args.resume or args.replay or args.cases_from
    if source:
        source = source.expanduser().resolve()
        if args.replay and source.is_file() and source.name != "config.json":
            args.trial_id = args.trial_id or read_json(source)["trial_id"]
            source = source.parent.parent
        if source.name == "config.json":
            source = source.parent
        meta = read_json(source / "config.json")
        cfg = Protocol(**meta["protocol"])
        plan = read_json(source / "plan.json")
        info = checkpoint_info(args.checkpoint or Path(meta["checkpoint"]["path"]))
        if not args.cases_from:
            if info["sha256"] != meta["checkpoint"]["sha256"]:
                raise ValueError("Different checkpoint. Use --cases-from RUN to start a paired comparison.")
            return source, cfg, plan, info["path"]
    else:
        cfg = protocol(args)
        plan = make_plan(cfg)
        info = checkpoint_info(args.checkpoint)

    out = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("failures", "successes", "figures"):
        (out / folder).mkdir()
    from .height_eval import _LIMITS, _TASK
    from .robot import DT

    save_json(out / "config.json", dict(protocol=asdict(cfg), checkpoint=info, count=len(plan),
              workers=args.workers, cases_from=str(source) if source else None, control_hz=1/DT,
              support=asdict(_LIMITS), contact_threshold_n=_TASK.body_contact_n,
              max_flight_s=_TASK.max_flight_s, max_exit_speed_mps=_TASK.max_exit_speed,
              walking_support_s=_TASK.walking_support_s,
              versions={pkg: version(pkg) for pkg in ("mujoco", "torch", "numpy", "matplotlib")}))
    save_json(out / "plan.json", plan)
    return out, cfg, plan, info["path"]


@lru_cache(maxsize=1)
def policy_for(path):
    import torch
    from .policy import load_height_policy

    torch.set_num_threads(1)
    return load_height_policy(Path(path))


@lru_cache(maxsize=1)
def scene_for(friction, length, width, height, drop, thickness=None):
    from .height_robot import HeightG1, build_height_model

    return HeightG1(build_height_model(friction, length=length, width=width, height=height, exit_height=drop,
                                       thickness=thickness))


def execute(job, visualize=False, *, episode=None):
    """Share scene, policy and read-only viewer with specialized test schedules."""
    path, cfg, case = job
    if episode is None:
        from .generalization_episode import run_trial as episode

    policy = policy_for(path)
    robot = scene_for(cfg.friction, case["length"], case["width"], case["h_up"],
                      case["h_down"] if case["experiment"] == 7 else None, case.get("platform_thickness"))
    if not visualize:
        return episode(robot, policy, cfg, case)

    # Render a separate MjData so viewer perturbations cannot influence the rollout.
    import mujoco as mj
    import mujoco.viewer as viewer
    display = mj.MjData(robot.model)
    with viewer.launch_passive(robot.model, display, show_left_ui=False, show_right_ui=False) as window:
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 4.3, 55., -18.
        start = time.monotonic()

        def render(robot, command):
            if not window.is_running():
                raise KeyboardInterrupt
            with window.lock():
                display.qpos[:] = robot.data.qpos
                display.time = robot.data.time
                mj.mj_forward(robot.model, display)
                window.cam.lookat[:] = robot.position
            window.sync()
            time.sleep(max(0., start + robot.data.time - time.monotonic()))

        row = episode(robot, policy, cfg, case, render)
        if window.is_running():
            time.sleep(1.)
        return row


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl+C and writes the partial summary


def batches(jobs, workers):
    if workers == 1:
        yield from map(execute, jobs)
    else:
        # Avoid forking an initialized PyTorch/OpenGL runtime on Linux.
        with mp.get_context("spawn").Pool(workers, initializer=init_worker) as pool:
            yield from pool.imap_unordered(execute, jobs, chunksize=1)


def export(out, rows, plan, *, plots):
    ordered = [rows[c["trial_id"]] for c in plan if c["trial_id"] in rows]
    if not ordered:
        return
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered[0]))
        writer.writeheader()
        for row in ordered:
            writer.writerow(dict(row, segment_results=json.dumps(row["segment_results"], allow_nan=False)))
    write_results(out, ordered, plots=plots, planned=plan)
    if plots:
        source = read_json(out / "config.json")["cases_from"]
        if source and (Path(source) / "trials.csv").is_file():
            paired_comparison(out, ordered, Path(source) / "trials.csv")


def run(args):
    if not args.visualize:
        os.environ["MUJOCO_GL"] = "disable"
    out, cfg, plan, checkpoint = prepare(args)
    if args.replay:
        case = next((c for c in plan if c["trial_id"] == args.trial_id), None)
        if case is None:
            raise ValueError("Supply a valid --trial-id from trials.csv or pass a failures/*.json file.")
        row = execute((checkpoint, cfg, case), visualize=args.visualize)
        print(json.dumps(row, indent=2, allow_nan=False, default=lambda x: x.item()))
        return 0

    print(f"Run directory: {out}", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    rows = {}
    if args.resume:
        for folder in ("failures", "successes"):
            for record in (out / folder).glob("*.json"):
                rows[record.stem] = read_json(record)
    jobs = [(checkpoint, cfg, c) for c in plan if c["trial_id"] not in rows]
    print(f"{len(rows)}/{len(plan)} complete, {len(jobs)} pending, {args.workers} worker(s)", flush=True)
    remaining = Counter((c["experiment"], c["condition"]) for _, _, c in jobs)
    counts = Counter((r["experiment"], r["condition"]) for r in rows.values() if r["success"])
    result = 0
    try:
        if jobs:
            for row in batches(jobs, min(args.workers, len(jobs))):
                key = row["experiment"], row["condition"]
                trial_id = row["trial_id"]
                folder = "successes" if row["success"] else "failures"
                save_json(out / folder / (trial_id + ".json"), row)
                rows[trial_id] = row
                remaining[key] -= 1
                counts[key] += int(row["success"])
                if not remaining[key]:
                    print(f"[{len(rows)}/{len(plan)}] E{key[0]} {key[1]}: {counts[key]}/{cfg.trials} passed",
                          flush=True)
                elif len(rows) % 10 == 0:
                    print(f"[{len(rows)}/{len(plan)}] {trial_id} {row['failure'] or 'passed'}", flush=True)
                if len(rows) % 50 == 0 and len(rows) < len(plan):
                    export(out, rows, plan, plots=False)
    except KeyboardInterrupt:
        print(f'Interrupted. Resume with --resume "{out}"', flush=True)
        result = 130
    finally:
        export(out, rows, plan, plots=True)
    print(f"Saved {len(rows)}/{len(plan)} trials in {out}")
    return result


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
