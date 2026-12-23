"""Replay the original Climb58 teacher three times or re-label its saved physics trace."""

import argparse
import csv
from dataclasses import fields
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl.composable_parkour.contacts import ContactLimits, analyze


EXPERIMENT = ROOT / "logs/instinct_rl/g1_parkour_climb58_clip02_shadowing"
HISTORICAL = "20261020_185603_g1ParkourClimb58Teacher/model_20000.pt"


def find_teacher(checkpoint=None, experiment=EXPERIMENT):
    """Prefer the requested model; identify alternate runs by their recorded clip."""
    if checkpoint:
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    preferred = Path(os.environ.get("STAGE2_CLIMB58_CHECKPOINT") or experiment / HISTORICAL).expanduser()
    for path in (preferred, experiment / HISTORICAL):
        if path.is_file():
            return path.resolve()
    candidates = []
    for run in experiment.glob("*/"):
        cfg = run / "params/env.yaml"
        if cfg.is_file() and "climb_58_clip_02" not in cfg.read_text(encoding="utf-8").lower():
            continue
        for path in run.glob("model_*.pt"):
            match = re.fullmatch(r"model_(\d+)\.pt", path.name)
            if match:
                iteration = int(match[1])
                candidates.append((cfg.is_file(), iteration == 20000, iteration, run.name, path))
    if not candidates:
        raise FileNotFoundError(f"No clip_02 teacher in {experiment}. Pass --checkpoint or STAGE2_CLIMB58_CHECKPOINT.")
    return max(candidates)[-1].resolve()


def replay(teacher, trace, gui):
    env = os.environ.copy()
    paths = [str(ROOT / f"source/{p}") for p in ("instinctlab", "instinct_rl")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    # Isaac Lab resolves both components as regular expressions.
    run = teacher.parent.with_name(re.escape(teacher.parent.name) + "$")
    command = [
        sys.executable, "scripts/instinct_rl/play.py", "--task", "Instinct-Perceptive-Parkour-Climb58-G1-Play-v0",
        "--load_run", str(run), "--checkpoint", re.escape(teacher.name) + "$", "--num_envs", "1", "--seed", "42",
        "--trace_episodes", "--max_episodes", "3", "--climb58-trace", str(trace),
    ]
    if not gui:
        command.append("--headless")
    print(f"Climb58 teacher: {teacher}\nPhysics output: {trace}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Exact original 448D clip_02 teacher.")
    source.add_argument("--trace", type=Path, help="Re-analyze physics.npz without Isaac Lab.")
    parser.add_argument("--gui", action="store_true", help="Show the original play window.")
    parser.add_argument("--output", type=Path, help="New output directory, defaults to a fresh log directory.")
    for f in fields(ContactLimits):
        parser.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default,
                            help=f"Default {f.default}")
    args = parser.parse_args()
    limits = ContactLimits(**{f.name: getattr(args, f.name) for f in fields(ContactLimits)})
    if limits.steps < 1:
        parser.error("--steps must be positive")
    out = (args.output or ROOT / "logs/composable_parkour/climb58" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    trace = args.trace
    if trace is None:
        teacher = find_teacher(args.checkpoint)
        out.mkdir(parents=True)
        trace = out / "physics.npz"
        replay(teacher, trace, args.gui)
    else:
        out.mkdir(parents=True)
    # Read arrays once: NPZ decompresses an array on every access.
    with np.load(trace, allow_pickle=False) as data:
        rows, report = analyze(dict(data), limits)
    with (out / "contacts.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report["trace"] = str(trace.resolve())
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    for run in report["episodes"]:
        print(f"Episode {run['episode']}: release={run['release']}, preparation={run['preparation']}, "
              f"first landing load={run['first_ground_load']}, recovered at tail={run['recovered_at_tail']}")
    print(f"Common release={report['common_release']}, preparation={report['common_preparation']}")
    for gap in report["ppo_gaps"]:
        print(gap)
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
