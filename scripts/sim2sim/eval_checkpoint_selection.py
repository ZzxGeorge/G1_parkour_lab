"""Paired Experiment 7 sweep for choosing a V3.3-B starting checkpoint."""

import argparse
from dataclasses import asdict
from datetime import datetime
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from . import eval_generalization as ev
from .generalization_plan import H0, Protocol, make_plan
from .selection_report import HEIGHTS, write_comparison


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True, help="V3.3-A.1 training run containing model_N.pt.")
    p.add_argument("--checkpoints", nargs="+", default=["500", "1000", "1500", "2000"],
                   help="Iteration numbers or model_N.pt names.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("logs/checkpoint_selection"),
                   help="Parent directory for a new timestamped comparison.")
    p.add_argument("--reuse-2000", type=Path, help="Original model_2000 Experiment 7 run containing config.json.")
    p.add_argument("--resume", type=Path, help="Continue a timestamped comparison directory with the same models.")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Use at least one worker.")
    steps = [x.removeprefix("model_").removesuffix(".pt") for x in args.checkpoints]
    if not all(x.isdecimal() for x in steps) or len(set(map(int, steps))) != len(steps):
        p.error("Use distinct iteration numbers or model_N.pt names.")
    args.checkpoints = [args.train_dir.expanduser().resolve() / f"model_{i}.pt" for i in sorted(map(int, steps))]
    return args


def protocol():
    return Protocol(experiments=(7,), bridge_length=6., bridge_width=3., up_heights=HEIGHTS,
                    down_heights=(H0,), speed=.8, friction=.6, trials=20, seed=42)


def read_trials(folder, plan):
    """Require complete, exactly paired cases before using a model in the ranking."""
    rows = []
    for case in plan:
        filename = case["trial_id"] + ".json"
        path = folder / "successes" / filename
        row = ev.read_json(path if path.exists() else folder / "failures" / filename)
        if any(row[k] != v for k, v in case.items()):
            raise ValueError(f"Trial differs from the saved plan: {filename}")
        rows.append(row)
    return rows


def match_previous(source, target_config, plan):
    """The full grid numbers its conditions differently. Match geometry, repetition and actual pose."""
    old = ev.read_json(source / "config.json")
    if old["checkpoint"]["sha256"] != target_config["checkpoint"]["sha256"]:
        raise ValueError("model_2000 checkpoint digest differs")
    for key in ("control_hz", "support", "contact_threshold_n", "max_flight_s", "max_exit_speed_mps",
                "walking_support_s"):
        if old[key] != target_config[key]:
            raise ValueError(f"different evaluation setting: {key}")
    for pkg in ("mujoco", "torch", "numpy"):
        if old["versions"][pkg] != target_config["versions"][pkg]:
            raise ValueError(f"different runtime: {pkg}")
    # Other sweeps in a full evaluation do not affect any Experiment 7 action.
    grids = {"experiments", "up_heights", "down_heights", "lengths", "widths", "heights", "angles",
             "sizes", "exit_edges", "trials"}
    for key, value in target_config["protocol"].items():
        if key not in grids and old["protocol"][key] != value:
            raise ValueError(f"different protocol: {key}")

    def key_of(case):
        return case["h_up"], case["h_down"], case["repetition"]

    lookup = {key_of(c): c for c in ev.read_json(source / "plan.json") if c["experiment"] == 7}
    matched = [lookup[key_of(c)] for c in plan]
    for case, previous in zip(plan, matched, strict=True):
        if any(previous[k] != v for k, v in case.items() if k != "trial_id"):
            raise ValueError(f"different initial state: {previous['trial_id']}")
    rows = read_trials(source, matched)
    return [dict(row, trial_id=c["trial_id"]) for row, c in zip(rows, plan, strict=True)]


def run(args):
    os.environ["MUJOCO_GL"] = "disable"
    missing = [str(p) for p in args.checkpoints if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
    root = (args.resume or args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).expanduser().resolve()
    cfg = protocol()
    paths = [str(p) for p in args.checkpoints]
    if args.resume:
        if ev.read_json(root / "config.json")["checkpoints"] != paths:
            raise ValueError("Resume with the original training directory and checkpoint list.")
    else:
        root.mkdir(parents=True, exist_ok=False)
        ev.save_json(root / "config.json", dict(protocol=asdict(cfg), checkpoints=paths))
        ev.save_json(root / "plan.json", make_plan(cfg))
    plan = ev.read_json(root / "plan.json")
    print(f"Batch: {root}\n{len(paths)} checkpoints x {len(plan)} paired trials", flush=True)

    runs = {}
    baseline = root / args.checkpoints[0].stem
    for path in args.checkpoints:
        target = root / path.stem
        if not target.exists():
            # Let the original evaluator write the model digest, thresholds and software versions.
            base = ev.parse_args(["--checkpoint", str(path), "--output-dir", str(root),
                                  "--workers", str(args.workers), "--cases-from", str(baseline if runs else root)])
            tmp, _, generated, _ = ev.prepare(base)
            if generated != plan:
                raise ValueError("Experiment 7 plan mismatch.")
            tmp.rename(target)
            if path.name == "model_2000.pt" and args.reuse_2000:
                source = args.reuse_2000.expanduser().resolve()
                try:
                    rows = match_previous(source, ev.read_json(target / "config.json"), plan)
                except (OSError, KeyError, ValueError) as e:
                    print(f"Cannot reuse model_2000 ({e}). Running all cases.", flush=True)
                else:
                    for row in rows:
                        ev.save_json(target / ("successes" if row["success"] else "failures")
                                     / (row["trial_id"] + ".json"), row)
                    ev.save_json(target / "reuse.json", dict(source=str(source), count=len(rows)))
                    print(f"Reused {len(rows)} matching model_2000 trials.", flush=True)
        # Reuse the original episode runner, checkpoint verification, pool, atomic
        # trial files, failure taxonomy and per-model reports, including on restart.
        code = ev.run(ev.parse_args(["--resume", str(target), "--checkpoint", str(path),
                                     "--workers", str(args.workers)]))
        if code:
            print(f'Continue the batch with --resume "{root}"', flush=True)
            return code
        runs[path] = read_trials(target, plan)

    best = write_comparison(root, runs)
    print(f"V3.3-B candidate: {best['path']}\nReport: {root / 'checkpoint_comparison.md'}", flush=True)
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"Checkpoint selection error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
