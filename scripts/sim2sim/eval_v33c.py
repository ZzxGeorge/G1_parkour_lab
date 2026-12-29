"""V3.3-C.1 command and geometry evaluation, with optional C.2 paired platform sizes."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from dataclasses import asdict
from datetime import datetime
from functools import partial
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from . import ROOT, eval_generalization as ev
from .generalization_plan import H0, Protocol
from .v33c_plan import SUITES, arc_followups, plan_cases, protocol
from .v33c_report import DEFAULT_THRESHOLDS, write_report
from .v33c_reuse import SCHEMA, matched_rows, sources

DEFAULT_CHECKPOINT = (ROOT / "logs/instinct_rl/g1_composable_stage3_v33b_ppo_995d"
                      / "20261229_155623_Stage3V33B_995D_finetune/model_2500.pt")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help=f"Exact .pt file. Default {DEFAULT_CHECKPOINT}")
    p.add_argument("--suite", nargs="+", type=str.lower, choices=("all", "regression", "sizes", *SUITES),
                   default=["all"], help="Use 'sizes e7 heading' for V3.3-C.2. 'all' keeps the C.1 protocol.")
    p.add_argument("--baseline-checkpoint", type=Path, help="Run B on the same --suite sizes plan for comparison.")
    p.add_argument("--trials", type=int, default=20, help="Paired starts per condition (heading has fixed cases).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("logs/generalization_eval/v33c"))
    p.add_argument("--reuse-dir", nargs="+", type=Path, default=[], help="Earlier E6/E7 or V33C runs or parents.")
    p.add_argument("--a1-dir", type=Path, help="Single A.1 E7 run for paired comparison only.")
    p.add_argument("--c1-height", type=float, choices=(H0, .5, .65), default=H0)
    p.add_argument("--replay", type=Path, help="Run folder with --trial-id, or one failures/TRIAL_ID.json.")
    p.add_argument("--trial-id")
    p.add_argument("--visualize", action="store_true", help="Show a single replay in the passive viewer.")
    for key, value in DEFAULT_THRESHOLDS.items():
        p.add_argument("--" + key.replace("_", "-") + "-threshold", type=type(value), default=value)
    args = p.parse_args(argv)
    if args.workers < 1 or args.trials < 1 or args.seed < 0:
        p.error("Use positive trials/workers and a nonnegative seed.")
    if (args.trial_id or args.visualize) and not args.replay:
        p.error("--trial-id and --visualize require --replay.")
    if "sizes" in args.suite and (set(args.suite) - {"sizes", "e7", "heading"} or args.a1_dir):
        p.error("Use --suite sizes [e7] [heading] and optionally --baseline-checkpoint B.pt.")
    if args.baseline_checkpoint and ("sizes" not in args.suite or not args.checkpoint):
        p.error("--baseline-checkpoint requires --suite sizes and --checkpoint C2.pt.")
    args.thresholds = {k: getattr(args, k + "_threshold") for k in DEFAULT_THRESHOLDS}
    if any(v < 1 if k == "min_pairs" else not 0 <= v <= 1 for k, v in args.thresholds.items()):
        p.error("Use thresholds in [0, 1] and a positive minimum pair count.")
    if "all" in args.suite:
        args.suite = list(SUITES)
    elif "regression" in args.suite:
        args.suite = list(dict.fromkeys([s for s in args.suite if s != "regression"] + ["e6", "e7", "heading"]))
    return args


def _info(path):
    # The study names one exact B checkpoint. Never scan for a newer file.
    if not path.expanduser().is_file():
        raise FileNotFoundError(f"Expected the selected checkpoint file: {path}")
    return ev.checkpoint_info(path)


def _config(args, cfg, info):
    from .height_eval import _LIMITS, _TASK
    from .robot import DT
    return dict(schema=SCHEMA, checkpoint=info["path"], sha256=info["sha256"], bytes=info["bytes"],
                suites=args.suite, c1_height=args.c1_height, protocol=asdict(cfg), thresholds=args.thresholds,
                workers=args.workers, control_hz=1 / DT, support=asdict(_LIMITS),
                contact_threshold_n=_TASK.body_contact_n, max_flight_s=_TASK.max_flight_s,
                max_exit_speed_mps=_TASK.max_exit_speed, walking_support_s=_TASK.walking_support_s,
                versions={pkg: version(pkg) for pkg in ("mujoco", "torch", "numpy", "matplotlib")})


def _execute(job, visualize=False, *, executor=ev.execute):
    path, cfg, case = job
    if case["suite"] in ("c1", "c2"):
        from .v33c_commands import run_command_trial as episode
    elif case["suite"] in ("c3", "sizes"):
        from .v33c_geometry import run_geometry_trial as episode
    else:
        episode = None
    row = executor(job, visualize=visualize, episode=episode)
    if case["suite"] == "c1" and case["variant"] == "forward":
        # Uninterrupted forward is a reproducibility check, never a fifth response.
        control = dict(case, variant="baseline")
        ref = executor((path, cfg, control), episode=episode)
        row["baseline_end_hash"] = ref["end_hash"]
    return row


def check_prefixes(rows):
    """One event timestamp is the last step with the old command, indexed from 1."""
    groups = defaultdict(dict)
    for row in rows:
        if row["suite"] in ("c1", "c2") and not row["variant"].startswith("arc_"):
            groups[row["prefix_id"]][row["variant"]] = row
    checks = []
    for prefix, group in groups.items():
        c1 = "forward" in group
        base = group["forward" if c1 else "baseline"]
        for name, row in group.items():
            early = name == "early_stop"
            step = base["early_step" if early else "trigger_step"]
            digest = base["early_hash" if early else "prefix_hash"]
            same = (row["trigger_step"], row["prefix_hash"]) == (step, digest)
            if step is not None:
                same &= bool(digest)
            if c1 and step is None:
                same &= row["end_hash"] == base["end_hash"]
            if name == "forward":
                same &= row["end_hash"] == base["baseline_end_hash"]
            expected = None
            if name != "baseline" and step is not None and not (row["too_late"] or row["pre_failure"]):
                expected = step + 1
            same &= row["command_step"] == expected and row["intervened"] == (expected is not None)
            checks.append(dict(trial_id=row["trial_id"], prefix_id=prefix, event_step=step,
                               command_step=row["command_step"], prefix_hash=digest, matched=bool(same)))
    return checks


def _replay(args):
    folder = args.replay.expanduser().resolve()
    trial = args.trial_id
    if folder.is_file():
        trial = trial or ev.read_json(folder)["trial_id"]
        folder = folder.parent.parent
    meta = ev.read_json(folder / "config.json")
    info = _info(args.checkpoint or Path(meta["checkpoint"]))
    if info["sha256"] != meta["sha256"]:
        raise ValueError("Replay requires the original checkpoint digest.")
    case = next((c for c in ev.read_json(folder / "plan.json") if c["trial_id"] == trial), None)
    if not case:
        raise ValueError("Supply a saved trial ID or one failures/*.json file.")
    row = _execute((info["path"], Protocol(**meta["protocol"]), case), args.visualize)
    print(json.dumps(row, indent=2, allow_nan=False, default=lambda x: x.item()))
    return 0


def _heading(out, config, runs):
    from . import eval_heading
    target = out / "heading"
    for directory, old in runs:
        # Original stand-alone heading JSON lacks a checkpoint hash. Only
        # verified V33C wrappers attest to this exact checkpoint and schedule.
        previous = directory / "heading"
        if (old.get("schema") == SCHEMA and (previous / "summary.md").exists()
                and (previous / "figures/drift_by_speed.pdf").exists()):
            shutil.copytree(previous, target)
            config["heading_reused_from"] = str(previous)
            break
    else:
        args = eval_heading.parse_args(["--checkpoint", config["checkpoint"], "--labels", "995D",
                                        "--output-dir", str(target)])
        eval_heading.run(args, run_dir=target)
    return ev.read_json(target / "summary.json")["results"]


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, default=lambda x: x.item()) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def run(args):
    if not args.visualize:
        os.environ["MUJOCO_GL"] = "disable"
    if args.replay:
        return _replay(args)
    cfg = protocol(args.trials, args.seed)
    config = _config(args, cfg, _info(args.checkpoint or DEFAULT_CHECKPOINT))
    out = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if "sizes" in args.suite:
        return _sizes(args, cfg, config, out)
    plan = plan_cases(cfg, args.suite, args.c1_height)
    rows, previous = _terrain(args, cfg, config, plan, out)
    headings = _heading(out, config, previous) if "heading" in args.suite else []
    config["heading_trials"] = len(headings)
    ev.save_json(out / "config.json", config)
    from .v33c_figures import plot
    plot(out / "figures", rows)
    write_report(out, rows, headings, config)
    print(f"Saved {len(rows)} terrain trials ({config['reused_trials']} reused) and {len(headings)} heading cases.")
    print(f"Report: {out / 'summary.md'}")
    return 0


def _sizes(args, cfg, config, out):
    from .v33c2_sizes import size_plan, write_comparison

    plan = size_plan(cfg, include_e7="e7" in args.suite)
    configs = {}
    if args.baseline_checkpoint:
        configs["B"] = _config(args, cfg, _info(args.baseline_checkpoint))
    configs["C2" if configs else "policy"] = config
    print(f"Size evaluation: {out}", flush=True)
    out.mkdir(parents=True)
    ev.save_json(out / "plan.json", plan)
    results = {}
    for label, meta in configs.items():
        results[label], _ = _terrain(args, cfg, meta, plan, out / label)
    if "heading" in args.suite:
        from . import eval_heading
        opts = eval_heading.parse_args(["--checkpoint", *(m["checkpoint"] for m in configs.values()),
                                        "--labels", *configs])
        eval_heading.run(opts, run_dir=out / "heading")
    ev.save_json(out / "config.json", dict(models=configs, trials_per_policy=len(plan)))
    write_comparison(out, configs, plan, results)
    print(f"Size report: {out / 'summary.md'}")
    return 0


def _terrain(args, cfg, config, plan, out, *, auto_arcs=True, prior=(), executor=ev.execute):
    """The paired sweep appends the union of both models' arc probes to each run."""
    previous = list(sources(args.reuse_dir, config))
    paired = {}
    if args.a1_dir:
        candidates = list(sources([args.a1_dir], config, comparison=True))
        if len(candidates) != 1:
            raise ValueError("--a1-dir must identify one other checkpoint run with matching simulation settings.")
        a1, old = candidates[0]
        paired = matched_rows(candidates, plan, comparison=True)
        config["a1"] = dict(directory=str(a1), checkpoint=old["checkpoint"], paired=len(paired))
        print(f"Paired {len(paired)} E7 starts with {a1}")
    out.mkdir(parents=True, exist_ok=bool(prior))
    for sub in ("failures", "successes", "figures"):
        (out / sub).mkdir(exist_ok=bool(prior))
    print(f"Run directory: {out}\nCheckpoint: {config['checkpoint']}\nSHA-256: {config['sha256']}", flush=True)
    print(f"{len(plan)} scheduled terrain trials before optional arc probes.", flush=True)
    ev.save_json(out / "config.json", config)
    ev.save_json(out / "plan.json", plan)
    completed = {r["trial_id"]: r for r in prior}

    def record(row):
        key = row["trial_id"]
        if key in paired:
            for field in ("success", "up_recovered", "reached_exit"):
                row["a1_" + field] = paired[key][field]
        ev.save_json(out / ("successes" if row["success"] else "failures") / f"{key}.json", row)
        completed[key] = row
        if len(completed) % 20 == 0 or len(completed) == len(plan):
            print(f"[{len(completed)}/{len(plan)}] {key} {row['failure'] or 'pass'}", flush=True)

    def batch(part, pool):
        for row in matched_rows(previous, part).values():
            record(row)
        jobs = [(config["checkpoint"], cfg, c) for c in part if c["trial_id"] not in completed]
        # Each worker caches a single compiled MJCF scene.
        jobs.sort(key=lambda j: (j[2]["length"], j[2]["width"], j[2]["h_up"], j[2]["h_down"],
                                 j[2]["experiment"] == 7))
        execute = partial(_execute, executor=executor)
        for row in (pool.imap_unordered(execute, jobs) if pool else map(execute, jobs)):
            record(row)
        checks = check_prefixes(completed.values())
        ev.save_json(out / "prefix_checks.json", checks)
        failed = [r["trial_id"] for r in checks if not r["matched"]]
        if failed:
            raise RuntimeError(f"Pairing or event timing mismatch, no paired statistics: {failed[:5]}")

    pending = [c for c in plan if c["trial_id"] not in completed]
    if pending:
        workers = min(args.workers, len(pending))
        with (mp.get_context("spawn").Pool(workers, initializer=ev.init_worker) if workers > 1 else nullcontext()) as pool:
            # Smoke cases remain in the final sample. Do not run them twice.
            batch([c for c in pending if c["repetition"] <= 2], pool)
            print("Initial prefix and command checks passed.", flush=True)
            if args.trials > 2:
                batch([c for c in pending if c["repetition"] > 2], pool)
            extra = arc_followups(cfg, list(completed.values())) if auto_arcs else []
            if extra:
                print(f"Paired turn recovery dropped. Adding {len(extra)} arc trials.", flush=True)
                plan.extend(extra)
                ev.save_json(out / "plan.json", plan)
                batch(extra, pool)
    rows = [completed[c["trial_id"]] for c in plan]
    _csv(out / "trials.csv", rows)
    _csv(out / "failures.csv", [r for r in rows if not r["success"]])
    config.update(terrain_trials=len(rows), reused_trials=sum("reused_from" in r for r in rows))
    ev.save_json(out / "config.json", config)
    return rows, previous


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"V33C evaluation error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
