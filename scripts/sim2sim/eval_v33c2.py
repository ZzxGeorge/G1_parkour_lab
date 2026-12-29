"""Run the complete paired V3.3-B / C.2 MuJoCo evaluation without starting Isaac or training."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from . import ROOT, eval_generalization as ev, eval_v33c as c1
from .generalization_plan import H0, PAIR_HEIGHTS
from .v33c_plan import SUITES, arc_followups, plan_cases, protocol
from .v33c2_sizes import full_size_plan

CANDIDATE = (ROOT / "logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d"
             / "20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-checkpoint", type=Path, default=c1.DEFAULT_CHECKPOINT)
    p.add_argument("--checkpoint", type=Path, default=CANDIDATE)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("logs/generalization_eval/v33c2_full"))
    p.add_argument("--reuse-dir", type=Path, nargs="*", default=None,
                   help="Prior runs or parents. Defaults to logs/generalization_eval and the output root. "
                        "Pass this flag without paths to run every trial anew.")
    p.set_defaults(suite=[*SUITES, "sizes"], c1_height=H0, thresholds=c1.DEFAULT_THRESHOLDS, a1_dir=None)
    args = p.parse_args(argv)
    if min(args.trials, args.workers) < 1 or args.seed < 0:
        p.error("Expected positive trials/workers and a nonnegative seed.")
    if args.reuse_dir is None:
        root = (ROOT / "logs/generalization_eval").resolve()
        args.reuse_dir = [root]
        if not args.output_dir.resolve().is_relative_to(root):
            args.reuse_dir.append(args.output_dir)
    return args


def experiment(trials, seed):
    # E7's full Cartesian sweep contains every original C.1 fixed-drop control.
    cfg = replace(protocol(trials, seed), up_heights=PAIR_HEIGHTS, down_heights=PAIR_HEIGHTS)
    return cfg, plan_cases(cfg, SUITES) + full_size_plan(cfg)


def paired_followups(cfg, rows):
    # If either policy loses recovery under a turn, give BOTH the same arc starts.
    probes = {}
    for batch in rows.values():
        for case in arc_followups(cfg, batch):
            probes[case["trial_id"]] = case
    return list(probes.values())


@lru_cache(maxsize=1)
def _flat_robot(friction):
    from .height_robot import HeightG1
    from .robot import build_model
    return HeightG1(build_model(friction=friction), spawn="flat")


def _repeat_heading(job):
    from .eval_heading import run_case
    from .robot import DT
    path, label, case, speed, sign, repetition, options = job
    metrics, _ = run_case(_flat_robot(options.friction), ev.policy_for(path), speed, sign, options, DT)
    return dict(policy=label, case=case, speed_mps=speed, repetition=repetition, **metrics)


def _headings(out, configs, trials, workers):
    """Keep the native traces/plots for repeat one. Physically run the remaining fixed resets."""
    from . import eval_heading
    from .heading_report import CASES

    target = out / "heading"
    opts = eval_heading.parse_args(["--checkpoint", *(m["checkpoint"] for m in configs.values()),
                                    "--labels", *configs])
    eval_heading.run(opts, run_dir=target)
    first = ev.read_json(target / "summary.json")
    rows = [dict(row, repetition=1) for row in first["results"]]
    jobs = [(meta["checkpoint"], label, case, speed, sign, rep, opts)
            for label, meta in configs.items() for case, sign in CASES.items()
            for speed in opts.speeds for rep in range(2, trials+1)]
    if jobs:
        pool = (mp.get_context("spawn").Pool(min(workers, len(jobs)), initializer=ev.init_worker)
                if workers > 1 else nullcontext())
        with pool as executor:
            for i, row in enumerate(executor.imap(_repeat_heading, jobs) if executor
                                    else map(_repeat_heading, jobs), 1):
                rows.append(row)
                if i % 20 == 0 or i == len(jobs):
                    print(f"Heading repeats [{i}/{len(jobs)}]", flush=True)
    c1._csv(target / "repetitions.csv", rows)
    return {label: [r for r in rows if r["policy"] == label] for label in configs}


def run(args):
    os.environ["MUJOCO_GL"] = "disable"
    cfg, plan = experiment(args.trials, args.seed)
    paths = {"B": args.baseline_checkpoint, "C2": args.checkpoint}
    configs = {label: c1._config(args, cfg, c1._info(path)) for label, path in paths.items()}
    out = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"Paired evaluation: {out}\nPer policy: {dict(Counter(c['suite'] for c in plan))}", flush=True)
    ev.save_json(out / "plan.json", plan)
    rows = {}
    for label, meta in configs.items():
        rows[label], _ = c1._terrain(args, cfg, meta, plan, out / label, auto_arcs=False)
    extra = paired_followups(cfg, rows)
    if extra:
        print(f"Adding the same {len(extra)} arc trials to each model.", flush=True)
        plan.extend(extra)
        ev.save_json(out / "plan.json", plan)
        for label, meta in configs.items():
            rows[label], _ = c1._terrain(args, cfg, meta, plan, out / label, auto_arcs=False, prior=rows[label])

    headings = _headings(out, configs, args.trials, args.workers)
    ev.save_json(out / "config.json", dict(models=configs, terrain_per_model=len(plan),
                                           arc_per_model=len(extra), heading_per_model=len(headings["B"]),
                                           heading_protocol=ev.read_json(out / "heading/summary.json")["config"]))
    from .v33c2_report import write_report
    write_report(out, plan, rows, headings, configs)
    print(f"Per model: {len(plan)} terrain + {len(headings['B'])} flat runs. Report: {out / 'summary.md'}")
    return out


def main(argv=None):
    try:
        run(parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"Paired C.2 evaluation error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
