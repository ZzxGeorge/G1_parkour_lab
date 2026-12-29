"""Evaluate a closed-loop Stage 4A depth student, optionally paired with its C.2 teacher."""

import argparse
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from . import eval_generalization as ev, eval_v33c as c1
from .eval_v33c2 import CANDIDATE
from .generalization_plan import H0, PAIR_HEIGHTS
from .v33c_commands import command_plan
from .v33c_plan import plan_cases, protocol
from .v33c2_sizes import full_size_plan

SUITES = ("loco", "sizes", "c1", "c2", "e7")
SCREEN_HEIGHTS = (.50, H0, .65)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Stage 4A .pt, exported .jit, or run directory.")
    p.add_argument("--teacher_checkpoint", "--teacher-checkpoint", type=Path, nargs="?", const=CANDIDATE,
                   help="Include a paired 995D teacher. With no path use C.2 model_3000.pt. Omit for student only.")
    p.add_argument("--trials", type=int, default=20, help="Starts per terrain case. Fixed flat probes run once.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--suite", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument("--full-e7", action="store_true", help="Run all 49 E7 cells instead of the nine screening cells.")
    p.add_argument("--output-dir", type=Path, default=Path("logs/generalization_eval/stage4a"))
    p.set_defaults(c1_height=H0, thresholds=c1.DEFAULT_THRESHOLDS, a1_dir=None, reuse_dir=[])
    args = p.parse_args(argv)
    if min(args.trials, args.workers) < 1 or args.seed < 0:
        p.error("Use positive trials/workers and a nonnegative seed.")
    return args


def experiment(args):
    """Keep the C.2 plan IDs and the exact spawn jitter, even in a filtered grid."""
    cfg = replace(protocol(args.trials, args.seed), up_heights=PAIR_HEIGHTS, down_heights=PAIR_HEIGHTS)
    cases = []
    if "sizes" in args.suite:
        from instinct_rl.composable_parkour.mirror_terrain import box_geometry
        original, _ = box_geometry()
        for c in full_size_plan(cfg):
            size = c["length"], c["width"]
            if (size in ((3., 3.), (1., 3.), original)
                    or size == (.85, 3.) and c["direction"] == "UP"
                    or size == (original[0], 3.) and c["direction"] == "CHAIN"):
                cases.append(c)
    for case in plan_cases(cfg, set(args.suite) & {"c1", "c2", "e7"}):
        if (case["suite"] != "e7" or args.full_e7
                or case["h_up"] in SCREEN_HEIGHTS and case["h_down"] in SCREEN_HEIGHTS):
            cases.append(case)
    return cfg, cases


def flat_plan(cfg):
    """Fixed starts have no jitter. Use the 995D straight duration and C1/C2 turn probes."""
    segments = [(f"straight_{vx:g}", [vx, 0., 0.], 8.) for vx in (.8, 1.2)]
    for suite, label in (("c1", "pivot"), ("c2", "arc")):
        for side in ("left", "right"):
            plan = command_plan(cfg, dict(suite=suite, variant=side, direction="UP"))
            segments.append((f"{label}_{side}", plan["command"], plan["post_s"]))
    return [dict(suite="loco", variant=name, condition=name, trial_id="LOCO-" + name, direction="LOCO",
                 command_plan=dict(command=cmd, post_s=seconds, warmup_s=cfg.warmup_s))
            for name, cmd, seconds in segments]


@lru_cache(maxsize=1)
def _student(path):
    import torch
    from .depth_robot import load_depth_policy
    torch.set_num_threads(1)
    return load_depth_policy(Path(path))


@lru_cache(maxsize=1)
def _scene(path, friction, flat=True, length=3., width=3., height=H0, drop=None, thickness=None):
    from .height_robot import HeightG1, build_height_model
    model = build_height_model(friction, flat=flat, length=length, width=width, height=height,
                               exit_height=drop, thickness=thickness)
    if path is None:
        return HeightG1(model, spawn="flat")
    from .depth_robot import DepthG1
    return DepthG1(model, spawn="flat" if flat else "ground", metadata=_student(path).metadata)


def _depth_trial(job, visualize=False, *, episode=None):
    """Reuse C.2 command forks, short-chain contacts and E7 scoring with the depth backend."""
    from .generalization_episode import run_trial
    path, cfg, case = job
    robot = _scene(path, cfg.friction, False, case["length"], case["width"], case["h_up"],
                   case["h_down"] if case["experiment"] == 7 else None, case.get("platform_thickness"))
    return (episode or run_trial)(robot, _student(path), cfg, case)


def run_flat(robot, policy, cfg, case):
    import numpy as np
    from .generalization_motion import Movement, heading
    from .height_eval import _Contacts
    from .robot import DT
    robot.reset()
    contacts = _Contacts(robot)
    probe = case["command_plan"]
    motion = None
    warmup = round(cfg.warmup_s / DT)
    for step in range(warmup + round(probe["post_s"] / DT)):
        if step == warmup:
            segment = (case["variant"], probe["post_s"], probe["command"])
            motion = Movement(cfg, DT, [segment], robot.position[:2], heading(robot))
        target = motion.command if motion is not None else np.zeros(3)
        robot.step(policy(robot.observe(target)))
        _, load, _, fell = contacts._forces(robot)
        if fell:
            break
        if motion is not None:
            bearing = contacts._bearing(robot, load, robot.position[2] - robot.entry_z)
            motion.record(robot.position[:2], heading(robot), robot.velocity(), bearing)
    failure = "fall" if fell else ("" if motion.segments[0]["passed"] else "tracking_or_support")
    return dict(case, success=not failure, failure=failure, fallen=fell,
                **(motion.result() if motion is not None else {}))


def run(args):
    os.environ["MUJOCO_GL"] = "disable"
    cfg, terrain = experiment(args)
    flat = flat_plan(cfg) if "loco" in args.suite else []
    models = {"student": ev.checkpoint_info(args.checkpoint)}
    if args.teacher_checkpoint is not None:
        models["teacher"] = ev.checkpoint_info(args.teacher_checkpoint)
    out = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    ev.save_json(out / "plan.json", terrain + flat)
    ev.save_json(out / "config.json", dict(models=models, seed=args.seed, full_e7=args.full_e7, suites=args.suite))
    results = {}
    for label, info in models.items():
        target = out / label
        student = label == "student"
        meta = c1._config(args, cfg, info)
        if student:
            meta.update(schema="stage4a.depth", obs_dim=6612)
        if terrain:
            results[label], _ = c1._terrain(args, cfg, meta, terrain, target, auto_arcs=False,
                                            executor=_depth_trial if student else ev.execute)
        else:
            target.mkdir()
            ev.save_json(target / "config.json", meta)
            results[label] = []
        if flat:
            robot = _scene(info["path"] if student else None, cfg.friction)
            policy = (_student if student else ev.policy_for)(info["path"])
            rows = [run_flat(robot, policy, cfg, case) for case in flat]
            c1._csv(target / "loco.csv", rows)
            results[label].extend(rows)
    from .stage4a_report import write_report
    write_report(out, terrain + flat, results, models, args.seed)
    print(f"Per policy: {len(terrain)} terrain + {len(flat)} flat trials. Report: {out / 'summary.md'}")
    return out


if __name__ == "__main__":
    run(parse_args())
