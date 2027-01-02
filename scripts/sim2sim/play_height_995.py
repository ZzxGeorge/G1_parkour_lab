"""Drive and compare Composable 995D policies on flat ground and rectangular platforms."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .generalization_plan import H0
from .play_mujoco import run_headless, run_player
from .policy import load_height_policy


EXPERIMENTS = ("g1_composable_height_dagger_995d", "g1_composable_transition_ppo_995d",
               "g1_composable_transition_joint_ppo_995d", "g1_composable_stage3_v3_ppo_995d",
               "g1_composable_stage3_v31_ppo_995d", "g1_composable_stage3_v32_ppo_995d",
               "g1_composable_stage3_v321_ppo_995d", "g1_composable_stage3_v33a1_ppo_995d",
               "g1_composable_stage3_v33b_ppo_995d", "g1_composable_stage3_v33c2_ppo_995d",
               "g1_composable_stage2m1_dagger_995d", "g1_composable_stage3m1_ppo_995d")


def make_robot(args, *, size=None):
    # Defer MuJoCo until the shared launcher has selected the headless GL backend.
    from .height_robot import HeightG1, build_height_model

    if not args.headless and (args.suite or args.output):
        raise ValueError("--suite and --output require --headless.")
    length, width = size or (args.platform_length, args.platform_width)
    model = build_height_model(friction=args.friction, flat=args.spawn == "flat",
                               length=length, width=width, height=args.platform_height, center=args.platform_center)
    robot = HeightG1(model, spawn=args.spawn, spawn_yaw_deg=args.spawn_yaw_deg)
    print(f"{robot.scene_label}    spawn={robot.spawn}    yaw={args.spawn_yaw_deg:g} deg")
    return robot


def play_headless(args, path, policy, command, seconds, warmup):
    if not args.suite and not args.output:
        return run_headless(make_robot(args), policy, command, seconds, warmup)
    from .height_eval import evaluate
    return evaluate(args, path, policy, make_robot, command, seconds, warmup)


def add_scene_arguments(parser):
    parser.add_argument("--spawn", choices=("flat", "ground", "platform"), default="ground",
                        help="No box, 2.5 m before its -X edge, or on top at the center.")
    parser.add_argument("--platform-length", type=float, default=3., help="Box extent along world X (m).")
    parser.add_argument("--platform-width", type=float, default=3., help="Box extent along world Y (m).")
    parser.add_argument("--platform-height", type=float, default=H0, help=f"Box height in m (default {H0}).")
    parser.add_argument("--platform-center", type=float, nargs=2, default=(0., 0.), metavar=("X", "Y"))
    parser.add_argument("--spawn-yaw-deg", type=float, default=0., help="Initial yaw, +90 faces world +Y.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--suite", choices=("flat", "platforms", "skills"),
                        help="Headless comparison of flat commands, platform sizes or paired skill transitions.")
    parser.add_argument("--output", type=Path, help="Save headless trial metrics and command schedules as JSON.")
    title = "Stage 2 / 2M.1 / 3M.1 / 3A / Joint / V3 / V3.1 / V3.2 / V3.2.1 / V3.3-A.1 / V3.3-B / V3.3-C.2 | Height 995D"
    return run_player(parser, title=title, experiments=EXPERIMENTS,
                      policy_loader=load_height_policy, robot_factory=make_robot, headless_runner=play_headless)


if __name__ == "__main__":
    sys.exit(main())
