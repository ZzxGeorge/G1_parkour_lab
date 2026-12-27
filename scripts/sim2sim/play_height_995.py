"""Drive a Stage 2, Stage 3A, Joint, V3 or V3.1 policy on a fixed 3 m platform in MuJoCo."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .play_mujoco import run_player
from .policy import load_height_policy


EXPERIMENTS = ("g1_composable_height_dagger_995d", "g1_composable_transition_ppo_995d",
               "g1_composable_transition_joint_ppo_995d", "g1_composable_stage3_v3_ppo_995d",
               "g1_composable_stage3_v31_ppo_995d")


def make_robot(args):
    # Defer MuJoCo until the shared launcher has selected the headless GL backend.
    from .height_robot import HeightG1, build_height_model

    return HeightG1(build_height_model(friction=args.friction), spawn=args.spawn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spawn", choices=("ground", "platform"), default="ground",
                        help="Start facing the entrance from 2.5 m away, or on top at the center.")
    return run_player(parser, title="Stage 2 / 3A / Joint / V3 / V3.1 | Height 995D", experiments=EXPERIMENTS,
                      policy_loader=load_height_policy, robot_factory=make_robot)


if __name__ == "__main__":
    sys.exit(main())
