"""Drive the standalone Stage 4A depth student in a real MuJoCo collision scene."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .play_height_995 import add_scene_arguments
from .play_mujoco import run_player


def load_policy(path):
    # run_player selects the GL backend before importing MuJoCo.
    from .depth_robot import load_depth_policy
    return load_depth_policy(path)


def make_robot(args):
    from .depth_robot import DepthG1
    from .height_robot import build_height_model

    model = build_height_model(args.friction, flat=args.spawn == "flat", length=args.platform_length,
                               width=args.platform_width, height=args.platform_height, center=args.platform_center,
                               thickness=max(.75, args.platform_height))
    robot = DepthG1(model, args.spawn, spawn_yaw_deg=args.spawn_yaw_deg, metadata=args.policy_metadata,
                    show_depth_camera=args.show_depth_camera)
    print(f"{robot.scene_label}    spawn={robot.spawn}    yaw={args.spawn_yaw_deg:g} deg    "
          f"taps={robot.depth_taps}    latency={robot.camera.delay * 1e3:g} ms")
    return robot


def run_depth_player(*, title, experiment):
    """Use the same D435i, control loop and command UI for both visual policies."""
    parser = argparse.ArgumentParser(description=f"{title} — standalone MuJoCo Sim2Sim")
    add_scene_arguments(parser)
    parser.add_argument("--show-depth-camera", "--show_depth_camera", action="store_true",
                        help="Display all four input frames with tap indices and capture ages.")
    return run_player(parser, title=title, experiments=(experiment,),
                      policy_loader=load_policy, robot_factory=make_robot)


def main():
    from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT

    return run_depth_player(title="Stage 4A | Depth 6612D", experiment=EXPERIMENT)


if __name__ == "__main__":
    sys.exit(main())
