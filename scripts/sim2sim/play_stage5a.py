"""Play the online Stage 5A visual PPO actor in Python MuJoCo."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .play_depth_6612 import run_depth_player


def main():
    from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT

    return run_depth_player(title="Stage 5A | Depth PPO 6612D", experiment=EXPERIMENT)


if __name__ == "__main__":
    sys.exit(main())
