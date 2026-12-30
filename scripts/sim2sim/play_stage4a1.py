"""Play a Stage 4A.1 depth DAgger student with the shared D435i MuJoCo backend."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .play_depth_6612 import run_depth_player


def main():
    from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT_4A1

    return run_depth_player(title="Stage 4A.1 | Depth DAgger 6612D", experiment=EXPERIMENT_4A1)


if __name__ == "__main__":
    sys.exit(main())
