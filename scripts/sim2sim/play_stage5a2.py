"""Play the online Stage 5A.2 depth PPO actor in Python MuJoCo."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from .play_depth_6612 import run_depth_player


def main():
    # Stage 5A.2 uses the 5A.1 checkpoint format with a dedicated training --logroot.
    return run_depth_player(
        title="Stage 5A.2 | Depth PPO 6612D",
        experiment="g1_composable_stage5a2_depth_ppo_6612d",
    )


if __name__ == "__main__":
    sys.exit(main())
