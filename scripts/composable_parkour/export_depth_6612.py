"""Export a raw-6612D Stage 4A actor with its control and D435i calibration metadata."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.depth_stage4a import export_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default <run>/exported/model_N.jit and .json")
    args = parser.parse_args()
    destination = args.output or args.checkpoint.parent / "exported" / args.checkpoint.with_suffix(".jit").name
    error = export_student(args.checkpoint, destination)
    print(f"Stage 4A TorchScript {destination}, metadata {destination.with_suffix('.json')}, max |Δaction|={error:.3g}")


if __name__ == "__main__":
    main()
