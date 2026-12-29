"""Create the V3.3-B offline UP bank and a separate diagnostic JSON without Isaac Sim."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/composable_parkour/v33b/climb58_up_ik.npz")
    args = parser.parse_args()
    # Small banded solves are substantially faster without BLAS thread fan-out.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

    from instinct_rl.composable_parkour.v33b_ik import generate

    output = args.output.expanduser().resolve()
    report = generate(output)
    print(f"H0 max error {report['h0_max_error']}, max interpolation error "
          f"{report['interpolation_max_mm']:.4f} mm")
    print(f"Saved {output} and {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
