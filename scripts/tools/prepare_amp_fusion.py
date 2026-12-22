"""Prepare and verify the two real G1 AMP Fusion sources without launching Isaac Sim."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl.amp_fusion.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wr-dir", type=Path, default=ROOT / "data/amp_locomotion/WalkandRun")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--md-root", type=Path, help="Read a local pinned MotionDecode directory, without writing to it.")
    source.add_argument("--fetch-md", action="store_true", help="Fetch the pinned Git LFS objects into OUT_DIR/upstream.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".cache/g1_amp_fusion/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-samples", type=int, default=200000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        result = prepare(args.wr_dir, args.md_root, args.out_dir, fetch=args.fetch_md,
                         seed=args.seed, audit_samples=args.audit_samples)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Accepted {result['clips']}, rejected {result['rejected']}, {result['window_count']} four-frame windows")
    for source, counts in result["bucket_counts"].items():
        print(f"{source}: {counts}")
    draw = result["draw_audit"]
    print(f"Expected {result['source_probabilities']}, measured {draw['source_fractions']} in {draw['samples']} draws")
    print(f"Maximum bucket error {100 * draw['max_bucket_error']:.4f} percentage points")
    print("Fingerprint", result["fingerprint"])
    print("G1_FUSION_MANIFEST", (args.out_dir / "manifest.json").resolve())


if __name__ == "__main__":
    main()
