"""Audit the Stage 1A G1 locomotion reference pool without starting Isaac Sim."""

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl.amp_features import DEFAULT_MOTION_PATH, G1_JOINT_ORDER, training_motion_path
from instinct_rl.amp_motion import FPS, load_amp_motions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--path", help="Explicit offline comparison of a clip or directories separated by semicolons.",
    )
    source.add_argument("--amp_dataset", type=str.lower, choices=("mixed", "walkandrun"), default="mixed",
                        help="Audit the same expert and RSI pool as training (default: mixed).")
    parser.add_argument("--json", action="store_true", help="Print the machine-readable audit")
    args = parser.parse_args()
    try:
        path = args.path or training_motion_path(os.environ.get("AMP_MOTION_DIR") or ROOT / DEFAULT_MOTION_PATH)
        audit = load_amp_motions(path, G1_JOINT_ORDER, training=args.path is None, amp_dataset=args.amp_dataset).audit
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    audit["sampling_note"] = ("probabilities and command_weights describe legacy BCE sampling only. "
                              "LSGAN preloads continuous phases from equally weighted clips in the selected dataset.")
    if args.json:
        print(json.dumps(audit, indent=2))
        return
    print(f"Clips by format {audit['formats']}, by source Hz {audit['source_fps']}")
    print(f"{audit['clips']} clips at {FPS} Hz, {audit['frames']} frames, "
          f"{audit['pairs']} within-clip pairs, {audit['duration_s']:.2f} s of intervals")
    if "php_clipped_frames" in audit:
        print(f"PHP joint positions projected to G1 limits in {audit['php_clipped_frames']} frames before FK.")
    if "rsi_candidates" in audit:
        print(f"Directional RSI candidates: {audit['rsi_candidates']}")
    print("Yaw-frame estimates over 0.82 s. Run means speed >= 1.5 m/s. Sustained means >= 0.4 s.")
    print(audit["sampling_note"])
    print(f"{'stratum':<15}{'pairs':>8}{'seconds':>10}{'sustained':>12}{'BCE %':>10}{'BCE gate':>10}")
    for name, count in audit["strata"].items():
        print(f"{name:<15}{count:>8}{count / FPS:>10.2f}{audit['sustained'][name]:>12}"
              f"{100 * audit['probabilities'][name]:>10.2f}{audit['command_weights'][name]:>10.3f}")
    print("Speed bins [lower, upper) in m/s or rad/s. Raw vy includes turns.")
    for key, hist in audit["histograms"].items():
        edges = [-float("inf"), *hist["edges"], float("inf")]
        bins = [f"[{a:g},{b:g})={count}" for a, b, count in zip(edges, edges[1:], hist["counts"])]
        print(f"{key:<13} " + "  ".join(bins))


if __name__ == "__main__":
    main()
