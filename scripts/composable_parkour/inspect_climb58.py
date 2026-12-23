"""Audit the two local Climb58 references using only the tracked NPZ, URDF and NumPy."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl.composable_parkour.clock import SupportLimits, audit_clocks
from instinct_rl.composable_parkour.geometry import SIDES, audit_geometry, event_rows, frame_intervals
from instinct_rl.composable_parkour.reference import (
    NPZ, URDF, WINDOWS, alignment, build_scenes, load_motion, opposite, relocate,
)


def annotate(motion, scene):
    """Proximity + pelvis recovery can suggest a window but cannot measure load."""
    limits = SupportLimits()
    rows = event_rows(motion, scene)
    for row in rows:
        i = row["frame"]
        up = i <= WINDOWS["up"][1]
        down = i >= WINDOWS["down"][0]
        clear = not any(v for k, v in row.items() if "_knee_" in k or "_wrist_" in k)
        stable = clear and abs(row["vz_mps"]) <= limits.max_vz_mps
        both_top = all(row[f"{side}_foot_top"] for side in SIDES)
        both_ground = all(row[f"{side}_foot_ground"] for side in SIDES)
        row.update(
            up=up, overlap=up and down, down=down,
            top_candidate=up and both_top and stable and row["height_above_top_m"] >= limits.min_height_m,
            recovery_candidate=down and both_ground and stable and row["z_m"] >= limits.min_height_m,
        )
    return rows


def write_events(path, rows):
    def field(v):
        if isinstance(v, bool):
            return int(v)
        return f"{v:.7f}" if isinstance(v, float) else v

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows[0])
        writer.writerows([field(v) for v in row.values()] for row in rows)


def inspect(out):
    motion = load_motion()
    scenes = build_scenes(motion)
    short = scenes["short"]
    original = annotate(motion, short)
    mirrored = annotate(relocate(motion, short, "full", mirror=True), short)
    flags = [key for key in original[0] if key.startswith(("left_", "right_"))]
    mismatches = [(row["frame"], k) for row, other in zip(original, mirrored, strict=True)
                  for k in flags if row[k] != other[opposite(k)]]
    intervals = {k: frame_intervals([r[k] for r in original]) for k in original[0]
                 if isinstance(original[0][k], bool)}
    segments = {
        "source": NPZ.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(NPZ.read_bytes()).hexdigest(),
        "urdf": URDF.relative_to(ROOT).as_posix(), "frames": motion.num_frames, "fps": motion.fps,
        "windows_zero_based_inclusive": {
            part: dict(frames=[a, b], seconds=[a / motion.fps, b / motion.fps])
            for part, (a, b) in {**WINDOWS, "overlap": (WINDOWS["down"][0], WINDOWS["up"][1])}.items()
        },
        "platforms": {name: scene.as_dict() for name, scene in scenes.items()},
        "alignments": {name: {part: alignment(motion, scene, part).as_dict() for part in scene.parts}
                       for name, scene in scenes.items()},
    }
    audit = {
        "mode": "geometry_only_no_physical_loads", "intervals": intervals,
        "mirrored_label_mismatches": mismatches,
        "original": audit_geometry(motion, scenes), "mirrored": audit_geometry(motion, scenes, mirror=True),
        "clock": audit_clocks(motion, scenes),
    }
    out.mkdir(parents=True)
    write_events(out / "clip_02_events.csv", original)
    write_events(out / "clip_02_mirrored_events.csv", mirrored)
    for filename, data in (("segments.json", segments), ("audit.json", audit)):
        (out / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{motion.num_frames} frames @ {motion.fps:g} Hz. Geometry only, inclusive source frames.")
    for key in ("right_foot_top", "left_foot_top", "top_candidate", "overlap", "recovery_candidate"):
        print(f"  {key}: {intervals[key]}")
    print(f"Mirror label mismatches: {len(mismatches)}")
    for mode in ("original", "mirrored"):
        parts = [p for scene in audit[mode]["scenes"].values() for p in scene.values()]
        print(f"{mode}: {len(parts)} segments, foot mismatches {sum(not p['foot_top_matches'] for p in parts)}, "
              f"added-volume overlaps {sum(len(p['extra_overlap_frames']) for p in parts)}")
    for name, trials in audit["clock"]["descent_after_wait"].items():
        print(f"{name} after 0.5 / 3 s: {[r['source_frame'] for r in trials]}")
    print(f"Saved in {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New folder for events, segments and audit.")
    args = parser.parse_args()
    inspect(args.output or ROOT / "output/climb58" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))


if __name__ == "__main__":
    main()
