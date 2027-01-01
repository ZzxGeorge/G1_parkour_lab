"""Extract the first PHP Step35 demonstration and solve the offline height bank."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "source/instinct_rl")]
from scripts.tools.convert_parkour_motions import JOINT_NAMES, _save, read_g1_database
from instinct_rl.composable_parkour import step35_ik as step35
from instinct_rl.composable_parkour.geometry import SIDES, frame_intervals
from instinct_rl.composable_parkour.reference import _slerp


def extract(php_dir, output):
    filename = "database_g1_step.bin"
    terrain = Path("terrain/step/box_mirror.json")  # PHP's original clip uses box_mirror
    if php_dir:
        root = Path(php_dir).expanduser()
        for bundle in (root, root / "php-motion-matching-database-v1"):
            if (bundle / filename).is_file() and (bundle / terrain).is_file():
                break
        else:
            installer = root / "scripts/download_assets.py"
            if not installer.is_file():
                raise FileNotFoundError(f"Need {filename} and {terrain} under {root}")
            bundle = root / "php-motion-matching-database-v1"
            subprocess.run([sys.executable, installer, "databases", "--destination", bundle], check=True)
    else:
        from scripts.composable_parkour.parkour_bin import _asset_root

        bundle = _asset_root([filename, terrain])
    start, stop, joints, root, quat, contact = read_g1_database(bundle / filename, include_contacts=True)
    if (start[0], stop[0]) != (0, 2100):
        raise ValueError("Expected PHP's original low-speed Step35 clip [0,2100)")
    box = json.loads((bundle / terrain).read_text(encoding="utf-8"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for part, bounds in step35.WINDOWS.items():
        frames = np.arange(*bounds, dtype=np.int32)
        _save(step35.raw_path(part, output), step35.FPS, JOINT_NAMES, joints[frames], root[frames], quat[frames],
              box, source_database=filename, source_clip=np.int32(0), mirrored=False,
              source_range=np.array(bounds, dtype=np.int32), source_frame=frames,
              source_terrain=terrain.as_posix(), contact_states=contact[frames])


def _support_stats(ik, feet, gap, mask):
    # Track the same low material point across successive support samples, so
    # heel-to-toe transitions do not look like a 17 cm slip.
    rows = {}
    for j, side in enumerate(SIDES):
        active = ik.contacts[:, j] & mask
        low = gap[:, j].min(1)
        worst = int(np.where(mask, low, np.inf).argmin())
        k = np.flatnonzero(active[:-1] & active[1:])
        ball = (gap[k, j] + gap[k + 1, j]).argmin(1)
        slip = np.linalg.norm(feet[k + 1, j, ball, :2] - feet[k, j, ball, :2], axis=1)
        rows[side] = dict(
            max_penetration_mm=float(1000 * max(0., -low[worst])),
            minimum_gap_mm=float(1000 * low[worst]), frame=int(ik.frames[worst]),
            support_peak_lift_mm=float(1000 * np.maximum(0., low[active]).max()),
            support_mean_abs_gap_mm=float(1000 * np.abs(low[active]).mean()),
            support_mean_slip_mm_per_frame=float(1000 * slip.mean()),
            support_max_slip_mm_per_frame=float(1000 * slip.max()))
    return rows


def _audit(ik, base, q, dh, label, writer):
    feet = ik.feet(base, q)
    lo, hi = ik.skeleton.limits
    margin = 1000 * (ik.length - ik.scene.entry.local(feet[ik.frames == 765, 1])[..., 0].max())
    report = dict(
        delta_h_m=float(dh), start_down_toe_margin_mm=float(margin),
        max_limit_violation_rad=float(max(0., np.maximum(lo - q, q - hi).max())),
        peak_joint_step_rad=float(np.abs(np.diff(q, axis=0)).max()),
        peak_second_difference_rad=float(np.abs(np.diff(q, n=2, axis=0)).max()),
        peak_joint_correction_rad=float(np.abs(q - ik.q).max()),
        peak_correction_step_rad=float(np.abs(np.diff(q - ik.q, axis=0)).max()),
        peak_pelvis_correction_mm=float(1000 * np.abs(base[:, 2] - ik.base[:, 2] - dh * ik.root_alpha).max()),
        foot_xy_rms_change_mm=float(1000 * np.sqrt(np.mean((feet[..., :2] - ik.source[..., :2])**2))),
    )
    for scene, (lo_frame, hi_frame) in {"original": (670, 841), **step35.WINDOWS}.items():
        inside, gap, wall = ik.gaps(feet, dh, scene)
        keep = (lo_frame <= ik.frames) & (ik.frames < hi_frame)
        report[scene] = _support_stats(ik, feet, gap, keep)
        report[scene]["wall_penetration_mm"] = float(1000 * max(0., -wall[keep].min()))
        for i in np.flatnonzero(keep):
            row = [label, scene, int(ik.frames[i])]
            for j in range(2):
                top = np.where(inside[i, j], gap[i, j], np.inf).min()
                floor = np.where(~inside[i, j], gap[i, j], np.inf).min()
                row.append(int(ik.contacts[i, j]))
                row.extend(round(1000 * v, 4) if np.isfinite(v) else "" for v in (floor, top, wall[i, j].min()))
            writer.writerow(row)
    return report


def _interpolation(ik, base, quat, joints):
    """FK of interpolated root/joints at 1/8-frame steps, at nodes and halfway between nodes."""
    frames = np.arange(ik.frames[0], ik.frames[-1] + .001, .125)
    lower = np.floor(frames - frames[0]).astype(int)
    upper = np.minimum(lower + 1, len(ik.frames) - 1)
    frac = frames - ik.frames[lower]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    rotations = np.stack([_slerp(quat[a], quat[b], w) for a, b, w in zip(lower, upper, frac, strict=True)])
    rows = []
    for i in range(2 * len(step35.NODES) - 1):
        nodes = [i // 2, (i + 1) // 2]
        dh = step35.NODES[nodes].mean()

        def interpolate(values):
            v = values[nodes].mean(axis=0)
            return v[lower] + frac[:, None] * (v[upper] - v[lower])

        feet = ik.feet(interpolate(base), interpolate(joints), quat=rotations)
        _, gap, wall = ik.gaps(feet, dh, frames=frames)
        low = np.minimum(gap, wall).min(axis=(1, 2))
        rows.append(dict(delta_h_m=float(dh), min_gap_mm=float(low.min() * 1000),
                         frame=float(frames[low.argmin()])))
    return rows


def audit(ik, cache, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(cache) as data:
        base, quat, joints = (data[k].astype(float) for k in ("base_pos_w", "base_quat_w", "joint_pos"))
        np.testing.assert_array_equal(data["source_frame"], ik.frames)
        np.testing.assert_allclose(data["height_delta"], step35.NODES)
    report = dict(fps=step35.FPS, top_m=ik.h0, length_m=ik.length, width_m=ik.scene.box_size[0],
                  bin_contacts={s: frame_intervals(ik.contacts[:, j], int(ik.frames[0]))
                                for j, s in enumerate(SIDES)})
    with (folder / "step35_events.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        fields = ("bin_flag", "floor_gap_mm", "top_gap_mm", "wall_gap_mm")
        writer.writerow(["reference", "scene", "bin_frame", *(f"{s}_{k}" for s in SIDES for k in fields)])
        report["raw"] = _audit(ik, ik.base, ik.q, 0., "raw", writer)
        for i, dh in enumerate(step35.NODES):
            name = f"ik_{dh * 100:+.0f}cm"
            report[name] = _audit(ik, base[i], joints[i], dh, name, writer)
    report["interpolation"] = _interpolation(ik, base, quat[0], joints)
    (folder / "step35_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Original box, L/R minimum sole gap in mm (frame), mean support slip in mm/frame")
    for label, info in report.items():
        if isinstance(info, dict) and "original" in info:
            feet = [info["original"][s] for s in SIDES]
            print(f"{label:10s} " + "  ".join(f"{x['minimum_gap_mm']:+7.3f} ({x['frame']})" for x in feet)
                  + "   " + " / ".join(f"{x['support_mean_slip_mm_per_frame']:.3f}" for x in feet))
    print(f"Cache: {cache}\nAudit and events: {folder}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--php-dir", type=Path, help="PHP checkout or extracted php-motion-matching-database-v1")
    parser.add_argument("--output", type=Path, default=step35.DIRECTORY, help="Directory for raw NPZs and IK cache")
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "output/step35_audit")
    parser.add_argument("--audit-only", action="store_true", help="Reuse prepared data, no PHP or SciPy required")
    parser.add_argument("--headless", action="store_true", help="This preparation tool always runs without a GUI")
    args = parser.parse_args()
    if not args.audit_only:
        extract(args.php_dir, args.output)
    ik = step35.Step35IK(args.output)
    cache = args.output / step35.CACHE_PATH.name
    if not args.audit_only:
        ik.write_cache(cache)
    audit(ik, cache, args.audit_dir)


if __name__ == "__main__":
    main()
