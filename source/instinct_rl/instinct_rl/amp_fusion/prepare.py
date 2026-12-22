"""Pinned, offline-only conversion of WalkandRun and Legged Lab MotionDecode."""

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from .. import amp_motion as motion
from ..amp_features import G1_JOINT_ORDER
from .data import CACHE_FILE, CACHE_VERSION, FusionLibrary, content_digest, file_digest, fingerprint
from .features import FEATURE_VERSION, WINDOW
from .sampling import BUCKETS, SOURCES


ROOT = Path(__file__).resolve().parents[4]
WR_REV = "6c7a2947fccc973e4af8e6d90e550400f1b6fcfc"
MD_REV = "4a51f6b37547e84de53f6a430c76b940c09fb01c"
MD_DIR = "datasets/lerobotv3_data/g1_amp_motiondecode_50hz"
MD_INFO = "meta/info.json"
MD_DATA = "data/chunk-000/file-000.parquet"
MD_FILES = {
    MD_INFO: (4097, "cb7a7742a9e934124060de103a5d79fc3f7e0c4c67a4c58cc28020bc7c20b286"),
    MD_DATA: (8431196, "afd35359c407f894f9920656b9f45c72cd944656747fd34ac4a99e0bad045bb2"),
}
POSITION = "motion.root_link_position_w"
QUATERNION = "motion.root_link_quaternion_w"
JOINTS = "motion.joint_position"
MD_EPISODES = 160
MD_LENGTH = 151


def verify_input(path, expected_sha, expected_bytes=None):
    with path.open("rb") as stream:
        if stream.read(128).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{path} is a Git LFS pointer. Fetch the actual data file.")
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"Wrong size for {path}: got {size}, expected {expected_bytes} bytes.")
    if file_digest(path) != expected_sha:
        raise ValueError(f"Wrong SHA-256 for {path}. Use the pinned dataset version.")
    return {"bytes": size, "sha256": expected_sha}


def _publish(tmp, path):
    # Both paths share a filesystem. Neither operation publishes partial files
    # or overwrites existing data, even if two preparers finish simultaneously.
    if os.name == "nt":
        os.rename(tmp, path)  # On Windows rename refuses an existing destination.
    else:
        os.link(tmp, path)  # TemporaryDirectory later removes the staging link.


def motiondecode_files(root, fetch=False):
    files = {}
    for name, (size, sha) in MD_FILES.items():
        path = root / name
        if fetch and not path.exists():
            # The JSON metadata and the Parquet shard are both Git LFS objects.
            url = f"https://media.githubusercontent.com/media/zitongbai/legged_lab/{MD_REV}/{MD_DIR}/{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                tmp = Path(folder) / path.name
                with urlopen(url, timeout=90) as response, tmp.open("xb") as stream:
                    shutil.copyfileobj(response, stream)
                verify_input(tmp, sha, size)
                _publish(tmp, path)
        files[name] = verify_input(path, sha, size)
    return files


def _joint_order(info):
    if (info.get("robot_type"), info.get("fps"), info.get("codebase_version"),
            info.get("total_episodes"), info.get("total_frames")) != (
            "g1", motion.FPS, "v3.0", MD_EPISODES, MD_EPISODES * MD_LENGTH):
        raise ValueError("Expected G1 MotionDecode v3.0 at 50 Hz, 160 episodes of 151 frames.")
    features = info["features"]
    for key, expected in ((POSITION, list("xyz")), (QUATERNION, list("xyzw")), (JOINTS, list(G1_JOINT_ORDER))):
        field = features[key]
        names = field["names"]
        if (field["dtype"] != "float32" or field["shape"] != [len(expected)]
                or len(names) != len(expected) or set(names) != set(expected)
                or (key != JOINTS and names != expected)):
            raise ValueError(f"Invalid MotionDecode schema or duplicate field names for {key}.")
    return [features[JOINTS]["names"].index(name) for name in G1_JOINT_ORDER]


def _episode_order(episode, frame, timestamp, count=MD_EPISODES, length=MD_LENGTH):
    order = np.lexsort((frame, episode))
    if (not np.array_equal(episode[order], np.repeat(np.arange(count), length))
            or not np.array_equal(frame[order], np.tile(np.arange(length), count))):
        raise ValueError("Missing or duplicate MotionDecode episode/frame index.")
    if not np.allclose(timestamp[order], frame[order] / motion.FPS, rtol=0, atol=1e-6):
        raise ValueError("MotionDecode timestamps are inconsistent with the 50 Hz frame clock.")
    return order.reshape(count, length)


def _md_pose(pos, quat_xyzw, joints, indices):
    return pos, quat_xyzw[:, [3, 0, 1, 2]], joints[:, indices]


def _md_clips(root):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Install pyarrow for offline preparation only: python -m pip install pyarrow") from exc

    indices = _joint_order(json.loads((root / MD_INFO).read_text(encoding="utf-8")))
    expected = {"episode_index": pa.int64(), "frame_index": pa.int64(), "timestamp": pa.float32(),
                "motion.id": pa.string(), POSITION: pa.list_(pa.float32(), 3),
                QUATERNION: pa.list_(pa.float32(), 4), JOINTS: pa.list_(pa.float32(), 29)}
    table = pq.read_table(root / MD_DATA, columns=list(expected))
    for key, dtype in expected.items():
        if table[key].type != dtype or table[key].null_count:
            raise ValueError(f"Missing values or incorrect Parquet column type for {key}.")
    order = _episode_order(*(table[k].to_numpy() for k in ("episode_index", "frame_index", "timestamp")))
    names = table["motion.id"].to_numpy()
    pos, quat, joints = (np.stack(table[k].to_numpy()).astype(np.float64) for k in (POSITION, QUATERNION, JOINTS))
    for episode, ids in enumerate(order):
        label = names[ids[0]]
        if np.any(names[ids] != label):
            raise ValueError(f"Inconsistent motion.id in episode {episode}.")
        record = {"source": "MD", "episode": episode, "motion_id": label, "path": MD_DATA}
        yield record, _md_pose(pos[ids], quat[ids], joints[ids], indices)


def _wr_files(root):
    with (ROOT / "data/amp_locomotion/manifest.tsv").open(encoding="utf-8", newline="") as stream:
        entries = {Path(row["path"]).name: row["sha256"] for row in csv.DictReader(stream, delimiter="\t")
                   if row["path"].startswith("WalkandRun/")}
    if len(entries) != 17 or set(entries) != {p.name for p in root.glob("*.npz")}:
        raise ValueError(f"Expected all 17 archived WalkandRun files at {root}.")
    return {name: verify_input(root / name, entries[name]) for name in sorted(entries)}


def _wr_clips(root, files):
    for name in files:
        kind, fps, pos, quat, joints = motion._read_clip(root / name, G1_JOINT_ORDER)
        if kind != "walkandrun":
            raise ValueError(f"Unexpected WalkandRun clip format for {name}.")
        record = {"source": "WR", "episode": Path(name).stem, "motion_id": name, "path": name}
        yield record, motion._resample(fps, pos, quat, joints)


def _unflip(quat):
    q = motion._unit(quat)
    dots = (q[1:] * q[:-1]).sum(axis=1)
    q[1:] *= np.cumprod(np.where(dots < 0, -1., 1.))[:, None]
    return q


def inspect_clip(record, pos, quat, joints):
    """Reject an entire anomalous clip. Never splice across the bad interval."""
    if pos.shape != (len(joints), 3) or quat.shape != (len(joints), 4) or joints.shape[1:] != (29,):
        raise ValueError("Invalid Fusion pose array shape.")
    if len(joints) < WINDOW:
        return None, [{"reason": "too_short", "frames": len(joints)}]
    issues = []
    for key, field in (("position", pos), ("quaternion", quat), ("joint", joints)):
        for frame, column in np.argwhere(~np.isfinite(field)):
            issues.append({"reason": "non_finite", "field": key, "frame": int(frame),
                           "component": G1_JOINT_ORDER[column] if key == "joint" else int(column),
                           "value": str(field[frame, column])})
    if issues:
        return None, issues
    norms = np.linalg.norm(quat, axis=-1)
    for frame in np.where(np.abs(norms - 1.) >= .01)[0]:
        issues.append({"reason": "quaternion_norm", "frame": int(frame), "value": float(norms[frame])})
    if issues:
        return None, issues
    quat = _unflip(quat)
    # Exclude copied synthetic holds; a natural stop inside a moving clip survives.
    if "synthetic=standing" in record["motion_id"] and max(
            np.ptp(a, axis=0).max() for a in (pos, quat, joints)) < 1.e-6:
        fields = {k: x[:1] for k, x in zip(("pos", "quat", "joints"), (pos, quat, joints))}
        return None, [{"reason": "synthetic_standing_copy", "pose_sha256": content_digest(fields)}]
    low, high = motion._joint_limits(G1_JOINT_ORDER)
    for i, k in np.argwhere((joints < low - .0001) | (joints > high + .0001)):
        issues.append({"reason": "joint_limit", "frame": int(i), "joint": G1_JOINT_ORDER[k],
                       "value": float(joints[i, k]), "limits": [float(low[k]), float(high[k])]})
    speed = np.abs(np.diff(joints, axis=0)) * motion.FPS
    for i, k in np.argwhere(speed > 40.):
        issues.append({"reason": "joint_jump", "frame": int(i), "next_frame": int(i + 1),
                       "joint": G1_JOINT_ORDER[k], "value": float(joints[i, k]),
                       "next_value": float(joints[i + 1, k]), "speed_rad_s": float(speed[i, k])})
    dots = (quat[1:] * quat[:-1]).sum(axis=1)
    for name, value, limit in (("translation_jump", np.linalg.norm(np.diff(pos, axis=0), axis=-1), 8.),
                               ("orientation_jump", 2 * np.arccos(dots.clip(0, 1)), 20.)):
        for frame in np.flatnonzero(value * motion.FPS > limit):
            issues.append({"reason": name, "frame": int(frame), "value": float(value[frame] * motion.FPS)})
    return (None if issues else (pos, quat, joints)), issues


def _build_cache(folder, wr_root, md_root, fetch):
    wr_files = _wr_files(wr_root)
    md_files = motiondecode_files(md_root, fetch)
    sources = {
        "WR": {"repo": "https://github.com/ccrpRepo/AMP_mjlab", "revision": WR_REV, "files": wr_files,
               "path": "src/assets/motions/g1/amp/WalkandRun"},
        "MD": {"repo": "https://github.com/zitongbai/legged_lab", "revision": MD_REV, "files": md_files,
               "path": MD_DIR},
    }
    accepted, rejected, poses = [], [], []
    for stream in (_wr_clips(wr_root, wr_files), _md_clips(md_root)):
        for record, raw in stream:
            record["frames"] = len(raw[0])
            fields, issues = inspect_clip(record, *raw)
            if issues:
                rejected.append(dict(record, issues=issues))
                continue
            accepted.append(dict(record, windows=record["frames"] - WINDOW + 1))
            poses.append(fields)
    if not poses:
        raise ValueError("No valid Fusion data after quality checks.")
    arrays = {name: np.concatenate(parts).astype("<f8", copy=False) for name, parts in
              zip(("root_pos_w", "root_quat_w", "joint_pos"), zip(*poses, strict=True), strict=True)}
    arrays["offsets"] = np.cumsum([0] + [c["frames"] for c in accepted], dtype="<i8")
    arrays["source"] = np.array([SOURCES.index(c["source"]) for c in accepted], dtype="<i8")
    np.savez_compressed(folder / CACHE_FILE, **arrays)
    spec = {"version": CACHE_VERSION, "feature_version": FEATURE_VERSION, "fps": motion.FPS,
            "joint_order": list(G1_JOINT_ORDER), "quaternion_order": "wxyz", "sources": sources,
            "clips": accepted, "rejected": rejected, "cache": CACHE_FILE,
            "content_sha256": content_digest(arrays), "cache_sha256": file_digest(folder / CACHE_FILE)}
    spec["fingerprint"] = fingerprint(spec)
    return spec


def sample_audit(library, seed, samples):
    sampler = library.sampler
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        ids = sampler.draw(samples)
    audit = {"seed": seed, "samples": samples}
    for field, labels in (("source", SOURCES), ("bucket", BUCKETS), ("clip", range(sampler.num_clips))):
        index = getattr(sampler, field)
        n = np.bincount(index[ids].numpy(), minlength=len(labels))
        values = n / samples
        audit[field + "_draws"] = dict(zip(labels, n.tolist(), strict=True))
        if field == "clip":
            audit["max_clip_fraction"] = float(values.max())
        else:
            audit[field + "_fractions"] = dict(zip(labels, values.tolist(), strict=True))
            expected = np.asarray([sampler.summary[field + "_probabilities"][x] for x in labels])
            audit["max_" + field + "_error"] = float(np.max(np.abs(values - expected)))
    return audit


def _dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(wr_root, md_root, out_dir, *, fetch=False, seed=42, audit_samples=200000):
    """Prepare a complete v1 cache, publishing its manifest only after the CPU training loader passes."""
    if audit_samples < 1:
        raise ValueError("Expected positive --audit-samples.")
    out_dir.mkdir(exist_ok=True, parents=True)
    outputs = (CACHE_FILE, "audit.json", "manifest.json")
    for name in outputs:
        if (out_dir / name).exists():
            raise FileExistsError(f"{out_dir / name} already exists. Choose a new --out-dir.")
    if fetch:
        if md_root is not None:
            raise ValueError("Choose either --md-root or --fetch-md.")
        md_root = out_dir / "upstream"
    if md_root is None:
        raise ValueError("Supply --md-root or --fetch-md for the pinned MotionDecode data.")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        folder = Path(tmp)
        spec = _build_cache(folder, wr_root, md_root, fetch)
        _dump(folder / "manifest.json", spec)
        library = FusionLibrary(folder / "manifest.json", "cpu")
        spec["summary"] = library.summary
        audit = dict(library.summary, rejected_clips=spec["rejected"],
                     draw_audit=sample_audit(library, seed, audit_samples))
        _dump(folder / "audit.json", audit)
        _dump(folder / "manifest.json", spec)
        for name in outputs:
            _publish(folder / name, out_dir / name)
    return audit
