"""Non-pickle, simulator-independent Fusion cache and training-time data contract."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .. import amp_motion as motion
from ..amp_features import G1_JOINT_ORDER
from .features import FEATURE_VERSION, JOINT_IDS, WINDOW, build_window_features, wrist_origins
from .sampling import SOURCES, WindowSampler, window_buckets


CACHE_VERSION = "g1_wr_md_v1"
CACHE_FILE = "poses.npz"


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(manifest):
    # Portable across workspaces and independent of audit RNG or compression.
    keys = ("version", "feature_version", "fps", "joint_order", "sources", "clips", "content_sha256")
    encoded = json.dumps({k: manifest[k] for k in keys}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def content_digest(arrays):
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}/{array.dtype.str}/{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_cache(manifest):
    if not manifest or not Path(manifest).expanduser().is_file():
        raise FileNotFoundError("Set G1_FUSION_MANIFEST to a prepared manifest.json. "
                                "Run scripts/tools/prepare_amp_fusion.py first.")
    path = Path(manifest).expanduser()
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (spec.get("version") != CACHE_VERSION or spec.get("feature_version") != FEATURE_VERSION
            or spec.get("joint_order") != list(G1_JOINT_ORDER) or spec.get("fps") != motion.FPS
            or spec.get("cache") != CACHE_FILE):
        raise ValueError("Incompatible Fusion manifest, frame rate, feature version or joint order.")
    cache = path.parent / CACHE_FILE
    if spec["fingerprint"] != fingerprint(spec) or spec["cache_sha256"] != file_digest(cache):
        raise ValueError("Fusion manifest or cache checksum mismatch.")
    with np.load(cache, allow_pickle=False) as archive:
        arrays = dict(archive)
    if content_digest(arrays) != spec["content_sha256"]:
        raise ValueError("Fusion physical data content mismatch.")
    clips = spec["clips"]
    lengths = np.array([entry["frames"] for entry in clips])
    offsets = np.r_[0, lengths.cumsum()]
    sources = [SOURCES.index(entry["source"]) for entry in clips]
    if (not len(clips) or np.any(lengths < WINDOW) or not np.array_equal(offsets, arrays["offsets"])
            or not np.array_equal(sources, arrays["source"])):
        raise ValueError("Invalid Fusion clip offsets or sources.")
    for field, width in (("root_pos_w", 3), ("root_quat_w", 4), ("joint_pos", len(G1_JOINT_ORDER))):
        value = arrays[field]
        if value.shape != (offsets[-1], width) or not np.isfinite(value).all():
            raise ValueError(f"Invalid Fusion cache field {field}.")
    return spec, arrays


def _clip_frames(pos, quat, joints):
    """Compute speeds *before* floor correction, separately for each clip."""
    frames = motion._pairs(pos, quat, joints)[:, :67]
    velocity = motion._speeds(pos, quat)
    labels = motion._strata(velocity)
    sustained = motion._sustained(labels)
    w, x, y, z = quat[:-1].T
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    vx, vy = np.gradient(pos[:, :2], axis=0)[:-1].T * motion.FPS
    xy = np.column_stack((np.cos(yaw)*vx + np.sin(yaw)*vy, np.cos(yaw)*vy - np.sin(yaw)*vx))
    return frames, velocity, labels, sustained, xy


class FusionLibrary:
    """Load both sources once. Expert draws never affect the independent RSI pool."""

    def __init__(self, manifest, device, expert_sampling="stratified", beta=.5, bucket_probs=None):
        spec, cache = load_cache(manifest)
        self.fingerprint = spec["fingerprint"]
        pos, quat, joints = (cache[k] for k in ("root_pos_w", "root_quat_w", "joint_pos"))
        offsets, source = cache["offsets"], cache["source"]
        # FK is frame-local. Its reset table omits only the final row globally;
        # below we also exclude every other clip end for RSI. D keeps all T rows.
        reset_poses, endpoints = motion._training_geometry(pos, quat, joints, G1_JOINT_ORDER)
        states = torch.from_numpy(np.column_stack((joints[:, JOINT_IDS], wrist_origins(joints),
                                                  endpoints[:, 6:].numpy())).astype(np.float32))
        features, bucket, reset_ids, resets = [], [], [], []
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            fields = _clip_frames(pos[start:stop], quat[start:stop], joints[start:stop])
            resets.append(fields)
            reset_ids.append(np.arange(start, stop - 1))
            bucket.append(window_buckets(*fields[1:4]))
            features.append(states[start:stop].unfold(0, WINDOW, 1).transpose(1, 2))

        frames, velocity, labels, sustained, xy = zip(*resets, strict=True)
        self.reset_poses = torch.as_tensor(reset_poses[np.concatenate(reset_ids)], dtype=torch.float32, device=device)
        self.reset_frames = torch.cat(frames).to(device)
        self.reset_velocity = torch.as_tensor(np.concatenate(velocity), dtype=torch.float32, device=device)
        self.reset_labels = torch.as_tensor(np.concatenate(labels), dtype=torch.long, device=device)
        self.reset_sustained = torch.as_tensor(np.concatenate(sustained), device=device)
        self.reset_xy = torch.as_tensor(np.concatenate(xy), dtype=torch.float32, device=device)
        self.windows = build_window_features(torch.cat(features).to(device))
        clip = np.repeat(np.arange(len(source)), np.diff(offsets) - WINDOW + 1)
        self.sampler = WindowSampler(source[clip], np.concatenate(bucket), clip, device,
                                     expert_sampling, beta, bucket_probs)
        self.summary = dict(self.sampler.summary, fingerprint=self.fingerprint, version=spec["version"],
                            feature_version=FEATURE_VERSION, fps=motion.FPS, frames=len(pos),
                            clips={name: int((source == i).sum()) for i, name in enumerate(SOURCES)},
                            rejected=len(spec["rejected"]), reset_frames=len(self.reset_frames))
        if (len(self.windows) != len(clip) or not torch.isfinite(self.windows).all()
                or not torch.isfinite(self.reset_frames).all()):
            raise ValueError("Invalid Fusion windows or reset frames.")

    def sample_expert(self, count):
        return self.windows[self.sampler.draw(count)]

    def sampling_stats(self):
        return self.sampler.stats()
