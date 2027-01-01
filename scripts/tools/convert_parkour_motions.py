"""Convert the two vendored PHP parkour assets to InstinctLab retargeted NPZs.

Only NumPy is required. Run from any directory with
``python scripts/tools/convert_parkour_motions.py``. The source files live in this
repository; this script never reads the separate PHP checkout.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np


MOTIONS = (
    Path(__file__).resolve().parents[2]
    / "source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions/parkour"
)

JOINT_NAMES = np.array(
    [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
        "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
)
# URDF axes in JOINT_NAMES order. All joints are one degree of freedom.
JOINT_AXES = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]] * 2
    + [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    + [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2,
    dtype=np.float64,
)


def _read_array(handle, dtype: str, trailing: int | None = None) -> np.ndarray:
    """Read the little-endian length-prefixed arrays in a PHP motion database."""
    rows = struct.unpack("<I", handle.read(4))[0]
    if trailing is None:
        shape = (rows,)
    else:
        cols = struct.unpack("<I", handle.read(4))[0]
        shape = (rows, cols, trailing) if trailing > 1 else (rows, cols)
    count = int(np.prod(shape))
    values = np.frombuffer(handle.read(count * np.dtype(dtype).itemsize), dtype=dtype)
    if values.size != count:
        raise ValueError("Truncated motion-matching database")
    return values.reshape(shape)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., 1:]
    cross = np.cross(xyz, v)
    return v + 2 * (q[..., :1] * cross + np.cross(xyz, cross))


def _save(path: Path | BinaryIO, fps: float, names: np.ndarray, joints: np.ndarray,
          root_pos: np.ndarray, root_quat: np.ndarray, box: dict, **metadata) -> None:
    assert joints.ndim == 2 and joints.shape[1] == 29
    assert root_pos.shape == (len(joints), 3) and root_quat.shape == (len(joints), 4)
    assert np.all(np.isfinite(joints)) and np.all(np.isfinite(root_pos))
    assert np.max(np.abs(np.linalg.norm(root_quat, axis=1) - 1)) < 1e-4
    np.savez_compressed(
        path,
        framerate=np.float64(fps),
        joint_names=names,
        joint_pos=joints.astype(np.float32),
        base_pos_w=root_pos.astype(np.float32),
        base_quat_w=root_quat.astype(np.float32),
        obstacle_pos=np.asarray(box["pos"], dtype=np.float32),
        obstacle_quat=np.asarray(box["quat"], dtype=np.float32),
        obstacle_size=np.asarray(box["size"], dtype=np.float32),
        **metadata,
    )
    print(f"{path.name}: {len(joints)} frames at {fps:g} Hz")


def read_g1_database(path: Path, *, include_contacts=False):
    """Decode a PHP G1 BIN once, preserving global frame order and half-open clip ranges."""
    with path.open("rb") as handle:
        positions = _read_array(handle, "<f4", 3)
        _read_array(handle, "<f4", 3)  # local linear velocity
        rotations = _read_array(handle, "<f4", 4)
        _read_array(handle, "<f4", 3)  # local angular velocity
        parents = _read_array(handle, "<i4")
        starts = _read_array(handle, "<i4")
        stops = _read_array(handle, "<i4")
        contacts = _read_array(handle, "u1", 1)  # foot contacts
        if handle.read(1):
            raise ValueError(f"Unexpected trailing bytes in {path.name}")
    frames = len(positions)
    if positions.shape != (frames, 31, 3) or rotations.shape != (frames, 31, 4):
        raise ValueError(f"Unexpected G1 skeleton: {positions.shape}, {rotations.shape}")
    if (not len(starts) or starts.shape != stops.shape or np.any(starts < 0) or np.any(starts >= stops)
            or np.any(stops > frames) or np.any(starts[1:] < stops[:-1])):
        raise ValueError(f"Invalid clip boundaries in {path.name}")
    if len(parents) != 31 or parents[0] != -1 or parents[1] != 0:
        raise ValueError("Unexpected simulation-root/pelvis hierarchy")

    sim_quat = rotations[:, 0].astype(np.float64)
    pelvis_local_quat = rotations[:, 1].astype(np.float64)
    pelvis_quat = _quat_mul(sim_quat, pelvis_local_quat)
    pelvis_pos = positions[:, 0].astype(np.float64) + _quat_rotate(
        sim_quat, positions[:, 1].astype(np.float64)
    )
    local = rotations[:, 2:].astype(np.float64)
    # Rotation quaternions were generated from the URDF revolute axes.
    parallel = np.sum(local[..., 1:] * JOINT_AXES[None], axis=-1)
    perpendicular = local[..., 1:] - parallel[..., None] * JOINT_AXES[None]
    if np.max(np.linalg.norm(perpendicular, axis=-1)) > 1e-4:
        raise ValueError("Database joint rotations do not match the G1 revolute axes")
    angles = 2 * np.arctan2(parallel, local[..., 0])
    angles = (angles + np.pi) % (2 * np.pi) - np.pi
    values = starts, stops, angles, pelvis_pos, pelvis_quat
    return (*values, contacts.astype(bool)) if include_contacts else values


def convert_climb() -> None:
    folder = MOTIONS / "climb_58"
    starts, stops, angles, pelvis_pos, pelvis_quat = read_g1_database(folder / "database_g1_climb_58.bin")
    if len(angles) != 2662 or not np.array_equal(starts, [0, 726, 1452, 1815, 2178, 2420]) or not np.array_equal(
        stops, [726, 1452, 1815, 2178, 2420, 2662]
    ):
        raise ValueError("Unexpected Climb58 clip boundaries")

    for clip, (start, stop) in enumerate(zip(starts, stops)):
        mirror = clip % 2 == 1
        box_file = "box_mirror.json" if mirror else "box.json"
        box = json.loads((folder / box_file).read_text(encoding="utf-8"))
        _save(
            folder / f"climb_58_clip_{clip:02d}_retargeted.npz",
            60.0, JOINT_NAMES, angles[start:stop], pelvis_pos[start:stop], pelvis_quat[start:stop], box,
            source_range=np.asarray([start, stop], dtype=np.int32),
        )


def _convert_holosoma_motion(folder: Path, stem: str, expected_boxes: int) -> None:
    with np.load(folder / f"{stem}_motion.npz") as source:
        poses = source["joint_pos"]
        names = source["joint_names"]
        fps = float(np.asarray(source["fps"]).item())
    if poses.ndim != 2 or poses.shape[1] != 36 or not np.array_equal(names, JOINT_NAMES):
        raise ValueError(f"Unexpected qpos layout or G1 joint order: {stem}")
    terrain = np.load(folder / f"{stem}_terrain.npy")
    if terrain.ndim != 3 or terrain.shape != (expected_boxes, 10, 10):
        raise ValueError(f"Unexpected terrain layout for {stem}: {terrain.shape}")
    # Each source provides one motion and ten terrain augmentations. Variant 0
    # supplies every box in the nominal scene, including the two-box climb.
    box_rows = terrain[:, 0]
    box_row = box_rows[0]
    box = {"pos": box_row[:3], "quat": box_row[3:7], "size": box_row[7:]}
    _save(
        folder / f"{stem}_retargeted.npz", fps, names,
        poses[:, 7:], poses[:, :3], poses[:, 3:7], box,
        terrain_variant=np.int32(0),
        obstacle_positions=box_rows[:, :3].astype(np.float32),
        obstacle_quats=box_rows[:, 3:7].astype(np.float32),
        obstacle_sizes=box_rows[:, 7:].astype(np.float32),
    )


def convert_low_step() -> None:
    _convert_holosoma_motion(MOTIONS / "low_step", "forward_walk0.8s_step0s", 1)


def convert_low_climb76() -> None:
    _convert_holosoma_motion(MOTIONS / "low_climb_76", "forward_walk0.9s_step0.7s", 2)


if __name__ == "__main__":
    convert_climb()
    convert_low_step()
    convert_low_climb76()
