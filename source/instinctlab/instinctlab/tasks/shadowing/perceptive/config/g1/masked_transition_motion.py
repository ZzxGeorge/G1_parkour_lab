"""Read-only NPZ geometry and URDF forward kinematics for spatially masked transitions."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


def quat_rotate(q, v):
    cross = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * cross + np.cross(q[..., 1:], cross)


def conjugate(q):
    result = q.copy()
    result[..., 1:] *= -1
    return result


def rpy_quat(rpy):
    roll, pitch, yaw = np.asarray(rpy) / 2
    return quat_mul(quat_mul(np.array([np.cos(yaw), 0., 0., np.sin(yaw)]),
                             np.array([np.cos(pitch), 0., np.sin(pitch), 0.])),
                    np.array([np.cos(roll), np.sin(roll), 0., 0.]))


class TransitionMotion:
    """The original clip stays unchanged; all interpolation is performed in memory."""

    def __init__(self, npz_path, urdf_path, start_fraction=0.12):
        self.path = str(Path(npz_path).resolve())
        with np.load(npz_path, allow_pickle=False) as data:
            self.fps = float(data["framerate"])
            self.joint_names = data["joint_names"].tolist()
            self.joint_pos = data["joint_pos"].astype(np.float64)
            self.root_pos = data["base_pos_w"].astype(np.float64)
            self.root_quat = data["base_quat_w"].astype(np.float64)
            self.box_pos = data["obstacle_pos"].astype(np.float64)
            self.box_quat = data["obstacle_quat"].astype(np.float64)
            self.box_size = data["obstacle_size"].astype(np.float64)
        if not 0 <= start_fraction < 1 or self.fps <= 0 or len(self.root_pos) < 2:
            raise ValueError("Invalid clip duration or start_fraction.")
        self.num_frames = len(self.root_pos)
        self.duration = self.num_frames / self.fps
        self.end_time = (self.num_frames - 1) / self.fps
        self.start_time = start_fraction * self.duration
        self.root_quat /= np.linalg.norm(self.root_quat, axis=-1, keepdims=True)
        for i in range(1, self.num_frames):
            if self.root_quat[i] @ self.root_quat[i-1] < 0:
                self.root_quat[i] *= -1
        self.box_quat /= np.linalg.norm(self.box_quat)
        self.start_pos = self.sample(self.root_pos, self.start_time)
        self.end_pos = self.root_pos[-1].copy()
        normal = quat_rotate(self.box_quat, np.array([0., 1., 0.]))
        self.approach_sign = float(np.sign((self.box_pos - self.start_pos) @ normal))
        if self.approach_sign == 0:
            raise ValueError("Cannot determine which side of the obstacle the motion approaches.")
        self.normal = normal * self.approach_sign
        self.front_pos = self.box_pos - self.normal * self.box_size[1] / 2
        self.entry_s = float((self.start_pos - self.front_pos) @ self.normal)
        self.exit_s = float((self.end_pos - self.front_pos) @ self.normal)
        if self.entry_s >= self.exit_s:
            raise ValueError("Motion must advance from the entry boundary to the exit boundary.")
        self.root_vel = np.gradient(self.root_pos, 1 / self.fps, axis=0)
        self.joint_vel = np.gradient(self.joint_pos, 1 / self.fps, axis=0)
        qdot = np.gradient(self.root_quat, 1 / self.fps, axis=0)
        self.root_ang_vel = 2 * quat_mul(qdot, conjugate(self.root_quat))[:, 1:]
        self.body_pos, self.body_quat = self._forward_kinematics(urdf_path)

    def sample(self, values, time_s):
        index = float(np.clip(time_s * self.fps, 0, self.num_frames - 1))
        left = int(index)
        right = min(left + 1, self.num_frames - 1)
        return values[left] * (1 - index + left) + values[right] * (index - left)

    def _forward_kinematics(self, urdf_path):
        joints = ET.parse(urdf_path).getroot().findall("joint")
        parents = {j.find("parent").get("link") for j in joints}
        children = {j.find("child").get("link") for j in joints}
        roots = parents - children
        if len(roots) != 1:
            raise ValueError(f"Expected one URDF root, found {roots}")
        root = roots.pop()
        positions, rotations = {root: self.root_pos.copy()}, {root: self.root_quat.copy()}
        indices = {name: i for i, name in enumerate(self.joint_names)}
        pending = list(joints)
        while pending:
            previous_count = len(pending)
            for joint in pending[:]:
                parent = joint.find("parent").get("link")
                if parent not in positions:
                    continue
                child = joint.find("child").get("link")
                origin = joint.find("origin")
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
                positions[child] = positions[parent] + quat_rotate(rotations[parent], xyz)
                rotations[child] = quat_mul(rotations[parent], rpy_quat(rpy))
                if joint.get("type") in ("revolute", "continuous"):
                    angle = self.joint_pos[:, indices[joint.get("name")]]
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    axis /= np.linalg.norm(axis)
                    delta = np.concatenate((np.cos(angle / 2)[:, None], np.sin(angle / 2)[:, None] * axis), axis=-1)
                    rotations[child] = quat_mul(rotations[child], delta)
                pending.remove(joint)
            if len(pending) == previous_count:
                raise ValueError("Unresolved URDF kinematic chain.")
        return positions, rotations
