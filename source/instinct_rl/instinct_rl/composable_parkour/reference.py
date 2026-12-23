"""Climb58 reference segments in top-edge frames. All quaternions are WXYZ."""

from copy import copy
from dataclasses import dataclass, replace
import importlib.util
from pathlib import Path

import numpy as np


# The original module has no Kit dependencies, but importing its config package
# would initialize Isaac Lab and the task registry. Reuse the inspector's loader.
LAB = Path(__file__).resolve().parents[3] / "instinctlab/instinctlab"
SHADOW = LAB / "tasks/shadowing"
NPZ = SHADOW / "beyondmimic/config/g1/motions/parkour/climb_58/climb_58_clip_02_retargeted.npz"
URDF = LAB / "assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf"
_spec = importlib.util.spec_from_file_location(
    "_climb58_motion", SHADOW / "perceptive/config/g1/masked_transition_motion.py"
)
_motion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_motion)
TransitionMotion = _motion.TransitionMotion
quat_rotate, quat_mul = _motion.quat_rotate, _motion.quat_mul
rpy_quat, conjugate = _motion.rpy_quat, _motion.conjugate

WINDOWS = {"full": (0, 362), "up": (0, 270), "down": (250, 362)}
UP = np.array([0., 0., 1.])


def load_motion():
    """Keep the approach, including the frames before the old transition mask."""
    motion = TransitionMotion(NPZ, URDF, start_fraction=0.)
    motion.body_vel = {k: np.gradient(p, 1. / motion.fps, axis=0) for k, p in motion.body_pos.items()}
    return motion


@dataclass(frozen=True)
class Edge:
    origin: np.ndarray
    forward: np.ndarray

    @property
    def basis(self):
        return np.column_stack((self.forward, np.cross(UP, self.forward), UP))

    def local(self, points):
        return (np.asarray(points) - self.origin) @ self.basis

    def world(self, points):
        return np.asarray(points) @ self.basis.T + self.origin

    def as_dict(self):
        return {"origin": self.origin.tolist(), "forward": self.forward.tolist()}


@dataclass(frozen=True)
class Platform:
    """Static box pose in environment coordinates, not the reference robot's pose."""
    name: str
    box_pos: np.ndarray
    box_quat: np.ndarray
    box_size: np.ndarray
    entry: Edge
    exit: Edge
    parts: tuple[str, ...]

    @property
    def top(self):
        return float(self.box_pos[2] + self.box_size[2] / 2)

    def with_exit(self, side="straight", offset=0.):
        """Choose an edge and shift its anchor in metres to the exit's left."""
        n, left = self.entry.basis[:, :2].T
        width, length, _ = self.box_size
        axis, depth, span = {"straight": (n, length, width), "left": (left, width, length),
                             "right": (-left, width, length), "return": (-n, length, width)}[side]
        if abs(offset) > span / 2:
            raise ValueError("Exit anchor is outside the edge")
        center = self.box_pos + UP * (self.box_size[2] / 2)
        edge = Edge(center + axis * (depth / 2) + np.cross(UP, axis) * offset, axis)
        return replace(self, exit=edge)

    def as_dict(self):
        return dict(name=self.name, box_pos=self.box_pos.tolist(), box_quat=self.box_quat.tolist(),
                    box_size=self.box_size.tolist(), top=self.top, entry=self.entry.as_dict(),
                    exit=self.exit.as_dict(), parts=self.parts)

    def configure_box(self, env_cfg):
        """Install into a fresh Climb58 config before gym.make, including its reset pose.

        Only the box changes. Driving a local reference is separate from the
        original full-clip teacher's motion buffer and observation frame.
        """
        from instinctlab.tasks.shadowing.perceptive.config.g1 import perceptive_parkour_cfg as parkour

        scene = env_cfg.scene
        boxes = {NPZ.name: tuple(tuple(map(float, a)) for a in (self.box_pos, self.box_quat, self.box_size))}
        show = getattr(scene, "reference_box", None) is not None
        scene.vault_box = parkour._box_cfg(boxes, debug_vis=show)
        env_cfg.events.reset_vault_box.params["boxes"] = boxes
        if show:
            offset = tuple(scene.motion_reference.visualizing_robot_offset)
            scene.reference_box = parkour._visual_reference_box_cfg(boxes, offset)


def original_box(motion):
    n = motion.normal
    _, length, thickness = motion.box_size
    center = motion.box_pos + UP * (thickness / 2)
    entry, exit_edge = (Edge(center + d * n, n) for d in (-length / 2, length / 2))
    return Platform("short", motion.box_pos, motion.box_quat, motion.box_size, entry, exit_edge, ("full",))


def build_scenes(motion):
    """Align all entrances. The two solo tasks use the same real 3 m platform."""
    short = original_box(motion)
    pos = short.box_pos + short.entry.forward * ((3. - short.box_size[1]) / 2)
    size = np.array([3., 3., short.box_size[2]])
    square = replace(short, name="straight", box_pos=pos, box_size=size, parts=("up", "down")).with_exit()
    return {
        "short": short,
        "up_only": replace(square, name="up_only", parts=("up",)),
        "down_only": replace(square, name="down_only", parts=("down",)),
        "straight": square,
        "left": replace(square.with_exit("left"), name="left"),
        "right": replace(square.with_exit("right"), name="right"),
    }


def opposite(name):
    """Swap anatomical labels, including e.g. left_foot_top and right_wrist_yaw_link."""
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def mirror_joints(values, names):
    # For Rev10, pitch, elbow and knee axes are Y. Angular coordinates about
    # X (roll) and Z (yaw) change sign under sagittal reflection.
    index = {name: i for i, name in enumerate(names)}
    permutation = [index[opposite(name)] for name in names]
    signs = [-1 if name.endswith(("_roll_joint", "_yaw_joint")) else 1 for name in names]
    return values[..., permutation] * signs


@dataclass(frozen=True)
class Alignment:
    source: Edge
    target: Edge
    mirror: bool = False

    @property
    def matrix(self):
        # Reflection is in the edge frame, never around a global scene axis.
        return self.target.basis @ np.diag([1., -1. if self.mirror else 1., 1.]) @ self.source.basis.T

    def points(self, values):
        return (values - self.source.origin) @ self.matrix.T + self.target.origin

    def vectors(self, values, *, axial=False):
        # Angular velocities are axial vectors, transformed by det(M) M.
        sign = -1 if axial and self.mirror else 1
        return values @ (sign * self.matrix.T)

    def orientations(self, values):
        # R' = M R S with S the local sagittal reflection, so R' is always
        # proper. M S is just a yaw rotation, and S R S negates qx and qz.
        x = self.matrix[:, 0]
        yaw = np.arctan2(x[1], x[0])
        local = values * np.array([1., -1., 1., -1.]) if self.mirror else values
        return quat_mul(rpy_quat([0., 0., yaw]), local)

    def as_dict(self):
        return {"source": self.source.as_dict(), "target": self.target.as_dict(),
                "mirror": self.mirror, "matrix": self.matrix.tolist(),
                "translation": self.points(np.zeros(3)).tolist()}


def alignment(motion, scene, part, mirror=False):
    source = original_box(motion)
    if part == "full" and scene.name != "short":
        raise ValueError("The continuous full clip belongs to the original short box")
    if part == "down":
        return Alignment(source.exit, scene.exit, mirror)
    if part in ("up", "full"):
        return Alignment(source.entry, scene.entry, mirror)
    raise ValueError(f"Unknown segment {part}")


def relocate(motion, scene, part, mirror=False):
    """Map the original trajectory, retaining source indices for all annotations.

    Use WINDOWS[part] for playback. There is deliberately no concatenated
    trajectory across an extended platform. Never transform the platform.
    """
    transform = alignment(motion, scene, part, mirror)
    out = copy(motion)
    out.root_pos = transform.points(motion.root_pos)
    out.root_quat = transform.orientations(motion.root_quat)
    out.root_vel = transform.vectors(motion.root_vel)
    out.root_ang_vel = transform.vectors(motion.root_ang_vel, axial=True)
    if mirror:
        out.joint_pos = mirror_joints(motion.joint_pos, motion.joint_names)
        out.joint_vel = mirror_joints(motion.joint_vel, motion.joint_names)
        # Re-evaluate the actual Rev10 skeleton: the camera and IMU mounts
        # are off-centre, and the two wrist offsets differ by 10 micrometres.
        out.body_pos, out.body_quat = out._forward_kinematics(URDF)
    else:
        out.body_pos = {k: transform.points(v) for k, v in motion.body_pos.items()}
        out.body_quat = {k: transform.orientations(v) for k, v in motion.body_quat.items()}
    out.body_vel = {k: np.gradient(p, 1. / motion.fps, axis=0) for k, p in out.body_pos.items()}
    out.box_pos, out.box_quat, out.box_size = scene.box_pos, scene.box_quat, scene.box_size
    out.normal = scene.entry.forward
    out.front_pos = scene.entry.origin - UP * (scene.box_size[2] / 2)
    out.start_pos, out.end_pos = out.root_pos[0], out.root_pos[-1]
    # Preserve TransitionMotion's old mask semantics, separate from the edges.
    out.entry_s, out.exit_s = (float((v - out.front_pos) @ out.normal) for v in (out.start_pos, out.end_pos))
    return out


def _slerp(a, b, t):
    dot = float(a @ b)
    if dot < 0.:
        b, dot = -b, -dot
    if dot > .9995:
        v = a + t * (b - a)
        return v / np.linalg.norm(v)
    angle = np.arccos(dot)
    return (np.sin((1. - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


def sample_pose(motion, time_s):
    """Sample at an absolute source time in seconds, including the last pose."""
    index = float(np.clip(time_s * motion.fps, 0, motion.num_frames - 1))
    i = int(index)
    j, t = min(i + 1, motion.num_frames - 1), index - i

    def linear(v):
        return (1. - t) * v[i] + t * v[j]

    def rotation(v):
        return _slerp(v[i], v[j], t)

    return dict(root_pos=linear(motion.root_pos), root_quat=rotation(motion.root_quat),
                root_vel=linear(motion.root_vel), root_ang_vel=linear(motion.root_ang_vel),
                joint_pos=linear(motion.joint_pos), joint_vel=linear(motion.joint_vel),
                body_pos={k: linear(v) for k, v in motion.body_pos.items()},
                body_vel={k: linear(v) for k, v in motion.body_vel.items()},
                body_quat={k: rotation(v) for k, v in motion.body_quat.items()})


def reset_segment(scene, env_ids, reference, part, source_frame=None):
    """Initialize a *new* Isaac episode from a relocated reference, e.g. descent alone.

    Never called by the online clock. During a hand-off only the target changes.
    The pelvis trajectory describes the link origin, not its centre of mass.
    """
    lo, hi = WINDOWS[part]
    frame = lo if source_frame is None else source_frame
    if not lo <= frame <= hi:
        raise ValueError(f"Source frame {frame} outside {part} window {lo}..{hi}")
    pose = sample_pose(reference, frame / reference.fps)
    robot = scene["robot"]
    origins = scene.env_origins[env_ids]
    order = [reference.joint_names.index(name) for name in robot.joint_names]
    root = origins.new_tensor(np.concatenate([pose[k] for k in (
        "root_pos", "root_quat", "root_vel", "root_ang_vel"
    )])).repeat(len(env_ids), 1)
    root[:, :3] += origins
    robot.write_root_link_state_to_sim(root, env_ids=env_ids)
    q, dq = (origins.new_tensor(pose[k][order]).repeat(len(env_ids), 1) for k in ("joint_pos", "joint_vel"))
    robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
