"""Offline G1 locomotion preprocessing and device-resident AMP sampling.

Positions are in metres, angles in radians and quaternions in wxyz order.
All formats take the same path from poses to pelvis-origin velocities.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .amp_features import (
    DEFAULT_MOTION_PATH, DISC_FRAME_DIM, ENDPOINT_BODIES, FRAME_DIM, G1_JOINT_ORDER, MOTION_BUNDLE_PATH,
    PALM_OFFSETS, _rotate, amp_frame, training_motion_path,
)


FPS = 50
STRATA = (
    "stand", "slow_forward", "forward", "backward", "side_left", "side_right",
    "pivot_left", "pivot_right", "turn_left", "turn_right", "run",
)
(STAND, SLOW, FORWARD, BACK, LEFT, RIGHT, PIVOT_L, PIVOT_R, TURN_L, TURN_R, RUN) = range(len(STRATA))
# Running is a planar speed proxy. Only the fastest commands can reach it.
TARGET_SHARES = np.array([.15, .10, .15, .10, .08, .08, .04, .04, .10, .10, .06])


def _mul(q, r):
    w = q[..., :1] * r[..., :1] - (q[..., 1:] * r[..., 1:]).sum(axis=-1, keepdims=True)
    xyz = q[..., :1] * r[..., 1:] + r[..., :1] * q[..., 1:] + np.cross(q[..., 1:], r[..., 1:])
    return np.concatenate((w, xyz), axis=-1)


def _local(q, v):
    """Rotate world vectors into the frame of unit quaternions q."""
    xyz = q[..., 1:]
    c = np.cross(xyz, v)
    return v + 2 * (np.cross(xyz, c) - q[..., :1] * c)


def _unit(q):
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(np.abs(norm - 1) < .01):
        raise ValueError("Expected finite unit quaternions (wxyz)")
    return q / norm


@lru_cache(maxsize=1)
def _rev10_urdf():
    urdf = Path(__file__).resolve().parents[2] / (
        "instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf"
    )
    return ET.parse(urdf)


def _joint_limits(joint_names):
    """Return Rev10 hard position limits in the caller's joint order."""
    limits = [_rev10_urdf().find(f"joint[@name='{name}']/limit") for name in joint_names]
    return np.array([[float(limit.get(key)) for limit in limits] for key in ("lower", "upper")])


@lru_cache(maxsize=1)
def _walkandrun_skeleton():
    # WalkandRun omits names. Its MuJoCo traversal matches the revolute
    # joints of the vendored Rev10 URDF. Require geometric proof below.
    joints = _rev10_urdf().findall("joint[@type='revolute']")
    names = [j.attrib["name"] for j in joints]
    links = ["pelvis"] + [j.find("child").attrib["link"] for j in joints]
    parents = [links.index(j.find("parent").attrib["link"]) for j in joints]

    def vectors(element, key):
        return np.array([np.fromstring(j.find(element).attrib[key], sep=" ") for j in joints])

    rpy = vectors("origin", "rpy") * .5
    rest = np.array([1., 0., 0., 0.])
    for axis, angle in zip(np.eye(3), rpy.T):
        rest = _mul(np.column_stack((np.cos(angle), np.sin(angle[:, None]) * axis)), rest)
    return names, parents, vectors("origin", "xyz"), rest, vectors("axis", "xyz")


def _walkandrun(data, joints):
    names, parents, offsets, rest, axes = _walkandrun_skeleton()
    if "joint_names" in data and data["joint_names"].astype(str).tolist() != names:
        raise ValueError("WalkandRun names conflict with the Rev10 traversal")
    pos = data["body_pos_w"].astype(np.float64)
    quat = _unit(data["body_quat_w"].astype(np.float64))
    if pos.shape != (len(joints), 30, 3) or quat.shape != (len(joints), 30, 4):
        raise ValueError("WalkandRun requires pelvis followed by 29 joint bodies")
    parent_q = quat[:, parents]
    relative_pos = _local(parent_q, pos[:, 1:] - pos[:, parents])
    half = joints[..., None] * .5
    expected = _mul(_mul(parent_q, rest), np.concatenate((np.cos(half), axes * np.sin(half)), axis=-1))
    # q and -q describe the same body pose.
    dots = np.abs(np.sum(expected * quat[:, 1:], axis=-1))
    if not (np.all(np.abs(relative_pos - offsets) < 1e-4) and np.all(dots > 1 - 1e-7)):
        raise ValueError("Unnamed WalkandRun data does not match the Rev10 joint/body order")
    return names, pos[:, 0], quat[:, 0]


def _read_clip(path, joint_names):
    with np.load(path, allow_pickle=False) as data:
        if any(key.startswith("obstacle_") for key in data.files):
            raise ValueError("Obstacle motion is not a locomotion reference")
        joints = data["joint_pos"].astype(np.float64)
        if joints.ndim != 2 or len(joints) < 2 or not np.isfinite(joints).all():
            raise ValueError("Expected at least two finite rows of joint_pos")
        if joints.shape[1] == 36:
            kind, fps = "php", data["fps"].item()
            pos, quat, joints = joints[:, :3], joints[:, 3:7], joints[:, 7:]
        elif joints.shape[1] == 29 and "base_pos_w" in data:
            kind, fps = "retargeted", data["framerate"].item()
            pos, quat = data["base_pos_w"].astype(np.float64), data["base_quat_w"].astype(np.float64)
        elif joints.shape[1] == 29 and path.parent.name.casefold() == "walkandrun":
            kind, fps = "walkandrun", data["fps"].item()
            names, pos, quat = _walkandrun(data, joints)
        else:
            raise ValueError("Expected PHP qpos[36], named retargeted data or a WalkandRun directory")
        if kind != "walkandrun":
            names = data["joint_names"].astype(str).tolist()
        if len(names) != 29 or len(set(names)) != 29 or set(names) != set(joint_names):
            raise ValueError("Expected the 29 unique G1 joint names, without missing or duplicate entries")
        joints = joints[:, [names.index(name) for name in joint_names]]
    if pos.shape != (len(joints), 3) or quat.shape != (len(joints), 4) or not np.isfinite(pos).all():
        raise ValueError("Invalid base pose shape or non-finite position")
    if not np.isfinite(fps) or not 1 <= fps <= 1000:
        raise ValueError(f"Invalid frame rate {fps}")
    quat = _unit(quat)
    dots = (quat[1:] * quat[:-1]).sum(axis=1)
    quat[1:] *= np.cumprod(np.where(dots < 0, -1., 1.))[:, None]
    # Detect discontinuities before resampling can hide them. Bounds are
    # generous corruption checks (m/s, rad/s), not tracking targets.
    if (np.linalg.norm(np.diff(pos, axis=0), axis=1).max() * fps > 8
            or np.arccos(np.abs(dots).clip(0, 1)).max() * 2 * fps > 20
            or np.abs(np.diff(joints, axis=0)).max() * fps > 40
            or np.abs(joints).max() > 4):
        raise ValueError("Implausible pose jump or joint units")
    return kind, float(fps), pos, quat, joints


def _resample(fps, pos, quat, joints):
    if fps == FPS:
        return pos, quat, joints
    # Only complete 20 ms intervals, never stretch a clip to its endpoint.
    steps = int(np.floor((len(pos) - 1) * FPS / fps + 1e-9))
    if not steps:
        raise ValueError("Clip shorter than one control interval")
    t = np.arange(steps + 1) * fps / FPS
    i = np.minimum(t.astype(int), len(pos) - 2)
    u = (t - i)[:, None].clip(0, 1)

    def linear(a):
        return (1 - u) * a[i] + u * a[i + 1]

    # Shortest-arc SLERP. sinc keeps the zero-angle limit well defined.
    a, b = quat[i], quat[i + 1]
    theta = np.arccos((a * b).sum(axis=1, keepdims=True).clip(0, 1)) / np.pi
    q = ((1 - u) * np.sinc((1 - u) * theta) * a + u * np.sinc(u * theta) * b) / np.sinc(theta)
    return linear(pos), _unit(q), linear(joints)


def _pairs(pos, quat, joints):
    # Use centred velocities, one-sided at either end of each clip. Quaternion
    # logs give angular velocities in world coordinates before local rotation.
    delta = _mul(quat[1:], quat[:-1] * [1, -1, -1, -1])
    half = np.arccos(delta[:, :1].clip(0, 1))
    omega = 2 * FPS * delta[:, 1:] / np.sinc(half / np.pi)
    angular = np.vstack((omega[0], .5 * (omega[:-1] + omega[1:]), omega[-1]))
    fields = (
        _local(quat, np.gradient(pos, axis=0) * FPS),
        _local(quat, angular),
        _local(quat, np.array([0., 0., -1.])),
        joints,
        np.gradient(joints, axis=0) * FPS,
    )
    frame = amp_frame(*(torch.from_numpy(a.astype(np.float32)) for a in fields))
    return torch.cat((frame[:-1], frame[1:]), dim=1)


def _training_geometry(pos, quat, joints, joint_names):
    """One Rev10 FK pass after resampling gives RSI heights and discriminator endpoints."""
    names, parents, offsets, rest, axes = _walkandrun_skeleton()
    # Conjugating the input to _local rotates a link-local offset into world space.
    conjugate = np.array([1., -1., -1., -1.])
    up = np.array([0., 0., 1.])
    positions, rotations = [pos], [quat]
    bottom = np.full(len(pos), np.inf)
    endpoints = {}
    palms = dict(zip(ENDPOINT_BODIES[:2], PALM_OFFSETS, strict=True))
    for i, name in enumerate(names):
        parent = parents[i]
        positions.append(positions[parent] + _local(rotations[parent] * conjugate, offsets[i]))
        half = joints[:, joint_names.index(name)] * .5
        rotation = np.column_stack((np.cos(half), np.sin(half[:, None]) * axes[i]))
        rotations.append(_mul(_mul(rotations[parent], rest[i]), rotation))
        link = name.removesuffix("_joint") + "_link"
        if link in palms:
            endpoints[link] = positions[-1] + _local(rotations[-1] * conjugate, palms[link])
        elif link in ENDPOINT_BODIES[2:]:
            endpoints[link] = positions[-1]
            spheres = _rev10_urdf().findall(f"link[@name='{link}']/collision")
            if len(spheres) != 4:
                raise ValueError(f"Expected four Rev10 collision spheres on {link}")
            local_up = _local(rotations[-1], up)
            for sphere in spheres:
                center = np.fromstring(sphere.find("origin").attrib["xyz"], sep=" ")
                radius = float(sphere.find("geometry/sphere").attrib["radius"])
                bottom = np.minimum(bottom, positions[-1][:, 2] + local_up @ center - radius)
    if len(endpoints) != len(ENDPOINT_BODIES) or not np.isfinite(bottom).all():
        raise ValueError("Invalid Rev10 endpoint geometry")
    # Remove penetration with a 2 mm margin. Never lower an airborne reference
    # or differentiate this correction into the expert velocities.
    height = pos[:, 2] + np.maximum(0., .002 - bottom)
    local = np.column_stack([_local(quat, endpoints[name] - pos) for name in ENDPOINT_BODIES])
    return np.column_stack((height, quat))[:-1], torch.from_numpy(local.astype(np.float32))


def _speeds(pos, quat):
    """Smooth yaw-frame velocity over 0.82 s for coverage and directional RSI."""
    w, x, y, z = quat.T
    yaw = np.unwrap(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
    mid = .5 * (yaw[1:] + yaw[:-1])
    dx, dy = np.diff(pos[:, :2], axis=0).T * FPS
    speeds = np.column_stack((np.cos(mid) * dx + np.sin(mid) * dy,
                              np.cos(mid) * dy - np.sin(mid) * dx, np.diff(yaw) * FPS))
    cs = np.vstack((np.zeros(3), speeds.cumsum(axis=0)))
    i = np.arange(len(speeds))
    lo, hi = np.maximum(i - 20, 0), np.minimum(i + 21, len(speeds))
    return (cs[hi] - cs[lo]) / (hi - lo)[:, None]


def _strata(velocity):
    """Use identical speed bins for reference pairs and on-device commands."""
    where = torch.where if torch.is_tensor(velocity) else np.where
    x, y, yaw = velocity.T
    speed2 = x*x + y*y
    straight = where(x < 0, BACK, where(x < .5, SLOW, FORWARD))
    straight = where(abs(y) > abs(x), where(y > 0, LEFT, RIGHT), straight)
    straight = where(speed2 < .1**2, STAND, straight)
    turn = where(speed2 < .2**2, where(yaw > 0, PIVOT_L, PIVOT_R), where(yaw > 0, TURN_L, TURN_R))
    return where(speed2 >= 1.5**2, RUN, where(abs(yaw) >= .35, turn, straight))


def _sustained(labels):
    # Do not count transients in a turn as evidence for lateral / pivot
    # commands. Require 0.4 s of consecutive evidence within one clip.
    edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    lengths = np.diff(edges)
    return np.repeat(lengths >= FPS * .4, lengths)


def _histograms(speeds):
    x, y, yaw = speeds.T
    result = {}
    for name, data, edges in (
        ("vx", x, [-.5, -.1, .1, .5, 1., 1.5]),
        ("vy", y, [-.5, -.15, .15, .5]),
        ("yaw_rate", yaw, [-1.5, -.35, .35, 1.5]),
        ("planar_speed", np.hypot(x, y), [.1, .5, 1., 1.5, 2.]),
    ):
        counts = np.histogram(data, bins=[-np.inf, *edges, np.inf])[0]
        result[name] = {"edges": edges, "counts": counts.tolist()}
    return result


class AmpMotionLibrary:
    def __init__(self, pairs, labels, sustained, audit, reset_poses=None, disc_pairs=None, clip_steps=None):
        self.pairs = pairs
        self.audit = audit
        self.reset_poses = reset_poses
        self.disc_pairs = disc_pairs
        if disc_pairs is not None:
            self._clip_steps = torch.tensor(clip_steps, device=pairs.device)
            self._clip_starts = self._clip_steps.cumsum(0) - self._clip_steps
        if reset_poses is not None:
            self._prepare_directional_resets(labels, sustained)
        counts = np.bincount(labels, minlength=len(STRATA))
        supported = np.bincount(labels[sustained], minlength=len(STRATA))
        confidence = np.minimum(supported / (5 * FPS), 1.)
        masses = TARGET_SHARES * confidence
        # Keep natural starts and stops. Never promote brief sideways sway
        # or a pivot-like instant in an arc to an independent skill.
        eligible = sustained | (labels < BACK) | (labels > PIVOT_R)
        if not masses.any():  # Short clips have pairs but zero command coverage.
            masses = counts.astype(float)
            eligible[:] = True
        probs = masses / masses.sum()
        for key, values in (("strata", counts), ("sustained", supported),
                            ("probabilities", probs), ("command_weights", confidence)):
            audit[key] = dict(zip(STRATA, values.tolist()))
        self._confidence = torch.tensor(confidence, dtype=torch.float32, device=pairs.device)
        # A precomputed CDF samples uniformly within each stratum without
        # copying the library or rebuilding weights on each PPO minibatch.
        available = np.bincount(labels[eligible], minlength=len(STRATA))
        cdf = np.cumsum(eligible * probs[labels] / np.maximum(available[labels], 1))
        self._cdf = torch.tensor(cdf / cdf[-1], dtype=torch.float32, device=pairs.device)

    def sample(self, count):
        """Legacy speed-stratified sampling for offline comparisons only."""
        u = torch.rand(count, device=self.pairs.device)
        return self.pairs[torch.searchsorted(self._cdf, u, right=True)]

    def preload_expert(self, count):
        """Sample raw discriminator pairs at continuous phases within individual clips."""
        if self.disc_pairs is None:
            raise RuntimeError("Expert preloading requires the AMP training library")
        if not isinstance(count, int) or count <= 0:
            raise ValueError("Expert preload count must be a positive integer")
        out = self.disc_pairs.new_empty((count, 2, DISC_FRAME_DIM))
        # Bound the temporary GPU gather even for a large preload cache.
        for batch in out.split(32768):
            # Each of the 100 PHP and 17 WalkandRun clips has equal probability.
            clip = torch.randint(len(self._clip_steps), (len(batch),), device=out.device)
            steps = self._clip_steps[clip]
            # TienKung samples max(0, U * duration - control_dt - frame_dt)
            # then maps time / duration * num_frames to a fractional frame index.
            # Here control_dt == frame_dt == 0.02 s. Clip the final interval
            # locally so even a two-frame clip cannot bleed into its neighbour.
            # Keep only these scalar times in double precision, like the
            # reference loader. Long clips amplify float32 phase roundoff.
            duration = steps.double() / FPS
            start = (torch.rand(len(batch), device=out.device, dtype=torch.float64) * duration - 2 / FPS).clamp_min_(0)
            times = torch.stack((start, start + 1 / FPS), dim=1)
            phase = times / duration[:, None] * (steps[:, None] + 1)
            lo = torch.minimum(phase.long(), steps[:, None] - 1)
            alpha = (phase - lo).clamp_max_(1).to(out.dtype).unsqueeze(-1)
            left, right = self.disc_pairs[self._clip_starts[clip, None] + lo].chunk(2, dim=-1)
            torch.lerp(left, right, alpha, out=batch)
        return out.flatten(1)

    def _prepare_directional_resets(self, labels, sustained):
        """Keep sustained segments, filtering out instantaneous stops and reversals."""
        # RSI stores pelvis-local velocities. Compare against the yaw-only command
        # frame even when the pelvis is tilted, before applying the random reset yaw.
        q = self.reset_poses[:, 1:]
        vx, vy, _ = _rotate(q, self.pairs[:, :3]).unbind(-1)
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        c, s = yaw.cos(), yaw.sin()
        dx, dy = c * vx + s * vy, c * vy - s * vx
        self._reset_xy = torch.stack((dx, dy), dim=1)
        self._reset_labels = torch.as_tensor(labels, device=self.pairs.device)
        stable = torch.as_tensor(sustained, device=self.pairs.device)
        self._reset_pools = []
        self.audit["rsi_candidates"] = {}
        for kind, aligned in ((BACK, -dx > dy.abs()), (LEFT, dy > dx.abs()), (RIGHT, -dy > dx.abs())):
            pool = torch.where(stable & (self._reset_labels == kind) & aligned)[0]
            self._reset_pools.append(pool)
            self.audit["rsi_candidates"][STRATA[kind]] = len(pool)

    def sample_reset(self, count, command=None, *, return_directions=False):
        """Match pure backward/side commands. All other starts remain frame-uniform."""
        if self.reset_poses is None:
            raise RuntimeError("RSI requires the AMP training library")
        ids = torch.randint(len(self.pairs), (count,), device=self.pairs.device)
        if command is not None:
            if command.shape != (count, 3):
                raise ValueError("Expected one (vx, vy, yaw) command per RSI start")
            x, y, yaw = command.unbind(-1)
            masks = ((x < 0) & (y == 0), (x == 0) & (y > 0), (x == 0) & (y < 0))
            # Many recorded strides exceed the command limits. Pick the closest
            # of three random candidates without scaling or splicing their poses.
            for pool, mask in zip(self._reset_pools, masks, strict=True):
                if not len(pool):
                    continue  # Uniform fallback for a library without this direction.
                candidates = pool[torch.randint(len(pool), (count, 3), device=ids.device)]
                error = (self._reset_xy[candidates] - command[:, None, :2]).square().sum(-1)
                best = candidates.gather(1, error.argmin(dim=1, keepdim=True)).squeeze(1)
                ids = torch.where(mask & (yaw == 0), best, ids)
        result = self.reset_poses[ids], self.pairs[ids, :FRAME_DIM]
        if return_directions:
            labels = self._reset_labels[ids]
            counts = {STRATA[k]: (labels == k).sum() for k in (BACK, LEFT, RIGHT)}
            return (*result, counts)
        return result

    def command_weights(self, command):
        """Legacy coverage diagnostic. The discriminator is unconditional."""
        weight = self._confidence[_strata(command)]
        x, y, yaw = command.T
        # Rotation alone cannot supply a missing backward or lateral skill.
        # Mixed commands get a weaker prior even if each component exists.
        turning = abs(yaw) >= .35
        side = self._confidence[torch.where(y > 0, LEFT, RIGHT)]
        lateral = (abs(y) > .15) & (abs(y) > .5 * abs(x))
        weight = torch.where(lateral, torch.minimum(weight, side), weight)
        weight = torch.where(x < -.1, torch.minimum(weight, self._confidence[BACK]), weight)
        mixed = turning & (lateral | (x < -.1))
        weight = torch.where(mixed, .25 * weight, weight)
        return torch.where(torch.isfinite(command).all(dim=1), weight, 0.)


def _motion_files(path, *, training_dataset=None):
    bundle = (Path(__file__).resolve().parents[3] / MOTION_BUNDLE_PATH).resolve()
    if training_dataset is not None:
        if ";" in str(path):
            raise ValueError("AMP training expects one bundle root. Choose the source with --amp_dataset.")
        path = training_motion_path(path)
    seen = set()
    for entry in str(path).split(";"):
        if not entry.strip():
            raise ValueError("Empty AMP motion path")
        folder = Path(entry.strip()).expanduser().resolve()
        if training_dataset == "walkandrun":
            # Select before reading files so PHP is neither required nor preloaded.
            files = sorted((folder / "WalkandRun").glob("*.npz"))
            if len(files) != 17:
                raise ValueError(f"Incomplete AMP dataset at {folder}: expected 17 WalkandRun clips.")
        elif training_dataset == "mixed" or folder == bundle or ((folder / "php").is_dir() and (folder / "WalkandRun").is_dir()):
            # Apply the same completeness check to relocated training bundles.
            php = sorted((folder / "php").glob("*_motion.npz"))
            walk = sorted((folder / "WalkandRun").glob("*.npz"))
            if (len(php), len(walk)) != (100, 17):
                raise ValueError(f"Incomplete AMP bundle at {folder}: expected 100 PHP and 17 WalkandRun clips.")
            files = php + walk
        elif folder.is_file():
            files = [folder]
        elif folder.is_dir():
            files = sorted(p for p in folder.glob("*.npz")
                           if folder.name.casefold() == "walkandrun"
                           or p.name.endswith(("_motion.npz", "_retargeted.npz")))
            if folder == bundle / "WalkandRun" and len(files) != 17:
                raise ValueError(f"Incomplete AMP dataset at {folder}: expected 17 WalkandRun clips.")
        else:
            raise FileNotFoundError(f"AMP motion path not found: {folder}")
        if not files:
            raise ValueError(f"No supported locomotion files in {folder}")
        for file in files:
            label = (file.parent.name + "_" + file.stem).lower().replace("_", "").replace("-", "")
            if any(word in label for word in ("climb", "vault", "getup", "standup", "recovery", "step0")):
                raise ValueError(f"Non-locomotion motion: {file}")
            if file in seen:
                raise ValueError(f"Duplicate motion: {file}")
            seen.add(file)
            yield file


def load_amp_motions(path=DEFAULT_MOTION_PATH, joint_names=G1_JOINT_ORDER, device="cpu", *, training=False,
                     amp_dataset="mixed"):
    """Use one selected library for expert preloading and RSI, or audit explicit raw paths."""
    if amp_dataset not in ("mixed", "walkandrun"):
        raise ValueError(f"Unknown AMP dataset: {amp_dataset!r}")
    if not training and amp_dataset != "mixed":
        raise ValueError("Use training=True for dataset selection or pass a raw path for offline audits.")
    if len(joint_names) != 29 or set(joint_names) != set(G1_JOINT_ORDER):
        raise ValueError("Expected a unique permutation of G1 joint names")
    pairs, speeds, labels, sustained, reset_poses, disc_pairs = [], [], [], [], [], []
    formats, rates = Counter(), Counter()
    if training:
        low, high = _joint_limits(joint_names)
        php_clipped_frames = 0
    for file in _motion_files(path, training_dataset=amp_dataset if training else None):
        try:
            kind, fps, pos, quat, joints = _read_clip(file, joint_names)
            if training and kind != file.parent.name.casefold():
                raise ValueError(f"Expected {file.parent.name} data for AMP training, found {kind}")
            pos, quat, joints = _resample(fps, pos, quat, joints)
            if training and kind == "php":
                # Some PHP ankle poses exceed Rev10 limits. Project only the in-memory
                # reference before differentiating and computing both RSI and D geometry.
                projected = np.clip(joints, low, high)
                php_clipped_frames += int(np.any(projected != joints, axis=1).sum())
                joints = projected
            pairs.append(_pairs(pos, quat, joints))
            if training:
                poses, points = _training_geometry(pos, quat, joints, joint_names)
                reset_poses.append(poses)
                # Reuse the exact q and qdot used by RSI. Pair within a clip
                # before concatenating to exclude artificial motion boundaries.
                q_qd = pairs[-1].view(-1, 2, FRAME_DIM)[..., 9:]
                if tuple(joint_names) != G1_JOINT_ORDER:
                    order = [joint_names.index(name) for name in G1_JOINT_ORDER]
                    q_qd = q_qd.view(-1, 2, 2, 29)[..., order].flatten(2)
                points = torch.stack((points[:-1], points[1:]), dim=1)
                disc_pairs.append(torch.cat((q_qd, points), dim=-1).flatten(1))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
        formats[kind] += 1
        rates[f"{fps:g}"] += 1
        speeds.append(_speeds(pos, quat))
        labels.append(_strata(speeds[-1]))
        sustained.append(_sustained(labels[-1]))
    data = torch.cat(pairs).to(device)
    audit = {
        "clips": len(pairs), "frames": len(data) + len(pairs), "pairs": len(data),
        "duration_s": len(data) / FPS, "formats": dict(formats), "source_fps": dict(rates),
        "histograms": _histograms(np.concatenate(speeds)),
    }
    if training:
        audit["amp_dataset"] = amp_dataset
        if "php" in formats:
            audit["php_clipped_frames"] = php_clipped_frames
    poses = data.new_tensor(np.concatenate(reset_poses)) if reset_poses else None
    expert = torch.cat(disc_pairs).to(device) if disc_pairs else None
    return AmpMotionLibrary(data, np.concatenate(labels), np.concatenate(sustained), audit,
                            poses, expert, [len(clip) for clip in pairs])
