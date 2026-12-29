"""Offline, support-constrained retargeting of the original UP trajectory.

No simulation dependencies. All displacements are computed in the same world frame
as mirror_motion._segment; the active platform has its own top at each node.
"""

from copy import copy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ..amp_features import G1_JOINT_ORDER as JOINTS
from .geometry import NEAR, SIDES, _shapes, frame_intervals
from .mirror_motion import CONTROL_HZ, _segment
from .reference import NPZ, URDF, UP, build_scenes, conjugate, load_motion, quat_mul, quat_rotate
from .support_height import support_events

# The vault reference manager's 18 tracked links, including all wrist axes.
LINKS = ("pelvis", "torso_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
         "left_elbow_link", "right_elbow_link",
         "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
         "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
         "left_hip_roll_link", "right_hip_roll_link", "left_knee_link", "right_knee_link",
         "left_ankle_roll_link", "right_ankle_roll_link")
LANDMARKS = tuple(f"{side}_{part}_link" for part in ("ankle_roll", "wrist_yaw", "knee") for side in SIDES)


@dataclass(frozen=True)
class SolverConfig:
    # Soft residual scales. Derivative scales refer to correction per control tick.
    contact_m: float = .003
    clearance_m: float = .0012
    free_m: float = .08
    root_m: float = .04
    joint_rad: float = .25
    root_step_m: float = .008
    joint_step_rad: float = .045
    root_accel_m: float = .004
    joint_accel_rad: float = .022
    slip_m: float = .004
    blend_s: float = .08
    iterations: int = 12
    damping: float = .5


def _weights(indices, frames, fade):
    """Bridge short annotation holes, then smoothly fade outside the contact interval."""
    weight = np.zeros_like(frames)
    for span in np.split(indices, np.flatnonzero(np.diff(indices) > 7) + 1):
        if span.size:
            u = np.clip(1. - np.maximum(span[0] - frames, frames - span[-1]) / fade, 0., 1.)
            weight = np.maximum(weight, u*u*(3. - 2.*u))
    return weight


def _body_data(base, quat, q, positions, rotations, seconds):
    """Differentiate only after solving the whole window, exactly as in _segment."""
    def velocity(x):
        return np.gradient(x, seconds, axis=0)

    def omega(x):
        return 2 * quat_mul(velocity(x), conjugate(x))[..., 1:]

    p = np.stack([positions[k] for k in LINKS], axis=1)
    r = np.stack([rotations[k] for k in LINKS], axis=1)
    inv = conjugate(quat[:, None])
    pb = quat_rotate(inv, p - base[:, None])
    rb = quat_mul(inv, r)
    return dict(joint_pos=q, joint_vel=velocity(q), base_pos_w=base, base_quat_w=quat,
                base_lin_vel_w=velocity(base), base_ang_vel_w=omega(quat),
                link_pos_b=pb, link_quat_b=rb, link_lin_vel_b=velocity(pb), link_ang_vel_b=omega(rb),
                link_pos_w=p, link_quat_w=r, link_lin_vel_w=velocity(p), link_ang_vel_w=omega(r))


class Skeleton:
    """Analytic point Jacobians using the repository's Rev10 URDF forward kinematics."""

    def __init__(self, motion):
        self.ref = copy(motion)
        self.ref.joint_names = JOINTS
        joints = {j.get("name"): j for j in ET.parse(URDF).findall("joint")}
        parents = {j.find("child").get("link"): (n, j.find("parent").get("link")) for n, j in joints.items()}
        self.children = [joints[k].find("child").get("link") for k in JOINTS]
        self.axes = np.stack([np.fromstring(joints[k].find("axis").get("xyz"), sep=" ") for k in JOINTS])
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.limits = np.array([[float(joints[k].find("limit").get(a)) for k in JOINTS]
                                for a in ("lower", "upper")])
        self.mask = {}
        for link in motion.body_pos:
            mask = self.mask[link] = np.zeros(len(JOINTS), bool)
            while link in parents:
                name, link = parents[link]
                if name in JOINTS:
                    mask[JOINTS.index(name)] = True

    def fk(self, base, quat, q):
        self.ref.root_pos, self.ref.root_quat, self.ref.joint_pos = base, quat, q
        return self.ref._forward_kinematics(URDF)

    def jacobian(self, p, r, links, points):
        # Revolute axis crossed with the lever from the joint to each world point.
        origins = np.stack([p[k] for k in self.children], axis=1)
        axes = quat_rotate(np.stack([r[k] for k in self.children], axis=1), self.axes)
        dq = np.cross(axes[:, None], points[:, :, None] - origins[:, None])
        dq *= np.stack([self.mask[k] for k in links])[None, :, :, None]
        dr = np.broadcast_to(np.eye(3), (*points.shape, 3))
        return np.concatenate((dr, dq.swapaxes(-1, -2)), axis=-1)


def _surface_gap(points, h0, dh, radius):
    """Conservative signed clearance to a finite 3 x 3 platform and the floor.

    Coordinates are relative to the original entry rim. The buried box bottom
    is inside the ground and has no contact surface.
    """
    x, y, z = np.moveaxis(points, -1, 0)
    side = np.maximum(np.abs(x - 1.5), np.abs(y)) - 1.5
    return np.minimum(z + h0, np.maximum(side, z - dh)) - radius


class Contacts:
    """Keep the demonstrated contact offsets. Near a toe-off only the low spheres matter."""

    def __init__(self, p, r, edge, events, frames, fade):
        self.edge = edge
        h0 = edge.origin[2]
        self.links, self.samples, self.radii, self.rest = [], [], [], []
        contacts, weights, local = [], [], []
        self.shapes = []
        idx = np.arange(len(frames))
        for shape in _shapes():
            k = shape.link
            if shape.length:
                continue  # small shoulder cylinders, well above the platform
            vertices = shape.xyz[None] if shape.vertices is None else (
                shape.xyz + quat_rotate(shape.quat, shape.vertices))
            self.shapes.append((k, vertices, shape.radius))
            axes = quat_rotate(r[k][:, None], np.eye(3)) @ edge.basis
            pts = edge.local(p[k])[:, None] + vertices @ axes
            gap = _surface_gap(pts, h0, 0., shape.radius)
            if gap.min() > .16:
                continue
            # Fixed contact candidates cover the closest vertices to ground,
            # front wall, rim and top across the entire height range. The audit
            # below evaluates the complete meshes again on the solved trajectory.
            ids = [pts[..., 2].argmin(1)]
            for dh in (-.12, -.08, -.04, 0., .04, .08, .12):
                ids.append(_surface_gap(pts, h0, dh, shape.radius).argmin(1))
            self.links.append(k)
            self.radii.append(shape.radius)
            self.samples.append(vertices[np.stack(ids, 1)])
            self.rest.append(gap.min(1))
            if k not in LANDMARKS:
                continue
            side, part = k.split("_")[:2]
            if part == "ankle":
                part = "foot"
            w = _weights(events[f"{side}_{part}_top"], frames, fade)
            x, y, z = np.moveaxis(pts, -1, 0)
            if part == "foot":
                # A foot has four independent rolling contact candidates.
                ground = _weights(events[f"{side}_foot_ground"], frames, fade)
                distance = np.minimum(np.abs(z[:, 0] - shape.radius), np.abs(z[:, 0] + h0 - shape.radius))
                w = np.maximum(w, ground) * np.clip(2. - distance / NEAR, 0., 1.)
                anchor = ids[0]
            else:
                # Surface point, not the wrist/knee joint origin. Keep the
                # original vertical clearance and horizontal distance to the rim.
                inside = (x >= 0.) & (x <= 3.) & (np.abs(y) <= 1.5)
                anchor = np.where(inside, z, np.inf).argmin(1)
                anchor = np.where(inside.any(1), anchor, ids[4])
            contacts.append(k)
            weights.append(w)
            local.append(vertices[anchor])

        self.contacts = contacts
        self.weights = np.stack(weights, 1)
        self.local = np.stack(local, 1)
        self.samples = np.stack(self.samples, 1)
        self.radii = np.array(self.radii)
        self.rest = np.stack(self.rest, 1)
        self.idx = idx

    def anchors(self, p, r):
        return np.stack([p[k] for k in self.contacts], 1) + quat_rotate(
            np.stack([r[k] for k in self.contacts], 1), self.local)

    def closest(self, p, r, dh):
        # Use one barrier per collision primitive. Preserve swing clearance
        # up to 1 cm, without forcing the source's existing penetrations deeper.
        points = np.stack([p[k] for k in self.links], 1)[:, :, None] + quat_rotate(
            np.stack([r[k] for k in self.links], 1)[:, :, None], self.samples)
        local = self.edge.local(points)
        gaps = _surface_gap(local, self.edge.origin[2], dh, self.radii[:, None])
        w = gaps.argmin(-1)
        take = (self.idx[:, None], np.arange(len(self.links)), w)
        x, y, z = np.moveaxis(local[take], -1, 0)
        faces = np.stack((-x, x-3., -y-1.5, y-1.5, z-dh), -1)
        normal = faces.argmax(-1)
        normal[z + self.edge.origin[2] < faces.max(-1)] = 4
        axes = self.edge.basis.T
        vectors = np.stack((-axes[0], axes[0], -axes[1], axes[1], axes[2]))
        margin = np.where(self.rest > 0., .5 * np.minimum(self.rest, NEAR), self.rest)
        return points[take], np.minimum(gaps[take] - margin, 0.), vectors[normal]

    def clearance(self, p, r, dh, refine=False):
        values = {}
        worst = []
        for k, vertices, radius in self.shapes:
            axes = quat_rotate(r[k][:, None], np.eye(3)) @ self.edge.basis
            pts = self.edge.local(p[k])[:, None] + vertices @ axes
            signed = _surface_gap(pts, self.edge.origin[2], dh, radius)
            gap = signed.min(1)
            if refine and k in self.links:
                worst.append(vertices[signed.argmin(1)])
            values[k] = np.minimum(values.get(k, np.inf), gap)
        if refine:
            self.samples = np.concatenate((self.samples, np.stack(worst, 1)[:, :, None]), axis=2)
        return np.stack(list(values.values()), 1)


def _normal(jac, err):
    jt = jac.swapaxes(-1, -2)
    return jt @ jac, (jt @ err[..., None])[..., 0]


class Retargeter:
    """Block-banded Gauss–Newton solve of all mixed-support ticks together."""

    def __init__(self, cfg=SolverConfig()):
        self.cfg = cfg
        motion = load_motion()
        self.fps = motion.fps
        scenes = build_scenes(motion)
        support = support_events(motion, scenes["short"])
        self.frames, self.raw, offsets, mixed = _segment(
            motion, scenes["straight"], "up", False, JOINTS, LINKS, support)
        self.seconds = self.frames / self.fps
        self.edge = scenes["straight"].entry
        self.h0 = scenes["short"].top
        self.heights = np.sort(np.r_[np.arange(47, 67) / 100., self.h0])
        self.base, self.quat, self.q = (self.raw[k] for k in ("base_pos_w", "base_quat_w", "joint_pos"))
        self.slope = offsets["base_pos_w"]
        self.active = a = np.flatnonzero(mixed > 0)
        self.skeleton = Skeleton(motion)
        p, r = self.skeleton.fk(self.base[a], self.quat[a], self.q[a])
        self.contact = c = Contacts(p, r, self.edge, support[0], self.frames[a], cfg.blend_s * self.fps)
        self.goal0 = np.concatenate((c.anchors(p, r), np.stack([p[k] for k in LANDMARKS], 1)), 1)
        self.goal_dh = offsets["link_pos_w"][a][:, [LINKS.index(k) for k in (*c.contacts, *LANDMARKS)]]
        self.reference_gap = c.clearance(p, r, 0.)
        self.n = len(a)
        self.prior = np.r_[np.full(3, cfg.root_m), np.full(len(JOINTS), cfg.joint_rad)]
        self.limits = self.skeleton.limits[:, None, :] - self.q[a]
        self.weight = np.concatenate((c.weights / cfg.contact_m,
                                      np.full((self.n, len(LANDMARKS)), 1./cfg.free_m)), 1)
        self.slip = np.minimum(c.weights[1:], c.weights[:-1]) / cfg.slip_m

        # Pad the correction on both sides by zero to join the unmodified
        # ground poses and the rigidly translated on-platform poses smoothly.
        pad = np.pad(np.eye(self.n), ((2, 2), (0, 0)))
        self.reg = np.broadcast_to(1. / self.prior**2, (self.n, 32)).copy()
        self.first = np.zeros((self.n - 1, 32))
        self.second = np.zeros((self.n - 2, 32))
        for order, root, joint in ((1, cfg.root_step_m, cfg.joint_step_rad),
                                   (2, cfg.root_accel_m, cfg.joint_accel_rad)):
            d = np.diff(pad, n=order, axis=0)
            h = d.T @ d
            scale = 1./np.r_[np.full(3, root), np.full(len(JOINTS), joint)]**2
            for target, offset in ((self.reg, 0), (self.first, 1), (self.second, 2)):
                target += np.diag(h, offset)[:, None] * scale

    def _system(self, delta, dh):
        a, c = self.active, self.contact
        p, r = self.skeleton.fk(self.base[a] + self.slope[a]*dh + delta[:, :3], self.quat[a],
                                self.q[a] + delta[:, 3:])
        barrier, error, normal = c.closest(p, r, dh)
        points = np.concatenate((c.anchors(p, r), np.stack([p[k] for k in LANDMARKS], 1)), 1)
        diff = points - self.goal0 - self.goal_dh * dh
        jac = self.skeleton.jacobian(p, r, [*c.contacts, *LANDMARKS, *c.links],
                                     np.concatenate((points, barrier), axis=1))
        jb = np.einsum("nmj,nmjk->nmk", normal, jac[:, points.shape[1]:])
        jb *= (error < 0.)[:, :, None] / self.cfg.clearance_m
        j = jac[:, :points.shape[1]]
        all_j = np.concatenate(((j * self.weight[..., None, None]).reshape(self.n, -1, 32), jb), 1)
        residual = np.concatenate(((diff * self.weight[..., None]).reshape(self.n, -1),
                                   error / self.cfg.clearance_m), 1)
        h, g = _normal(all_j, residual)

        # Penalize changes in contact errors, preserving the demonstrated
        # roll and lift rather than freezing a moving joint in world space.
        count = len(c.contacts)
        e = (np.diff(diff[:, :count], axis=0) * self.slip[..., None]).reshape(self.n-1, -1)
        left = (-j[:-1, :count] * self.slip[..., None, None]).reshape(self.n-1, -1, 32)
        right = (j[1:, :count] * self.slip[..., None, None]).reshape(self.n-1, -1, 32)
        hl, gl = _normal(left, e)
        hr, gr = _normal(right, e)
        h[:-1] += hl
        h[1:] += hr
        g[:-1] += gl
        g[1:] += gr
        off = right.swapaxes(-1, -2) @ left
        idx = np.arange(32)
        h[:, idx, idx] += self.reg
        off[:, idx, idx] += self.first
        g += self.reg * delta
        for step, weights in ((1, self.first), (2, self.second)):
            g[step:] += delta[:-step] * weights
            g[:-step] += delta[step:] * weights
        return h, off, -g

    def _solve(self, h, off, rhs, delta):
        # Frame blocks are dense only on the diagonal and its first
        # neighbour. The acceleration penalty adds one more diagonal at +64.
        from scipy.linalg import solveh_banded
        from scipy.linalg.blas import dsbmv

        band = np.zeros((65, rhs.size))
        index = 32 * np.arange(self.n)[:, None]
        row, col = np.tril_indices(32)
        band[row-col, index+col] = h[:, row, col]
        row, col = np.indices((32, 32)).reshape(2, -1)
        band[32+row-col, index[:-1]+col] = off[:, row, col]
        band[64, :-64] = self.second.ravel()
        # Re-solve with saturated angles pinned. Clipping only afterwards
        # would leave the arms chasing an unattainable waist pitch at low H.
        lo, hi = self.limits - delta[:, 3:]
        pinned = np.zeros_like(delta[:, 3:], bool)
        fixed = np.zeros_like(delta)
        original = band[0].copy()
        reg = np.zeros_like(delta)
        for _ in range(8):
            reg[:, 3:] = 1.e10 * pinned
            band[0] = original + reg.ravel()
            step = solveh_banded(band, (rhs + reg * fixed).ravel(), lower=True).reshape(rhs.shape)
            band[0] = original
            trial = step[:, 3:]
            clamp = ((trial < lo) | (trial > hi)) & ~pinned
            # Check KKT signs after solving with the other limits pinned.
            # Adjacent poses can release each other through the temporal cost.
            grad = dsbmv(64, 1., band, step.ravel(), lower=1).reshape(rhs.shape) - rhs
            release = pinned & np.where(fixed[:, 3:] == lo, grad[:, 3:] < -1.e-6, grad[:, 3:] > 1.e-6)
            if not (clamp.any() or release.any()):
                break
            pinned = (pinned | clamp) & ~release
            fixed[:, 3:][clamp] = np.clip(trial, lo, hi)[clamp]
        return step

    def solve(self, dh, previous):
        delta = previous.copy()
        samples = self.contact.samples
        for it in range(self.cfg.iterations):
            if it in (self.cfg.iterations // 3, 2*self.cfg.iterations // 3):
                # A rolling shin or hip can expose new mesh vertices to the rim.
                # Refresh active points as the shape changes.
                a = self.active
                p, r = self.skeleton.fk(self.base[a] + self.slope[a]*dh + delta[:, :3],
                                        self.quat[a], self.q[a] + delta[:, 3:])
                self.contact.clearance(p, r, dh, refine=True)
            h, off, rhs = self._system(delta, dh)
            step = self._solve(h, off, rhs, delta)
            delta += self.cfg.damping * step
            delta[:, 3:] = np.clip(delta[:, 3:], *self.limits)
            if np.abs(step).max() < 1.e-5:
                break
        self.contact.samples = samples
        bad = ~np.isfinite(delta).all(1) | (np.abs(delta[:, :3]).max(1) > .20)
        if bad.any():
            raise ValueError(f"Invalid solution H={self.h0+dh}, source frames {self.frames[self.active[bad]]}")
        return delta

    def reconstruct(self, dh, delta):
        base = self.base + dh*self.slope
        q = self.q.copy()
        base[self.active] += delta[:, :3]
        q[self.active] += delta[:, 3:]
        p, r = self.skeleton.fk(base, self.quat, q)
        return _body_data(base, self.quat, q, p, r, self.seconds), p, r

    def audit(self, dh, delta, p, r):
        a, c = self.active, self.contact
        pos, rot = ({k: val[a] for k, val in src.items()} for src in (p, r))
        n = len(c.contacts)
        residual = c.anchors(pos, rot) - self.goal0[:, :n] - self.goal_dh[:, :n]*dh
        active = c.weights > .99
        gaps = c.clearance(pos, rot, dh)
        before = np.maximum(-self.reference_gap, 0.)
        after = np.maximum(-gaps, 0.)
        err = np.linalg.norm(residual, axis=-1)
        slip = np.linalg.norm(np.diff(residual[..., :2], axis=0), axis=-1)
        tick, = np.flatnonzero(self.frames == 114)
        right = ["right_knee_link", "right_ankle_roll_link"]
        linear = self.goal0 + dh*self.goal_dh
        j = np.searchsorted(a, tick)
        knee, ankle = [linear[j, n+LANDMARKS.index(k)] for k in right]
        diag = dict(source_frame=114, index=int(tick),
                    linear_knee_ankle_m=float(np.linalg.norm(knee-ankle)),
                    fk_knee_ankle_m=float(np.linalg.norm(p[right[0]][tick]-p[right[1]][tick])))
        for label, link in (("left_wrist", "left_wrist_yaw_link"), ("left_foot", "left_ankle_roll_link"),
                            ("right_knee", "right_knee_link")):
            mask = (np.array(c.contacts) == link) & active[j]
            diag[label + "_error_mm"] = float(1000*err[j, mask].max())
        change = np.pad(delta, ((1, 1), (0, 0)))
        return dict(height_m=self.h0 + dh, contact_max_mm=1000*err[active].max(),
                    contact_rms_mm=1000*np.sqrt(np.mean(err[active]**2)),
                    slip_change_peak_mm_per_step=1000*slip[active[1:] & active[:-1]].max(),
                    original_penetration_mm=1000*before.max(), penetration_mm=1000*after.max(),
                    extra_penetration_mm=1000*np.maximum(after-before, 0.).max(),
                    max_dq_rad=np.abs(delta[:, 3:]).max(),
                    peak_dq_step_rad=np.abs(np.diff(change[:, 3:], axis=0)).max(),
                    peak_droot_step_mm=1000*np.linalg.norm(np.diff(change[:, :3], axis=0), axis=-1).max(),
                    frame114=diag)


def _interpolation(solver, bank):
    """Measure runtime interpolation against FK of interpolated root and q."""
    heights = solver.heights
    ids = [LINKS.index(k) for k in LANDMARKS]
    tests = np.r_[.5*(heights[1:] + heights[:-1]), .623]
    rows = []
    for h in tests:
        i = heights.searchsorted(h) - 1
        u = (h-heights[i])/(heights[i+1]-heights[i])

        def mix(key):
            lo, hi = bank[key][i:i+2].astype(float)
            return lo + u*(hi-lo)

        p, _ = solver.skeleton.fk(mix("base_pos_w"), solver.quat, mix("joint_pos"))
        points = np.stack([p[k] for k in LANDMARKS], axis=1)
        error = np.linalg.norm(points - mix("link_pos_w")[:, ids], axis=-1)
        rows.append(dict(height_m=h, max_mm=1000*error.max()))
    return rows


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def generate(path, cfg=SolverConfig()):
    """Write only a complete bank. H0 bypasses the optimizer and all re-encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rt = Retargeter(cfg)
    node = int(rt.heights.searchsorted(rt.h0))
    bank = {k: np.empty((len(rt.heights), *v.shape), np.float32) for k, v in rt.raw.items()}
    reports = []
    failed = path.with_suffix(".failed.json")
    for indices in (range(node, -1, -1), range(node + 1, len(rt.heights))):
        delta = np.zeros((rt.n, 32))
        for i in indices:
            dh = rt.heights[i] - rt.h0
            try:
                if dh:
                    delta = rt.solve(dh, delta)
                data, p, r = rt.reconstruct(dh, delta)
                if not dh:
                    data = rt.raw
                for k in bank:
                    bank[k][i] = data[k]
                bad = ~np.isfinite(np.column_stack([arr[i].reshape(len(rt.frames), -1)
                                                     for arr in bank.values()])).all(1)
                if bad.any():
                    raise ValueError(f"Non-finite output at source frames {rt.frames[bad]}")
                report = rt.audit(dh, delta, p, r)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failure = dict(height_m=rt.heights[i], source_frames=rt.frames[rt.active].tolist(), error=str(exc))
                failed.write_text(json.dumps(failure, indent=2), encoding="utf-8")
                raise RuntimeError(f"IK failed at {rt.heights[i]} m. See {failed}") from exc
            reports.append(report)
            print(f"H={rt.heights[i]:.6f} m   support RMS {report['contact_rms_mm']:.3f} mm   "
                  f"additional penetration {report['extra_penetration_mm']:.3f} mm", flush=True)

    midpoints = _interpolation(rt, bank)
    worst = max(row["max_mm"] for row in midpoints)
    if worst > 2.:
        raise ValueError(f"Interpolation error exceeds 2 mm ({worst:.3f} mm). Refine the bank.")
    h0_error = max(float(np.max(np.abs(v[node] - rt.raw[k].astype(np.float32)))) for k, v in bank.items())
    metadata = dict(version=1, npz_sha256=_digest(NPZ), urdf_sha256=_digest(URDF),
                    joint_names=JOINTS, link_names=LINKS, control_hz=CONTROL_HZ, source_fps=rt.fps,
                    source_frame=rt.frames.tolist(), heights=rt.heights.tolist(), h0=rt.h0,
                    frame="Mirror UP world / WXYZ / each edge_origin includes the node height",
                    solver=asdict(cfg), mixed_indices=rt.active.tolist(), h0_max_error=h0_error,
                    interpolation=midpoints, interpolation_max_mm=worst, failures=[],
                    diagnostics=sorted(reports, key=lambda row: row["height_m"]))
    edge_origin = np.tile(rt.edge.origin, (len(rt.heights), 1))
    edge_origin[:, 2] = rt.heights
    np.savez(path, version=1, heights=rt.heights, h0=rt.h0, source_frame=rt.frames.astype(np.float32),
             joint_names=JOINTS, link_names=LINKS, edge_origin=edge_origin.astype(np.float32),
             edge_basis=rt.edge.basis.astype(np.float32), solved=np.ones(bank["joint_pos"].shape[:2], bool),
             npz_sha256=metadata["npz_sha256"], urdf_sha256=metadata["urdf_sha256"], **bank)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return metadata
