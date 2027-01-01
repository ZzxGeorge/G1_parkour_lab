"""Step35 source-frame trajectories and offline, support-aware G1 retargeting."""

from pathlib import Path

import numpy as np

from .geometry import SIDES, _shapes
from .reference import Alignment, TransitionMotion, URDF, mirror_joints, original_box, quat_rotate
from .v33b_ik import JOINTS, LINKS, Skeleton, _body_data, _normal


DIRECTORY = Path(__file__).resolve().parents[4] / "data/composable_parkour/step35"
CACHE_PATH = DIRECTORY / "step35_ik.npz"
WINDOWS = {"up": (670, 777), "down": (740, 841)}  # half-open BIN indices, including derivative context
NODES = np.array([-.04, -.02, 0., .02, .04])
FPS = 60.


def raw_path(part, directory=DIRECTORY):
    return Path(directory) / f"step35_{part}_retargeted.npz"


def load_raw(part, directory=DIRECTORY):
    """Expose the original clip for inspection, preserving the source world frame."""
    motion = TransitionMotion(raw_path(part, directory), URDF, start_fraction=0.)
    with np.load(motion.path) as raw:
        motion.source_frame = raw["source_frame"]
        motion.contact_states = raw["contact_states"]
    return motion


def load_step35_reference(part, mirror, joints, links, cache_path=CACHE_PATH):
    """Return source frames, [height, frame, ...] channels, nominal edge and L/R contacts.

    Base and world link channels include the complete height change. Speed scaling
    belongs to the reference clock, not this 60 Hz cache reconstruction.
    """
    cache_path = Path(cache_path)
    ref = load_raw(part, cache_path.parent)
    scene = original_box(ref)
    edge = scene.entry if part == "up" else scene.exit
    with np.load(cache_path) as cache:
        frames = cache["source_frame"]
        q, pos, quat = (cache[key].astype(float) for key in ("joint_pos", "base_pos_w", "base_quat_w"))
        names, contacts = cache["joint_names"].tolist(), cache["contact_states"]
    if mirror:
        align = Alignment(edge, edge, True)
        pos, quat = align.points(pos), align.orientations(quat)
        q = mirror_joints(q, names)
        contacts = contacts[:, ::-1].copy()
    # Differentiate before slicing so both directions use identical targets at 765..776.
    begin, stop = WINDOWS[part]
    keep = (frames >= begin) & (frames < stop)
    ref.joint_names = names
    order = [names.index(j) for j in joints]
    link_order = [LINKS.index(k) for k in links]
    rows = []
    for root, rotation, angles in zip(pos, quat, q, strict=True):
        ref.root_pos, ref.root_quat, ref.joint_pos = root, rotation, angles
        p, r = ref._forward_kinematics(URDF)
        row = _body_data(root, rotation, angles[:, order], p, r, frames / FPS)
        rows.append({k: v[keep][:, link_order] if k.startswith("link_") else v[keep] for k, v in row.items()})
    data = {k: np.stack([row[k] for row in rows]).astype(np.float32) for k in rows[0]}
    return frames[keep], data, edge, contacts[keep]


def _ramp(frames, start, end):
    u = np.clip((frames - start) / (end - start), 0., 1.)
    return u*u*(3. - 2.*u)


class Step35IK:
    """Jointly solve pelvis Z and the 12 leg angles across the complete source window.

    Rev10 Jacobians come from the Stage 3B solver. The objective here only uses
    the eight foot spheres. Feet may roll, leave the surface and switch support.
    """

    def __init__(self, directory=DIRECTORY):
        up, down = (load_raw(part, directory) for part in WINDOWS)
        self.scene = original_box(up)
        self.h0 = self.scene.top
        self.length = self.scene.box_size[1]
        self.skeleton = Skeleton(up)
        self.frames = np.arange(WINDOWS["up"][0], WINDOWS["down"][1], dtype=np.int32)
        extra = down.source_frame > up.source_frame[-1]

        def join(key):
            return np.concatenate([getattr(up, key), getattr(down, key)[extra]])

        self.contacts = join("contact_states")
        self.base = join("root_pos")
        self.quat = join("root_quat")
        # Each NPZ starts a fresh quaternion sign sequence. Ensure shortest-arc differences across the join.
        sign = np.where((self.quat[1:] * self.quat[:-1]).sum(-1) < 0, -1., 1.)
        self.quat[1:] *= np.cumprod(sign)[:, None]
        self.q = join("joint_pos")[:, [up.joint_names.index(j) for j in JOINTS]]
        self.legs = np.array([i for i, k in enumerate(JOINTS) if any(s in k for s in ("hip_", "knee_", "ankle_"))])
        shapes = [s for side in SIDES for s in _shapes() if s.link == f"{side}_ankle_roll_link"]
        self.links = [s.link for s in shapes]
        self.offsets = np.stack([s.xyz for s in shapes])
        self.radius = np.array([s.radius for s in shapes]).reshape(2, 4)
        self.source = self.feet(self.base, self.q)
        self._support_phases()

    def feet(self, base, q, jacobian=False, quat=None):
        p, r = self.skeleton.fk(base, self.quat if quat is None else quat, q)
        points = np.stack([p[k] for k in self.links], 1) + quat_rotate(
            np.stack([r[k] for k in self.links], 1), self.offsets)
        feet = points.reshape(-1, 2, 4, 3)
        if not jacobian:
            return feet
        jac = self.skeleton.jacobian(p, r, self.links, points)
        return feet, jac[..., np.r_[2, self.legs + 3]].reshape(-1, 2, 4, 3, 13)

    def gaps(self, feet, dh, scene="both", frames=None):
        """Projected support plane, signed floor/top gap, and separate wall clearance.

        Use the union of extended surfaces when solving the shared trajectory.
        During the overlap a toe can clear the original exit and still need to
        clear the extended UP platform. Ground beyond the exit remains valid on DOWN.
        """
        x, y, z = np.moveaxis(self.scene.entry.local(feet), -1, 0)
        if scene == "original":
            xmin, xmax, width = 0., self.length, self.scene.box_size[0]
        else:
            frames = self.frames if frames is None else frames
            up = frames[:, None, None] <= WINDOWS["up"][1] - 1 if scene == "both" else scene == "up"
            down = frames[:, None, None] >= WINDOWS["down"][0] if scene == "both" else scene == "down"
            xmin = np.where(down, self.length - 3., 0.)
            xmax = np.where(up, 3., self.length)
            width = 3.
        dx, dy = np.maximum(xmin - x, x - xmax), np.abs(y) - width / 2
        inside = (dx <= 0.) & (dy <= 0.)
        gap = np.where(inside, z - dh, z + self.h0) - self.radius
        wall = np.where((z <= dh) & (z >= -self.h0) & ~inside,
                        np.hypot(np.maximum(dx, 0.), np.maximum(dy, 0.)) - self.radius, np.inf)
        return inside, gap, wall

    def _support_phases(self):
        # Transition on the swing before entering and after leaving the rim,
        # keeping each loaded foot at exactly its own plane's height offset.
        f = self.frames
        inside = self.gaps(self.source, 0.)[0].any(2)
        self.foot_alpha = np.zeros_like(self.contacts, dtype=float)
        top = inside & self.contacts
        for side in range(2):
            first, last = f[top[:, side]][[0, -1]]
            ground = f[self.contacts[:, side] & ~inside[:, side]]
            enter, leave = f[inside[:, side]][[0, -1]]
            rise = _ramp(f, ground[ground < first][-1], enter)
            fall = _ramp(f, leave, ground[ground > last][0])
            self.foot_alpha[:, side] = rise - fall
        first, last = f[top.any(axis=1)][[0, -1]]
        ground = f[(self.contacts & ~inside).any(axis=1)]
        self.root_alpha = (_ramp(f, ground[ground < first][-1], first + 4)
                           - _ramp(f, last, ground[ground > last][0]))

    def solve(self, base, q, dh):
        """Smooth Gauss-Newton fit with a one-sided nonpenetration barrier and a rolling anchor."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        n = len(self.frames)
        eye = np.eye(n)
        # Residual scales for displacement and first/second differences of the
        # correction. The raw motion itself is never smoothed or time-warped.
        regularizer = sparse.csr_matrix((n * 13, n * 13))
        for order, root_scale, angle_scale in ((0, .018, .13), (1, .004, .022), (2, .001, .006)):
            d = np.diff(eye, n=order, axis=0)
            scales = np.r_[root_scale, np.full(12, angle_scale)]
            regularizer += sparse.kron(d.T @ d, sparse.diags(1 / scales**2), format="csr")

        target = self.feet(base, q)
        target[..., 2] += dh * self.foot_alpha[..., None]
        shifted = base.copy()
        shifted[:, 2] += self.root_alpha * dh
        # Constrain all horizontal offsets. A soft vertical shape cost preserves
        # the heel/toe pitch, but only the lowest sphere has a contact target.
        scale = np.where(self.contacts[..., None], [.006, .006, .05], [.011, .011, .012])
        if dh:
            # The second pass tracks the already corrected sole, rather than
            # accumulating a second copy of the nominal contact correction.
            scale = np.minimum(scale, [.005, .005, .005])
        target_gap = self.gaps(target, dh)[1]
        rolling = np.argmin(target_gap[:-1] + target_gap[1:], axis=2)
        margin = .0005  # 0.5 mm buffer for interpolation between 60 Hz samples
        rest = target_gap.min(2) if dh else margin
        ii, jj = np.arange(n)[:, None], np.arange(2)[None, :]
        # Suppress contact slip at the same material point between adjacent
        # frames, without treating the foot as a flat rigid footprint.
        support = self.contacts[:-1] & self.contacts[1:]
        slip_weight = support[..., None] / .002
        velocity = np.diff(target, axis=0)[ii[:-1], jj, rolling, :2] if dh else 0.
        dt = np.zeros((n, 13))
        trial = q.copy()
        root = shifted.copy()
        for _ in range(15):
            feet, j = self.feet(root, trial, jacobian=True)
            gap = self.gaps(feet, dh)[1]
            low = np.argmin(gap, axis=2)
            barrier = np.minimum(gap - margin, 0.)
            contact = self.contacts / .001
            residual = np.concatenate((
                ((feet - target) / scale[:, :, None, :]).reshape(n, -1),
                (barrier / .00035).reshape(n, -1),
                (gap[ii, jj, low] - rest) * contact,
            ), axis=1)
            jac = np.concatenate((
                (j / scale[:, :, None, :, None]).reshape(n, -1, 13),
                (j[..., 2, :] * (barrier < 0)[..., None] / .00035).reshape(n, -1, 13),
                j[ii, jj, low, 2, :] * contact[..., None],
            ), axis=1)
            h, g = _normal(jac, residual)
            # Select a rolling contact point for each pair of adjacent frames.
            # Use the same sphere ID on both sides of the difference.
            moved = np.diff(feet, axis=0)[ii[:-1], jj, rolling, :2]
            left = -j[ii[:-1], jj, rolling, :2, :] * slip_weight[..., None]
            right = j[ii[1:], jj, rolling, :2, :] * slip_weight[..., None]
            ind = (np.arange(n), np.arange(n + 1))
            js = sparse.bsr_matrix((np.stack([left, right], 1).reshape(-1, 4, 13),
                                    np.column_stack([np.arange(n-1), np.arange(1, n)]).ravel(),
                                    2*np.arange(n)), shape=(4*(n-1), 13*n))
            penalty = ((moved - velocity) * slip_weight).ravel()
            system = sparse.bsr_matrix((h, *ind), shape=regularizer.shape) + regularizer + js.T @ js
            rhs = -g.ravel() - regularizer @ dt.ravel() - js.T @ penalty
            step = spsolve(system.tocsc(), rhs).reshape(n, 13)
            dt += .65 * step
            root[:, 2] = shifted[:, 2] + dt[:, 0]
            trial[:, self.legs] = np.clip(q[:, self.legs] + dt[:, 1:], *self.skeleton.limits[:, self.legs])
            dt[:, 1:] = trial[:, self.legs] - q[:, self.legs]
            if np.max(np.abs(step)) < 1.e-5:
                break
        return root, trial

    def write_cache(self, path):
        # Solve penetration at H0 first. Every height starts from the same corrected
        # template so the nodal bank is independent of traversal order.
        nominal = self.solve(self.base, self.q, 0.)
        roots, angles = zip(*(self.solve(*nominal, dh) if dh else nominal for dh in NODES))
        np.savez_compressed(
            path, version=1, framerate=FPS, source_frame=self.frames, contact_states=self.contacts,
            height_delta=NODES, joint_names=JOINTS, joint_pos=np.asarray(angles, dtype=np.float32),
            base_pos_w=np.asarray(roots, dtype=np.float32),
            base_quat_w=np.broadcast_to(self.quat, (len(NODES), *self.quat.shape)).astype(np.float32),
            obstacle_pos=self.scene.box_pos, obstacle_size=self.scene.box_size,
            obstacle_quat=self.scene.box_quat, foot_alpha=self.foot_alpha, root_alpha=self.root_alpha,
        )
