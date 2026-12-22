"""Independent command-conditioned reference initialization for Fusion."""

import torch
from isaaclab.utils.math import quat_apply, quat_mul

from instinct_rl.amp_motion import BACK, FORWARD, LEFT, PIVOT_L, PIVOT_R, RIGHT, SLOW, STAND

from .amp_commands import GROUPS


class FusionReferenceReset:
    """Sort once by class and speed, then sample uniformly inside matching intervals."""

    def __init__(self, probability=.5, tolerances=(.1, .2), yaw_tolerances=(.2, .35), mix_candidates=64):
        if not 0 <= probability <= 1 or len(tolerances) != 2 or not 0 < tolerances[0] <= tolerances[1] < 1:
            raise ValueError("Invalid Fusion RSI probability or speed tolerances")
        self.probability = probability
        self.tolerances = tuple(tolerances)
        if (len(yaw_tolerances) != 2 or not 0 < yaw_tolerances[0] <= yaw_tolerances[1]
                or not isinstance(mix_candidates, int)
                or mix_candidates < 1):
            raise ValueError("Invalid mixed RSI search parameters")
        self.yaw_tolerances = tuple(yaw_tolerances)
        self.mix_candidates = mix_candidates
        self._motions = None
        self._events = []

    @property
    def motions(self):
        return self._motions

    @motions.setter
    def motions(self, library):
        # _strata assigns RUN above 1.5 m/s. A gap of 3 between classes
        # therefore keeps both speed tolerances inside a single class.
        labels = library.reset_labels
        x, y = library.reset_xy.unbind(-1)
        vx, vy, _ = library.reset_velocity.unbind(-1)
        forward = ((labels == FORWARD) | (labels == SLOW)) & (x > y.abs())
        back = (labels == BACK) & (-x > y.abs())
        left = (labels == LEFT) & (y > x.abs())
        right = (labels == RIGHT) & (-y > x.abs())
        ok = library.reset_sustained & (forward | back | left | right |
                                        (labels == STAND) | (labels == PIVOT_L) | (labels == PIVOT_R))
        labels = torch.where(forward, FORWARD, labels)
        speed = torch.where(forward | back, vx.abs(), torch.where(left | right, vy.abs(), 0.))
        ids = torch.where(ok)[0]
        self._keys, order = (3 * labels[ids] + speed[ids]).sort()
        if not len(ids):
            raise ValueError("Fusion has no sustained RSI candidates")
        self._indices = ids[order]
        self._radii = speed.new_tensor(self.tolerances)
        mixed = torch.where(library.reset_sustained)[0]
        self._mixed_keys, order = vx[mixed].sort()
        self._mixed_indices = mixed[order]
        self._motions = library

    def match(self, command):
        """Return candidate ids, hit flags and second-pass flags for a batch of requests."""
        x, y, yaw = command.unbind(-1)
        still = (x == 0) & (y == 0)
        pivot = torch.where(yaw > 0, PIVOT_L, PIVOT_R)
        label = torch.where(still, torch.where(yaw == 0, STAND, pivot), -1)
        label = torch.where((y == 0) & (yaw == 0) & ~still, torch.where(x > 0, FORWARD, BACK), label)
        label = torch.where((x == 0) & (yaw == 0) & ~still, torch.where(y > 0, LEFT, RIGHT), label)
        # Pure-axis class and speed matching is exact for the full candidate pool.
        key = (3 * label + x.abs() + y.abs())[:, None]
        lo = torch.searchsorted(self._keys, key - self._radii - 1e-6)
        hi = torch.searchsorted(self._keys, key + self._radii + 1e-6, right=True)
        relax = hi[:, 0] == lo[:, 0]
        start = torch.where(relax, lo[:, 1], lo[:, 0])
        stop = torch.where(relax, hi[:, 1], hi[:, 0])
        hit = (stop > start) & (label >= 0)
        slot = start + (torch.rand_like(x) * (stop - start)).long()
        indices = self._indices[slot.clamp_max(len(self._keys) - 1)]
        mixed = torch.where(label < 0)[0]
        if len(mixed):
            indices[mixed], hit[mixed], relax[mixed] = self._match_mixed(command[mixed])
        return indices, hit, hit & relax

    def _match_mixed(self, command):
        # Bound work by K per mixed request, not the product of environments
        # and all demonstration frames. A miss leaves the ordinary reset intact.
        x, y, yaw = command.unbind(-1)
        lo = torch.searchsorted(self._mixed_keys, x - self.tolerances[1])
        hi = torch.searchsorted(self._mixed_keys, x + self.tolerances[1], right=True)
        rand = torch.rand((len(x), self.mix_candidates), device=x.device)
        slots = lo[:, None] + (rand * (hi-lo)[:, None]).long()
        ids = self._mixed_indices[slots.clamp_max(len(self._mixed_keys) - 1)]
        ref = self._motions.reset_velocity[ids]
        requested = command[:, None, :2]
        # For substantial planar motion, reject opposing instantaneous velocities.
        aligned = (self._motions.reset_xy[ids] * requested).sum(-1) > 0
        aligned |= x[:, None].square() + y[:, None].square() < .1**2
        xy_error = (ref[..., :2] - requested).square().sum(-1)
        yaw_error = (ref[..., 2] - yaw[:, None]).abs()
        tight = (xy_error <= self.tolerances[0]**2) & (yaw_error <= self.yaw_tolerances[0])
        wide = (xy_error <= self.tolerances[1]**2) & (yaw_error <= self.yaw_tolerances[1])
        # First exact hit among independent random candidates, else first relaxed hit.
        quality, which = ((tight.long() + wide.long()) * aligned).max(1)
        row = ids.gather(1, which[:, None]).squeeze(1)
        return row, (hi > lo) & (quality > 0), quality == 1

    def apply(self, scene, env_ids, term):
        # Command manager reset has already assigned the complete episode type.
        # The initial wrapper probe occurs before the runner attaches the library.
        if self._motions is None or not len(env_ids):
            return
        ids = torch.as_tensor(env_ids, device=scene.env_origins.device, dtype=torch.long)
        ordinary = term.sequence[ids] < 0
        request = ordinary & (torch.rand(len(ids), device=ids.device) < self.probability)
        requested = torch.where(request)[0]
        indices, matched, relaxed = self.match(term.vel_command_b[ids[requested]])
        hit, wide = torch.zeros_like(request), torch.zeros_like(request)
        hit[requested], wide[requested] = matched, relaxed
        self._events.append((term.group[ids], ordinary, request, hit, wide))
        chosen = torch.where(matched)[0]
        if not len(chosen):
            return
        ids = ids[requested[chosen]]
        indices = indices[chosen]
        pose, frame = self._motions.reset_poses[indices], self._motions.reset_frames[indices]
        linear, angular, _, q, qd = frame.split((3, 3, 3, 29, 29), dim=-1)
        robot = scene["robot"]
        # Keep the scene's ordinary random xy and multiply by the same random
        # yaw for both the pose and velocities of the pelvis link origin.
        pos = robot.data.root_link_pos_w[ids]
        pos[:, 2] = scene.env_origins[ids, 2] + pose[:, 0]
        quat = quat_mul(robot.data.root_link_quat_w[ids], pose[:, 1:])
        root = torch.cat((pos, quat, quat_apply(quat, linear), quat_apply(quat, angular)), dim=1)
        robot.write_root_link_state_to_sim(root, env_ids=ids)
        robot.write_joint_state_to_sim(q, qd, env_ids=ids)

    def rollout_stats(self):
        if self._motions is None:
            return {}
        device = self._motions.reset_poses.device
        if self._events:
            group, ordinary, request, hit, relaxed = (torch.cat(v) for v in zip(*self._events))
            self._events.clear()
        else:
            group = torch.empty(0, dtype=torch.long, device=device)
            ordinary = request = hit = relaxed = torch.empty(0, dtype=torch.bool, device=device)
        resets = group.new_tensor(len(group))
        stats = {"reset_count": resets, "ordinary_count": ordinary.sum(), "requested": request.sum(),
                 "hits": hit.sum(), "relaxed": relaxed.sum(), "request_fraction": request.sum() / resets.clamp_min(1),
                 "hit_fraction": hit.sum() / resets.clamp_min(1), "hit_per_request": hit.sum() / request.sum().clamp_min(1)}
        for i, name in enumerate(GROUPS):
            stats[f"requests/{name}"] = ((group == i) & request).sum()
            stats[f"hits/{name}"] = ((group == i) & hit).sum()
        return {"RSI/" + key: value.float() for key, value in stats.items()}
