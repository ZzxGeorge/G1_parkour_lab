"""Stage 3A physical measurements and entry rewards. None of these features enter the Actor."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from .contacts import BODIES, ContactLimits
from .geometry import NEAR, _shapes
from .mirror_metrics import MirrorMetrics
from .reference import quat_rotate


@dataclass
class EntryMatchCfg:
    up_frames: tuple[int, int] = (44, 100)
    down_frames: tuple[int, int] = (250, 280)
    distance_m: float = .15
    velocity_mps: float = .5
    gravity_scale: float = .3
    temperature: float = .2
    # Normal distance, normal speed, height/gravity, ankle offsets, foot velocities, stance.
    weights: tuple[float, ...] = (.20, .15, .15, .25, .10, .15)


@dataclass
class EdgeState:
    """One pre-reset measurement in the edge frame. The origin is the top edge midpoint."""

    root: torch.Tensor
    velocity: torch.Tensor
    feet: torch.Tensor
    foot_velocity: torch.Tensor
    gravity: torch.Tensor  # gravity projected into the pelvis, independent of world yaw
    source_height: torch.Tensor
    toe_x: torch.Tensor
    top_load: torch.Tensor  # left and right vertical loads, in N
    ground_load: torch.Tensor
    hand_top: torch.Tensor
    knee_top: torch.Tensor
    unloaded: torch.Tensor
    body_force: torch.Tensor
    knees: torch.Tensor | None = None
    wrists: torch.Tensor | None = None

    def lead_step(self, start_x, step_m=.06, load_n=ContactLimits().min_foot_n):
        """Downward preparation step relative to the ankles *at entry* into the preparation zone."""
        return ((self.root[:, :1] < 0) & (self.feet[..., 0] - start_x >= step_m)
                & (self.top_load.flip(1) >= load_n))


def _project(vectors, basis):
    return torch.bmm(vectors[:, None], basis).squeeze(1)


def _offsets(quat, points, basis):
    """Map [links, points, 3] URDF landmarks to parallel edge frames."""
    w, xyz = quat[:, :, None, :1], quat[:, :, None, 1:]
    cross = 2 * torch.linalg.cross(xyz, points)
    offset = points + w * cross + torch.linalg.cross(xyz, cross)
    return torch.bmm(offset.flatten(1, 2), basis).view_as(offset)


def _aux_landmarks(device):
    """Fixed-size directional extrema of the knee and wrist collision meshes.

    Projecting every STL triangle at 50 Hz would dominate simulation memory.
    Retain 26 actual extremal vertices per link and gate by its measured force.
    """
    directions = np.array(list(product((-1., 0., 1.), repeat=3)))
    directions = directions[directions.any(axis=1)]
    shapes = {s.link: s for s in _shapes() if s.link in BODIES[2:]}
    landmarks = []
    for name in BODIES[2:]:
        shape = shapes[name]
        vertices = shape.xyz + quat_rotate(shape.quat, shape.vertices)
        landmarks.append(vertices[(vertices @ directions.T).argmax(0)])
    return torch.as_tensor(np.stack(landmarks), dtype=torch.float32, device=device)[None]


class TransitionGeometry:
    """Stateless contact classification. All histories belong to the transition state machine."""

    def __init__(self, body_names, contact_names, device, limits=ContactLimits()):
        self.limits = limits
        self.bodies = torch.tensor([body_names.index(b) for b in BODIES], device=device)
        self.sensors = torch.tensor([contact_names.index(b) for b in BODIES], device=device)
        self.trunk = torch.tensor([i for i, b in enumerate(contact_names)
                                   if b.startswith("pelvis") or b == "torso_link"], device=device)
        # Only use Mirror's batched sole-sphere classifier, without its episode counters.
        self.soles = MirrorMetrics(0, device, limits)
        self.toes = self.soles.centres[:, :, 2:]  # front pair of Rev10 spheres on each foot
        self.landmarks = _aux_landmarks(device)

    def _top_contact(self, points, forces, down, top, depth=None, span=None):
        x, y, z = points.unbind(-1)
        inward = torch.where(down[:, None, None], -x, x)
        length = self.soles.side if depth is None else depth[:, None, None]
        width = self.soles.side if span is None else span[:, None, None]
        dx = torch.maximum(-inward, inward - length)
        dy = y.abs() - width / 2
        gap = z.abs().masked_fill((dx > 0) | (dy > 0), torch.inf).amin(-1)
        # Classify the nearest projected face as in contacts.infer_surface.
        # An impulse against the vertical wall does not count as touching the top.
        wall = torch.minimum(dx.abs().masked_fill(dy > 0, torch.inf), dy.abs().masked_fill(dx > 0, torch.inf))
        wall_gap = wall.masked_fill((z > 0) | (z < -top[:, None, None]), torch.inf).amin(-1)
        return (forces[..., 2] >= self.limits.contact_n) & (gap <= wall_gap.clamp_max(self.limits.max_gap_m))

    @torch.no_grad()
    def measure(self, data, forces, down, edge_origin, edge_basis, top, *, flat=None, force_history=None,
                depth=None, span=None):
        """Read current Isaac link origins/velocities and world-frame net contact forces."""
        pos = data.body_link_pos_w.index_select(1, self.bodies)
        quat = data.body_link_quat_w.index_select(1, self.bodies)
        loads = forces.index_select(1, self.sensors)
        local = torch.bmm(pos - edge_origin[:, None], edge_basis)
        root = _project(data.root_link_pos_w - edge_origin, edge_basis)
        velocity = _project(data.root_link_lin_vel_w, edge_basis)
        feet = local[:, :2]
        foot_velocity = torch.bmm(data.body_link_lin_vel_w.index_select(1, self.bodies[:2]), edge_basis)
        top_load, ground_load = self.soles._foot_loads(down, feet, quat[:, :2], loads[:, :2], edge_basis,
                                                       top=top, depth=depth, span=span)
        toe_x = feet[..., 0] + _offsets(quat[:, :2], self.toes, edge_basis)[..., 0].amax(-1)
        aux = local[:, 2:, None] + _offsets(quat[:, 2:], self.landmarks, edge_basis)
        aux_top = self._top_contact(aux, loads[:, 2:], down, top, depth, span)
        if flat is not None:
            # Plane-only replicas have no active box at the nominal anchor.
            top_load.masked_fill_(flat[:, None], 0.)
            ground_load = torch.where(flat[:, None], loads[:, :2, 2].clamp_min(0), ground_load)
            aux_top &= ~flat[:, None]
        knee_top = aux_top[:, :2]
        hand_top = aux_top[:, 2:].reshape(-1, 2, 3).any(-1)
        unloaded = torch.linalg.vector_norm(loads[:, 2:], dim=-1).amax(1) <= self.limits.max_aux_n
        # Match Mirror's illegal_contact check over substeps. Foot and hand classification
        # needs the instantaneous forces paired with their actual poses instead.
        history = forces[:, None] if force_history is None else force_history
        body_force = torch.linalg.vector_norm(history.index_select(2, self.trunk), dim=-1).amax((1, 2))
        height = root[:, 2] + torch.where(down, 0., top)
        # BODIES orders knees L/R then each wrist's roll, pitch, yaw links. Reuse
        # these edge-frame views for EREM without another gather or rotation.
        return EdgeState(root, velocity, feet, foot_velocity, data.projected_gravity_b, height, toe_x,
                         top_load, ground_load, hand_top, knee_top, unloaded, body_force,
                         knees=local[:, 2:4], wrists=local[:, 6::3])


def _features(root, velocity, feet, foot_velocity, gravity, height, support):
    # No absolute lateral target. Stance mismatch contributes a soft Hamming cost.
    return torch.cat((root[:, :1], velocity[:, :1], height[:, None], gravity,
                      (feet - root[:, None]).flatten(1), foot_velocity.flatten(1), support.float()), dim=1)


class EntryMatcher:
    """All compatible original and mirrored approach poses in one small, cached matrix."""

    def __init__(self, cache, links, cfg=None):
        self.cfg = cfg = cfg if cfg is not None else EntryMatchCfg()
        frames = cache.source_frame
        bounds = frames.new_tensor([cfg.up_frames, cfg.down_frames]).repeat_interleave(2, dim=0)
        group, tick = ((frames >= bounds[:, :1]) & (frames <= bounds[:, 1:])).nonzero(as_tuple=True)
        down = group >= 2
        origin, basis = cache.edge_origin[group], cache.edge_basis[group]
        feet_ids = [links.index(b) for b in BODIES[:2]]

        def ankle_values(name):
            return cache.data[name][group[:, None], tick[:, None], feet_ids]

        root = _project(cache.data["base_pos_w"][group, tick] - origin, basis)
        velocity = _project(cache.data["base_lin_vel_w"][group, tick], basis)
        feet = torch.bmm(ankle_values("link_pos_w") - origin[:, None], basis)
        foot_velocity = torch.bmm(ankle_values("link_lin_vel_w"), basis)
        w, x, y, z = cache.data["base_quat_w"][group, tick].unbind(-1)
        gravity = torch.stack((2*(w*y - x*z), -2*(w*x + y*z), 2*(x*x + y*y) - 1), dim=1)
        # Source contact is a geometric candidate only. Runtime support uses actual loads.
        soles = MirrorMetrics(0, frames.device)
        balls = feet[:, :, None] + _offsets(ankle_values("link_quat_w"), soles.centres, basis)
        bx, by, bz = balls.unbind(-1)
        source_z = torch.where(down, 0., -origin[:, 2])
        gap = (bz - soles.radii - source_z[:, None, None]).abs()
        top_footprint = (bx >= -soles.side) & (by.abs() <= soles.side / 2)
        footprint = (bx < 0) & (top_footprint | ~down[:, None, None])
        support = ((gap <= NEAR) & footprint).any(-1)
        keep = (root[:, 0] < 0) & support.any(1)
        self.groups, self.indices = group[keep], tick[keep]
        if (torch.bincount(self.groups, minlength=4) == 0).any():
            raise ValueError("Each entry window needs a source-supported pose of each handedness.")
        self.down = self.groups >= 2
        features = _features(root, velocity, feet, foot_velocity, gravity, root[:, 2] - source_z, support)[keep]

        # Multiplying each dimension by sqrt(weight / width) / scale converts
        # a squared Euclidean distance into the weighted sum of normalized MSEs.
        # Height and gravity share the posture term equally.
        distance, speed, posture, ankles, swing, stance = cfg.weights
        d, v, g = cfg.distance_m, cfg.velocity_mps, cfg.gravity_scale
        self.scale = frames.new_tensor([
            distance / d**2, speed / v**2, posture / (2*d**2), *([posture / (6*g**2)] * 3),
            *([ankles / (6*d**2)] * 6), *([swing / (6*v**2)] * 6), *([stance / 2] * 2),
        ]).sqrt()
        self.candidates = features * self.scale
        self.norm2 = self.candidates.square().sum(1)
        self.min_foot_n = soles.limits.min_foot_n

    @torch.no_grad()
    def score(self, state, down):
        """Return S only. Phase selection, commands and physical events do not depend on S."""
        load = torch.where(down[:, None], state.top_load, state.ground_load)
        current = _features(state.root, state.velocity, state.feet, state.foot_velocity, state.gravity,
                            state.source_height, load >= self.min_foot_n) * self.scale
        # [N, K] rather than materializing every [N, K, feature] pair.
        error = torch.addmm(self.norm2, current, self.candidates.T, alpha=-2.)
        error.add_(current.square().sum(1, keepdim=True)).clamp_min_(0.)
        error.masked_fill_(down[:, None] != self.down, torch.inf)
        weights = torch.softmax(-error / self.cfg.temperature, dim=1)
        return (weights * (-error).exp()).sum(1)
