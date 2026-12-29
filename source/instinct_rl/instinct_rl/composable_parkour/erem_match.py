"""Stage 3 edge-frame reference bank and rolling original/mirror costs."""

import torch

from .geometry import NEAR, SIDES
from .mirror_metrics import MirrorMetrics
from .transition_match import _offsets


def features(root, velocity, gravity, relative, foot_velocity):
    """31 continuous channels shared by online matching and tracking."""
    return torch.cat((root[..., :1], velocity[..., :1], root[..., 2:3], gravity, velocity[..., 2:3],
                      relative[..., :2, :].flatten(-2), foot_velocity.flatten(-2),
                      relative[..., 2:, :].flatten(-2)), -1)


def live_features(s, knees, wrists):
    relative = torch.cat((s.feet, wrists, knees), 1) - s.root[:, None]
    return features(s.root, s.velocity, s.gravity, relative, s.foot_velocity)


def project_targets(data, bodies, origin, basis):
    """Project a batch of FK trajectories using each trajectory's own top edge."""
    root = torch.bmm(data["base_pos_w"] - origin[:, None], basis)
    velocity = torch.bmm(data["base_lin_vel_w"], basis)
    w, x, y, z = data["base_quat_w"].unbind(-1)
    gravity = torch.stack((2*(w*y - x*z), -2*(w*x + y*z), 2*(x*x + y*y) - 1), -1)
    relative = (data["link_pos_w"][:, :, bodies] - data["base_pos_w"][:, :, None]) @ basis[:, None]
    foot_velocity = data["link_lin_vel_w"][:, :, bodies[:2]] @ basis[:, None]
    return root, features(root, velocity, gravity, relative, foot_velocity)


class EdgeTargets:
    """Edge-relative poses and height derivatives, without a matcher or a clock."""

    def __init__(self, cache, links, groups=slice(None)):
        bodies = [links.index(f"{side}_{part}_link") for part in ("ankle_roll", "wrist_yaw", "knee")
                  for side in SIDES]
        self.bodies = bodies
        self.ankles = bodies[:2]
        data = {key: value[groups] for key, value in cache.data.items()}
        delta = {key: value[groups] for key, value in cache.height_delta.items()}
        basis = cache.edge_basis[groups]
        self.frames = cache.source_frame[groups]
        self.joints = data["joint_pos"]
        self.root, self.values = project_targets(data, bodies, cache.edge_origin[groups], basis)

        # The top edge translates vertically by dh. Relative links translate by
        # (alpha_link - alpha_pelvis) * dh. World and edge share the vertical.
        dz = delta["base_pos_w"].clone()
        dz[..., 2] -= 1.
        self.root_slope = dz
        relative_dz = delta["link_pos_w"][:, :, bodies] - delta["base_pos_w"][:, :, None]
        self.slope = features(dz, delta["base_lin_vel_w"], torch.zeros_like(dz),
                              relative_dz, delta["link_lin_vel_w"][:, :, bodies[:2]])


class ReferenceBank(EdgeTargets):
    """Add the matching-only sole geometry for the four original/mirror groups."""

    def __init__(self, cache, links, cfg):
        super().__init__(cache, links)
        limits = self.frames.new_tensor(cfg.tail_frames).repeat_interleave(2)
        within = (self.frames <= limits[:, None]) | (limits[:, None] < 0)
        self.end = torch.minimum(cache.end, within.sum(1) - 1)
        basis = cache.edge_basis
        soles = MirrorMetrics(0, self.root.device)
        count = self.root.shape[1]
        quats = cache.data["link_quat_w"][:, :, self.ankles].flatten(0, 1)
        offsets = _offsets(quats, soles.centres, basis.repeat_interleave(count, 0))
        feet = self.root[:, :, None] + self.values[..., 7:13].unflatten(-1, (2, 3))
        balls = feet[..., None, :] + offsets.reshape(4, count, 2, -1, 3)
        bx, by, bz = balls.unbind(-1)
        inward = torch.cat((bx[:2], -bx[2:]))
        inside = (inward >= 0) & (inward <= soles.side) & (by.abs() <= soles.side / 2.)
        # These are geometric candidates only. Air and mixed contacts remain searchable.
        bottom = bz - soles.radii
        top = ((bottom.abs() <= NEAR) & inside).any(-1)
        ground = (((bottom + cache.edge_origin[:, None, None, None, 2]).abs() <= NEAR) & ~inside).any(-1)
        self.support = torch.stack((~(top | ground), top, ground), -1)


class RollingMatch:
    """A fixed device batch per direction. Only single-frame distances are retained.

    Candidate-dependent terms in ||x - (y + dh * dy)||² are evaluated by
    a single matrix product. No [env, phase, history, feature] expansion.
    """

    def __init__(self, bank, cfg, rows, down):
        self.ids = rows.nonzero(as_tuple=True)[0]  # one fixed partition at startup
        self.lookup = torch.full(rows.shape, len(self.ids), dtype=torch.long, device=rows.device)
        self.lookup[self.ids] = torch.arange(len(self.ids), device=rows.device)
        h = cfg.history_steps
        self.history = h
        x, vx, pose, vz, feet, fv, support, hands, knees = cfg.down_weights if down else cfg.up_weights
        weights = [x, vx, pose/2, *([pose/6]*3), vz, *([feet/6]*6), *([fv/6]*6),
                   *([hands/6]*6), *([knees/6]*6)]
        d, v, z, gravity, vertical, foot, speed, wrist, knee = cfg.match_scales
        scales = [d, v, z, *([gravity]*3), vertical, *([foot]*6), *([speed]*6), *([wrist]*6), *([knee]*6)]
        self.scale = bank.frames.new_tensor(weights).sqrt() / bank.frames.new_tensor(scales)

        # k-i must exist even when the start lies outside today's event window.
        group = slice(2, 4) if down else slice(0, 2)
        windows = cfg.down_windows if down else cfg.up_windows
        lo, hi = min(a for a, b in windows), max(b for a, b in windows)
        grid = bank.frames[group]
        possible = ((grid >= lo) & (grid <= hi)).any(0).nonzero().flatten()
        self.first = int(possible[0]) if len(possible) else 0
        stop = int(possible[-1]) + 1 if len(possible) else 1
        self.width = stop - self.first
        index = torch.arange(self.first - h + 1, stop, device=rows.device).clamp_min(0)
        y = bank.values[group][:, index].flatten(0, 1) * self.scale
        dy = bank.slope[group][:, index].flatten(0, 1) * self.scale
        self.center = y.mean(0)
        y = y - self.center
        penalty = (~bank.support[group][:, index]).flatten(0, 1).flatten(1).float() * (support/2)
        self.matrix = torch.cat((-2*y, -2*dy, 2*(y*dy).sum(1, keepdim=True),
                                 dy.square().sum(1, keepdim=True), penalty), 1).T.contiguous()
        self.norm = y.square().sum(1)

        # A single sentinel row absorbs resets belonging to other groups.
        self.past = y.new_zeros(h, len(self.ids)+1, 2, len(index))
        self.cursor = 0
        ks = index[h-1:]
        ref_frames = grid[:, ks]
        bounds = grid.new_tensor(windows)
        self.allowed = ((ref_frames >= bounds[:, :1, None]) & (ref_frames <= bounds[:, 1:, None])
                        & (ks <= bank.end[group, None]))
        lag = torch.arange(h, device=rows.device)
        # For late starts at the first cache frame or just after a reset,
        # ignore missing observations and renormalize by the remaining weights.
        available = (lag[:, None] < torch.arange(1, h+1, device=rows.device))[:, :, None]
        denom = ((h - lag[:, None, None]) * available * (ks >= lag[:, None, None])).sum(0)
        self.inverse = denom.float().reciprocal()

    def reset(self, ids):
        self.past[:, self.lookup[ids]] = 0.

    def search(self, actual, stance, delta_h, tick, window, searching):
        """Return two current-frame minima per replica, preserving the history across rollouts."""
        ids, h = self.ids, self.history
        dh = delta_h[ids, None]
        query = actual[ids] * self.scale - self.center
        augmented = torch.cat((query, query * dh, dh, dh.square(), stance[ids]), 1)
        costs = torch.addmm(self.norm, augmented, self.matrix)
        costs.add_(query.square().sum(1, keepdim=True)).clamp_min_(0.)
        frame = self.past[self.cursor, :-1]
        frame.copy_(costs.view(len(ids), 2, self.past.shape[-1]))
        # Each historical value has the same destination k, but comes from k-i.
        rolled = frame[..., h-1:] * h
        for i in range(1, h):
            offset = h-1-i
            previous = self.past[(self.cursor-i) % h, :-1, :, offset:offset+self.width]
            rolled[..., max(0, i-self.first):].add_(previous[..., max(0, i-self.first):], alpha=h-i)
        self.cursor = (self.cursor + 1) % h
        rolled.mul_(self.inverse[tick[ids].clamp(1, h)-1, None])
        # Fixed-size masks avoid CUDA nonzero/synchronization on every control step.
        active = self.allowed[window[ids]] & searching[ids, None, None]
        rolled.masked_fill_(~active, torch.inf)
        values, best = rolled.min(-1)
        return values, best + self.first
