"""Batched, pre-reset scoring for the four independent Climb58 teacher tasks."""

import numpy as np
import torch

from .contacts import BODIES, ContactLimits
from .geometry import _shapes
from .mirror_motion import CONTROL_HZ


# clip_02 recovery spans reference frames 343–362. Time is measured from
# the last confirmed three-tick recovery, not from the initial foot strike.
DOWN_RECOVERY_TICKS = round(.32 * CONTROL_HZ)


class MirrorMetrics:
    """Keep per-environment support and lead-foot history on the simulation device.

    In edge coordinates the platform lies ahead on ascent and behind on
    descent, including at the two side exits. Distances use metres.
    """

    def __init__(self, num_envs, device, limits=ContactLimits(), *, top=.585843, side=3., step_m=.06):
        self.limits = limits
        self.top, self.side, self.step_m = top, side, step_m
        spheres = [[s for s in _shapes() if s.link == name] for name in BODIES[:2]]
        self.centres = torch.tensor(np.array([[s.xyz for s in foot] for foot in spheres]),
                                    device=device, dtype=torch.float32)[None]
        self.radii = torch.tensor([[s.radius for s in foot] for foot in spheres], device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.error_sum = torch.zeros(num_envs, device=device)
        self.top_streak = torch.zeros_like(self.steps)
        self.ground_streak = torch.zeros_like(self.steps)
        self.last_stable_step = torch.zeros_like(self.steps)
        self.foot_streak = torch.zeros((num_envs, 2), dtype=torch.long, device=device)
        self.first = torch.zeros_like(self.foot_streak)
        self.start_x = torch.zeros((num_envs, 2), device=device)
        self.has_start = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.supported = torch.zeros_like(self.has_start)
        self.inside = torch.zeros_like(self.has_start)
        self.crossed = torch.zeros_like(self.has_start)
        self.landed = torch.zeros_like(self.has_start)

    def reset(self, ids, foot_pos_edge=None):
        """Clear only reset slots. Prefer measured ankle positions in the selected edge frame."""
        for state in (self.steps, self.error_sum, self.top_streak, self.ground_streak, self.foot_streak,
                      self.first, self.supported, self.inside, self.crossed, self.landed, self.last_stable_step):
            state[ids] = 0
        self.has_start[ids] = foot_pos_edge is not None
        if foot_pos_edge is not None:
            self.start_x[ids] = foot_pos_edge[..., 0]

    def _foot_loads(self, down, ankles, quat, forces, basis, *, depth=None, span=None, top=None):
        """Vectorize geometry.surface_gaps and contacts.infer_surface for the eight sole spheres."""
        # Input ankles are in edge coordinates, quaternion WXYZ maps link to world.
        w, xyz = quat[:, :, None, :1], quat[:, :, None, 1:]
        cross = 2 * torch.linalg.cross(xyz, self.centres)
        offset = self.centres + w * cross + torch.linalg.cross(xyz, cross)
        balls = ankles[:, :, None] + torch.bmm(offset.flatten(1, 2), basis).view_as(offset)
        x, y, z = balls.unbind(-1)
        # All eight spheres use the physical footprint, centred on the chosen edge.
        length = self.side if depth is None else depth[:, None, None]
        width = self.side if span is None else span[:, None, None]
        height = self.top if top is None else top[:, None, None]
        inward = torch.where(down[:, None, None], -x, x)
        dx = torch.maximum(-inward, inward - length)
        dy = y.abs() - .5 * width
        inside = (dx <= 0) & (dy <= 0)
        bottom = z - self.radii
        top_gap = bottom.abs().masked_fill(~inside, torch.inf).amin(-1)
        ground = (bottom + height).abs().masked_fill(inside, torch.inf).amin(-1)
        wall = torch.minimum((dx.abs() - self.radii).abs().masked_fill(dy > 0, torch.inf),
                             (dy.abs() - self.radii).abs().masked_fill(dx > 0, torch.inf))
        wall = wall.masked_fill((z < -height) | (z > 0), torch.inf).amin(-1)
        # Only net force is available. At an edge choose the nearest projected
        # surface, resolving exact ties in the same order as 1B.1 (top, ground, wall).
        contact = torch.linalg.vector_norm(forces, dim=-1) >= self.limits.contact_n
        fz = forces[..., 2].clamp_min(0)
        near = wall.clamp_max(self.limits.max_gap_m)
        return (fz * (contact & (top_gap <= near) & (top_gap <= ground)),
                fz * (contact & (ground <= near) & (ground < top_gap)))

    def _support(self, streak, loads, unloaded, height, vz):
        """Tensor equivalent of SupportGate.update plus instantaneous recovery under load."""
        lim = self.limits
        recovered = ((loads.sum(-1) >= lim.min_total_n) & unloaded
                     & (height >= lim.min_height_m) & (vz.abs() <= lim.max_vz_mps))
        streak.add_(1).mul_(recovered & (loads.amin(-1) >= lim.min_foot_n))
        return streak >= lim.steps, recovered

    def _lead(self, down, ankle_x, top_loads, pelvis_x):
        # Keep the original buffers so a reset outside inference_mode remains legal.
        self.start_x.copy_(torch.where(self.has_start[:, None], self.start_x, ankle_x))
        self.has_start.fill_(True)
        # A single impulse at the front wall cannot select the climbing foot.
        loaded = top_loads >= self.limits.min_foot_n
        self.foot_streak.add_(1).mul_(loaded)
        up_event = self.foot_streak >= self.limits.steps
        # Detect the first forward preparation step, relative to each ankle's
        # own initial x. Landing order does not identify the requested side.
        preparing = (pelvis_x < 0) & ~self.crossed
        down_event = (preparing[:, None] & (ankle_x < 0) & loaded.flip(1)
                      & (ankle_x - self.start_x >= self.step_m))
        event = torch.where(down[:, None], down_event, up_event)
        self.first.copy_(torch.where(event & (self.first == 0), self.steps[:, None], self.first))
        left, right = self.first.unbind(-1)
        # Same or adjacent 50 Hz ticks are ambiguous; never break ties by side.
        first_left = (left > 0) & ((right == 0) | (left + 1 < right))
        first_right = (right > 0) & ((left == 0) | (right + 1 < left))
        return first_left.long() + 2 * first_right.long() - 1

    @torch.no_grad()
    def update(self, group, root_pos, root_vel, target_pos, foot_pos, foot_quat, forces,
               edge_origin, edge_basis, reason, *, depth=None, span=None, top=None, offset=None):
        """Score one 50 Hz step before reset; consume returned rows for completed episodes.

        Positions share the same origin. Basis columns are forward, left and up.
        Optional [N] vectors describe depth along the selected normal, lateral
        span, height above ground and the reference anchor's leftward shift
        from the edge midpoint. Side exits swap depth and span at the caller.
        Forces are world net vectors in contacts.BODIES order. Groups 0..3 are
        up-original, up-mirror, down-original, down-mirror. Reason 0 is the
        local time limit. A simultaneous failure must override this code.
        The caller records the start index to separate RSI statistics.
        """
        down = group >= 2
        self.steps.add_(1)
        self.error_sum.add_(torch.linalg.vector_norm(root_pos - target_pos, dim=-1))
        # A lateral shift moves the demonstration, not the platform boundaries.
        midpoint = edge_origin if offset is None else edge_origin - offset[:, None] * edge_basis[:, :, 1]
        root = torch.bmm((root_pos - midpoint)[:, None], edge_basis).squeeze(1)
        feet = torch.bmm(foot_pos - midpoint[:, None], edge_basis)
        top_loads, ground = self._foot_loads(down, feet, foot_quat, forces[:, :2], edge_basis,
                                             depth=depth, span=span, top=top)
        unloaded = torch.linalg.vector_norm(forces[:, 2:], dim=-1).amax(-1) <= self.limits.max_aux_n
        x, y, z = root.unbind(-1)
        top_ok, on_top = self._support(self.top_streak, top_loads, unloaded, z, root_vel[:, 2])
        ground_z = z + (self.top if top is None else top)
        ground_ok, live_ground = self._support(self.ground_streak, ground, unloaded, ground_z, root_vel[:, 2])
        lead = self._lead(down, feet[..., 0], top_loads, x)
        correct = lead == ((group == 0) | (group == 3)).long()

        # A fall from another edge, or a direct reset on the floor, cannot count
        # as a descent. Require support on top before crossing the chosen exit.
        in_lane = y.abs() <= .5 * (self.side if span is None else span)
        beyond_exit = x > 0
        self.crossed |= down & self.supported & self.inside & beyond_exit & in_lane
        forward = torch.where(down, -x, x)
        self.inside.copy_(in_lane & (forward >= 0) & (forward <= (self.side if depth is None else depth)))
        self.supported |= top_ok & self.inside
        beyond = feet[..., 0] > 0
        self.landed |= self.crossed & (beyond & (ground >= self.limits.min_foot_n)).any(-1)
        # Keep the ordered descent gates. After a confirmed recovery the robot
        # may transfer weight, but the final tick must still be supported and upright.
        past_landing = self.landed & beyond_exit
        stable = past_landing & ground_ok
        self.last_stable_step.copy_(torch.where(stable, self.steps, self.last_stable_step))
        recent = (self.last_stable_step > 0) & (self.steps - self.last_stable_step <= DOWN_RECOVERY_TICKS)
        up_ok = self.supported & self.inside & on_top
        ended = reason == 0
        completed = ended & torch.where(down, past_landing & recent & live_ground, up_ok)
        strict = ended & torch.where(down, past_landing & ground_ok, up_ok)
        # Report physical recovery separately even for an RSI that started on the ground.
        recovered = torch.where(down, ground_ok | (recent & live_ground), up_ok)
        return dict(completed=completed, strict_completed=strict, correct_side=correct, recovered=recovered,
                    beyond_exit=beyond_exit, recent_stable=recent, live_ground=live_ground,
                    last_stable_step=self.last_stable_step.clone(),
                    lead=lead, pelvis_error=self.error_sum / self.steps, top_supported=self.supported.clone(),
                    crossed=self.crossed.clone(), landed=self.landed.clone())
