"""Fit B's open-loop commands to the available platform at reset, never at deployment."""

import torch

from .transition_sampling import EDGE, GROUND, NEAR, REF
from .v3_commands import WITHDRAW
from .v321_arc import approach_geometry
from .v321_commands import V321Commands


# A yaw-invariant envelope of the default Rev10 stance, including all eight
# collision spheres. Allow extra clearance at a fresh standing start.
SOLE = .22
SPAWN = .27


def _remap(value, lo, hi, lower, upper):
    """Truncate an overlapping interval, remap a disjoint one without a point mass."""
    a, b = torch.maximum(lo, lower), torch.minimum(hi, upper)
    fits = a < b
    u = ((value-lo) / (hi-lo).clamp_min(1.e-6)).clamp(0., 1.)
    return torch.where((lo >= lower) & (hi <= upper), value,
                       torch.lerp(torch.where(fits, a, lower), torch.where(fits, b, upper), u))


def fit_starts(stage, ids, starts):
    """Preserve source labels. Use the sampled distance quantile before solving the arc."""
    depth, half = stage.depth[ids], stage.span[ids] / 2
    down = stage.down[ids] & (starts.source != REF)
    box = stage.loco[ids] & (starts.loco_type != GROUND)
    edge = starts.loco_type == EDGE
    trigger = stage.trigger_distance[ids]
    # The standing envelope fits for all sampled yaw angles. The approach
    # solver below also bounds the whole path after yaw has been re-planned.
    minimum = torch.maximum(trigger + .02, trigger.new_full((), SPAWN))
    params = stage.sampler.distances[1].view(2, 2)
    lo, hi = params[(starts.source == NEAR).long()].unbind(1)
    short = _remap(starts.distance, lo, hi, minimum, depth-SPAWN)
    stage.sizes.down_limited[ids] = down & ((minimum > lo) | (depth-SPAWN < hi))
    distance = torch.where(down, short, starts.distance)

    low = torch.where(edge, stage.cfg.edge_start[0], 1.25)
    high = torch.where(edge, stage.cfg.edge_start[1], 1.75)
    margin = torch.minimum(torch.full_like(depth, stage.cfg.platform_margin), depth * .33).clamp_min(SOLE)
    stage.platform_margin[ids] = margin
    loco_d = _remap(distance, low, high, margin, depth-margin)
    distance = torch.where(box, loco_d, distance)
    room = half - torch.where(box, margin, SOLE)
    y = starts.lateral.clamp(-room, room)
    y = torch.where(box | down, y, starts.lateral)
    return starts._replace(distance=distance, lateral=y)


def _travel_time(x, y, vx, vy, depth, half, margin):
    """Time to first inset edge under a fixed velocity in the platform frame."""
    dx = torch.where(vx >= 0., -x, depth+x) - margin
    dy = half - torch.where(vy >= 0., y, -y) - margin
    tx = torch.where(vx == 0., torch.inf, dx / vx.abs())
    ty = torch.where(vy == 0., torch.inf, dy / vy.abs())
    return torch.minimum(tx, ty).clamp_min(0.)


def fit_platform_plan(stage, ids, plan, hold, on_box):
    """Shorten a retention segment first. With too little room choose a pivot or rest."""
    x, y = stage.xy[ids].unbind(1)
    vx, vy, _ = plan.unbind(1)
    available = _travel_time(x, y, vx, vy, stage.depth[ids], .5*stage.span[ids], stage.platform_margin[ids])
    short = on_box & (available < hold)
    pivot = short & (available < .45)
    u = torch.rand(len(ids), device=ids.device)
    alt = torch.zeros_like(plan)
    alt[:, 2] = torch.where(u < .5, 0., torch.where(u < .75, -1., 1.))
    stage.sizes.loco_adjusted[ids] |= short
    return torch.where(pivot[:, None], alt, plan), torch.where(short & ~pivot, available, hold)


def fits_follow(cmd, xy, heading, depth, span, duration):
    """Check the body-twist path, not just its endpoint, against the expected top footprint."""
    vx, vy, wz = cmd.unbind(-1)
    t = duration[..., None] * torch.linspace(.125, 1., 8, device=cmd.device)
    half_angle = wz[..., None]*t*.5
    direction = heading[:, None, None] + half_angle
    c, s = direction.cos(), direction.sin()
    scale = t * torch.sinc(half_angle / torch.pi)
    x = xy[:, None, 0:1] + scale * (vx[..., None]*c - vy[..., None]*s)
    y = xy[:, None, 1:2] + scale * (vx[..., None]*s + vy[..., None]*c)
    # Maximal chord error of each sub-arc. The circular foot envelope is
    # orientation independent, including during the remaining in-place turns.
    pad = SOLE + wz.abs()*torch.hypot(vx, vy)*(duration/8).square()/8
    return ((x.amin(2) >= pad) & (x.amax(2) <= depth[:, None]-pad)
            & (y.abs().amax(2) <= span[:, None]*.5-pad))


class V33C2Commands(V321Commands):
    def __init__(self, cfg, stage):
        super().__init__(cfg, stage)
        self.expected = torch.zeros_like(stage.entry_command)
        self.post_alternative = torch.zeros_like(stage.entry_command)
        self.use_alternative = torch.zeros_like(stage.loco)
        self.move_ticks = torch.zeros_like(stage.tick)
        self.fits = stage.tick.new_ones((len(stage.tick), 4), dtype=torch.bool)
        self.rows = torch.arange(len(stage.tick), device=stage.tick.device)
        self.entry_arc = torch.zeros_like(stage.loco)
        # B tracks the same original demonstration up to the last in-window
        # sample. Use its actual pelvis offset as the nominal recovery anchor.
        ref = stage.reference
        end = (ref.frames[0] <= ref.cfg.source_windows[0][1]).sum() - 1
        self.anchor = ref.root[0, end, :2]

    def draw(self, ids, starts):
        return super().draw(ids, fit_starts(self.stage, ids, starts))

    def _plan_approach(self, ids, starts, command, active, sample):
        s = self.stage
        trigger = s.trigger_distance[ids]
        down = s.down[ids]
        room = s.span[ids] * .5 - SOLE
        # For a straight prefix the start and the trigger point must fit.
        # A ground run-up may start outside the projected width of a narrow box.
        shift = (starts.distance-trigger).clamp_min(0.) * starts.yaw.tan()
        # A straight UP must have room both at the lip and at B's nominal
        # recovered pelvis offset. Adjust the run-up origin, never its length.
        left = torch.where(down, -room, torch.maximum(-room, -room-self.anchor[1]))
        right = torch.where(down, room, torch.minimum(room, room-self.anchor[1]))
        straight = (starts.lateral + shift).clamp(left, right) - shift
        # Leave roundoff room for the zero-duration arc at either lateral limit.
        inset = room - 1.e-5
        low, high = torch.maximum(-inset, shift-inset), torch.minimum(inset, shift+inset)
        target = torch.where(down, starts.lateral.clamp(low, high), starts.lateral.clamp(left, right))
        lateral = torch.where(active, target, straight)
        lateral = torch.where(s.loco[ids] | (starts.source == REF), starts.lateral, lateral)
        width = torch.where(down, room, self.cfg.path_half_width_m)
        self.expected[ids, :2] = self.anchor
        self.expected[ids, 1] += torch.where(active, target, straight+shift).masked_fill(starts.source == REF, 0.)
        self.expected[ids, 1] = self.expected[ids, 1].clamp(-room, room)
        self.expected[ids, 2] = starts.yaw.masked_fill(starts.source == REF, 0.)
        return approach_geometry(starts._replace(lateral=lateral), trigger, command, active, self.cfg, sample,
                                 half_width=width)

    def reset(self, ids):
        super().reset(ids)
        s = self.stage
        depth, span = s.depth[ids], s.span[ids]
        # Withdrawal is expressed in the exit frame. Budget its full observation
        # window, including the remaining space behind a short DOWN start.
        cancel = self.cancel_distance[ids]
        y = s.xy[ids, 1] + (s.start_distance[ids]-cancel)*s.heading[ids].tan()
        withdraw = self.withdraw[ids]
        available = _travel_time(-cancel, y, *withdraw[:, :2].unbind(1), depth, span*.5, SOLE)
        constrained = s.down[ids] & (self.approach[ids] == WITHDRAW)
        ratio = (available / s.cfg.follow_s).clamp_max(1.)
        self.withdraw[ids, :2] *= torch.where(constrained, ratio, 1.)[:, None]

        # Precompute feasibility for every possible final CORE command. An
        # unissued switch must never replace a command early, even on L0.
        straight = torch.zeros_like(withdraw)
        straight[:, 0] = s.vx[ids]
        choices = torch.stack((straight, self.composite[ids], self.change[ids], self.second[ids]), 1)
        length = torch.where(choices[:, :, 2].abs() >= .35, s.turn_steps, s.follow_steps)
        change = self.change_after[ids, None]
        length = torch.where(change >= 1, torch.minimum(change, length), length)
        length = torch.where(choices[:, :, 0] < 0., self.back_hold[ids, None], length)
        xy, yaw = self.expected[ids, :2], self.expected[ids, 2]
        self.fits[ids] = fits_follow(choices, xy, yaw, depth, span, length*s.dt)
        # Fallback is chosen before the first action. A short move always
        # ends before the unchanged scoring tail. Pivots need no translation.
        u, sign = torch.rand((2, len(ids)), device=ids.device)
        room = _travel_time(xy[:, 0]-depth, xy[:, 1], .3*yaw.cos(), .3*yaw.sin(), depth, span*.5, SOLE)
        ticks = (room/s.dt).floor().long().clamp(0, s.follow_steps-s.tail)
        short = (u >= .75) & (ticks >= 8)
        turn = (u >= .4) & ~short
        self.post_alternative[ids, 0] = .3 * short
        self.post_alternative[ids, 2] = turn * torch.where(sign < .5, -1., 1.)
        self.move_ticks[ids] = torch.where(short, ticks, s.turn_steps)
        self.entry_arc[ids] = False
        self.use_alternative[ids] = False

    def update(self):
        super().update()
        # Called after scoring the outgoing CORE step. Latch the final issued
        # slot once, then budget the full B observation window for the new plan.
        s = self.stage
        k = s.core_ticks - 1
        changed = (self.switch_step >= 1) & (k >= self.switch_step)
        released = (self.second_step >= 1) & (k >= self.second_step)
        slot = torch.where(released, 3, torch.where(changed, 2, self.entry_arc.long()))
        replace = s.up & s.just_recovered & ~self.fits[self.rows, slot]
        self.use_alternative |= replace
        duration = torch.where(self.post_alternative[:, 2] != 0., s.turn_steps, s.follow_steps)
        s.post_length.copy_(torch.where(replace, duration, s.post_length))

    def command(self):
        s = self.stage
        alternative = self.post_alternative * (s.post_ticks < self.move_ticks)[:, None]
        return torch.where(self.use_alternative[:, None], alternative, super().command())
