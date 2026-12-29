"""Plan final constant body twists in the interaction-edge frame, without touching physics."""

import math

import torch


def arc_displacement(vx, vy, wz, yaw_goal, duration):
    """Integrated planar body velocity for heading yaw_goal - wz*T -> yaw_goal."""
    theta = wz * duration
    mid = yaw_goal - .5 * theta
    scale = duration * torch.sinc(theta / (2 * math.pi))
    c, s = mid.cos(), mid.sin()
    return scale * (vx * c - vy * s), scale * (vx * s + vy * c)


def approach_geometry(starts, trigger, command, active, cfg, u, *, half_width=None):
    """Keep the sampled x distance. Use a straight prefix only for an extended approach.

    Returns a modified Starts, the x coordinate of the final-segment start,
    and an indicator for space-constrained shortening. The sampled twist never changes.
    """
    vx, vy, wz = command.unbind(1)
    goal = starts.yaw.clamp(-math.radians(10), math.radians(10))
    dx = (starts.distance - trigger).clamp_min(0.)
    low, high = cfg.arc_duration_s
    limit = math.radians(cfg.arc_angle_deg) / wz.abs().clamp_min(1.e-7)
    cap = torch.minimum(limit, torch.full_like(limit, high))
    max_dx, _ = arc_displacement(vx, vy, wz, goal, cap)
    whole = (dx <= max_dx) | (wz == 0.)

    # Solve the short-arc inverse at the exact sampled x. At zero yaw rate
    # the limit is dx / final_vx, including the lateral projection.
    c, sn = goal.cos(), goal.sin()
    end_x, end_y = vx*c - vy*sn, vx*sn + vy*c
    speed2 = vx.square() + vy.square()
    start_x = (speed2 - (end_y - wz*dx).square()).clamp_min(0.).sqrt()
    half_angle = torch.atan2(wz*dx, end_x + start_x)
    safe_wz = torch.where(wz == 0., 1., wz)
    full = torch.where(wz == 0., dx/end_x, 2 * half_angle / safe_wz)
    duration = torch.where(whole, full, torch.minimum(limit, low + (high-low)*u))

    # The x projection stays positive throughout the turn under the configured
    # speed and yaw bounds. A chord error bound |p''| T² / 8 also covers y
    # extrema between endpoints. Pick the longest fitting arc in one GPU pass.
    t = duration[:, None] * duration.new_tensor((1., .75, .50, .25, .125, 0.))
    yaw = goal[:, None] - wz[:, None] * t
    ax, ay = arc_displacement(vx[:, None], vy[:, None], wz[:, None], goal[:, None], t)
    prefix = (dx[:, None] - ax).clamp_min(0.)
    y_join = starts.lateral[:, None] - ay
    y_start = y_join - prefix * yaw.tan()
    sag = (wz.abs() * speed2.sqrt())[:, None] * t.square() / 8.
    radius = torch.maximum(y_start.abs(), torch.maximum(y_join.abs(), starts.lateral.abs()[:, None]) + sag)
    feasible = radius <= (cfg.path_half_width_m if half_width is None else half_width[:, None])
    pick = feasible.long().argmax(1)
    rows = torch.arange(len(pick), device=pick.device)
    lateral, heading = y_start[rows, pick], yaw[rows, pick]
    join = -trigger - ax[rows, pick]
    # Start an exact whole arc on the first moving decision, even at roundoff.
    join = torch.where(whole & (pick == 0), -starts.distance, join)
    return starts._replace(lateral=torch.where(active, lateral, starts.lateral),
                           yaw=torch.where(active, heading, starts.yaw)), join, active & (pick != 0)
