"""Stage 3A reset-time distributions and commands. No dependency on a simulator."""

from dataclasses import dataclass, field
import math
from typing import NamedTuple

import torch


LOCO, UP, DOWN = range(3)
NATURAL, NEAR, REF = range(3)
GROUND, PLATFORM, EDGE = range(3)
WALK, STOP, LEFT, RIGHT = range(4)


@dataclass
class TransitionRewards:
    # Rates in reward/second, except for the bounded increments and one-shot events below.
    linear: float = 1.
    angular: float = .5
    tracking_std: float = .5
    prepare_scale: float = .20
    core_scale: float = 0.
    action_rate: float = -.01
    limits: float = -2.
    power: float = -.0005
    time: float = -.15
    approach: float = 1.
    match: float = 1.5
    touch: float = .5
    lift: float = 1.5
    foot_up: float = 1.
    exit: float = .25
    land: float = .75
    recover: float = 3.
    success: float = 4.
    failure: float = -5.


@dataclass
class TransitionSettings:
    loco_fractions: tuple = (.50, .25, .25)
    starts: tuple = ((.50, .25, .25), (.70, .15, .15), (.85, .05, .10))
    distances: tuple = ((2., 2.7, 1.05, 1.45), (1.2, 1.8, .55, .85))
    speeds: tuple = ((.6, .9), (.5, 1.), (.4, 1.2))
    lateral_m: tuple = (.05, .10, .15)
    yaw_deg: tuple = (3., 6., 10.)
    stand_s: tuple = (.3, .6)
    post_fractions: tuple = (.5, .25, .125, .125)
    edge_start: tuple = (.45, .9)
    platform_hold_s: tuple = (.8, 1.3)
    platform_margin: float = .34
    ref_xy_noise: float = .02
    ref_joint_noise: float = .025
    fixed_levels: tuple = (-1, -1)  # up, down. -1 = automatic, otherwise 0/1/2
    promotion_window: int = 256
    thresholds: tuple = (.40, .65)
    prepare_m: tuple = (1.1, .85)
    timeout_s: tuple = (8., 10., 9.)
    follow_s: float = 1.2
    turn_s: float = 1.8
    turn_command_s: float = math.pi / 2
    ramp_s: float = .4
    tail_s: float = .5
    walking_support_s: float = .16
    max_exit_speed: float = 1.65
    max_flight_s: float = .34
    body_contact_n: float = 30.
    rewards: TransitionRewards = field(default_factory=TransitionRewards)


def fixed_groups(ids, fractions):
    """Interleave replicas in blocks of 20. Allocation is independent of episode duration."""
    # Spread incomplete blocks through the entire distribution as well.
    slot = ((ids * 7) % 20 + .5) / 20
    return (slot >= fractions[0]).long() + (slot >= sum(fractions[:2])).long()


class Starts(NamedTuple):
    source: torch.Tensor
    level: torch.Tensor
    loco_type: torch.Tensor
    post: torch.Tensor
    distance: torch.Tensor
    lateral: torch.Tensor
    yaw: torch.Tensor
    vx: torch.Tensor
    wait: torch.Tensor


class StartSampler:
    """All tables live on the simulation device. Each reset samples only the selected rows."""

    def __init__(self, cfg, device, dt):
        self.cfg, self.dt = cfg, dt
        def table(values):
            return torch.tensor(values, device=device, dtype=torch.float32)
        self.starts = table(cfg.starts).cumsum(-1)
        self.speeds = table(cfg.speeds)
        self.distances = table(cfg.distances)
        self.yaw = table(cfg.yaw_deg).deg2rad()
        self.lateral = table(cfg.lateral_m)
        self.post = table(cfg.post_fractions).cumsum(0)
        self.surfaces = table(cfg.loco_fractions).cumsum(0)

    def sample(self, group, levels):
        cfg = self.cfg
        u = torch.rand((len(group), 9), device=group.device)
        loco, down = group == LOCO, group == DOWN
        level = levels[down.long()]
        source = (u[:, :1] >= self.starts[level, :2]).sum(1).masked_fill(loco, NATURAL)
        surface = (u[:, 1:2] >= self.surfaces[:2]).sum(1).masked_fill(~loco, GROUND)
        post = (u[:, 2:3] >= self.post[:3]).sum(1).masked_fill(group != UP, WALK)
        lo, hi, close_lo, close_hi = self.distances[down.long()].unbind(1)
        distance = torch.where(source == NEAR, torch.lerp(close_lo, close_hi, u[:, 3]),
                               torch.lerp(lo, hi, u[:, 3]))
        edge_distance = cfg.edge_start[0] + u[:, 3] * (cfg.edge_start[1] - cfg.edge_start[0])
        distance = torch.where(loco, torch.where(surface == EDGE, edge_distance, 1.25 + .5 * u[:, 3]), distance)
        lateral = (2 * u[:, 4] - 1) * torch.where(loco, .25, self.lateral[level])
        yaw = (2 * u[:, 5] - 1) * torch.where(loco, math.pi, self.yaw[level])
        low, high = self.speeds[level].unbind(1)
        vx = torch.where((level == 0) & (u[:, 6] < .5), .8, torch.lerp(low, high, u[:, 7]))
        wait = cfg.stand_s[0] + u[:, 8] * (cfg.stand_s[1] - cfg.stand_s[0])
        ticks = torch.round(wait / self.dt).long() * (~loco & (source == NATURAL))
        return Starts(source, level, surface, post, distance, lateral, yaw, vx, ticks)


def platform_plan(command, edge, yaw):
    """Convert Fusion draws to a local-edge plan. Edge trials have no outward intent."""
    c, s = yaw.cos(), yaw.sin()
    vx, vy, wz = command.unbind(1)
    local = torch.stack((c * vx - s * vy, s * vx + c * vy, wz), 1)
    u = torch.rand((len(edge), 3), device=yaw.device)
    mode = (u[:, 0] * 4).long()
    sign = torch.where(u[:, 1] < .5, -1., 1.)
    speed = .25 + .35 * u[:, 2]
    # Stop, tangent, pivot and retreat, defined relative to the actual edge.
    safe = torch.stack((-(mode == 3).float() * speed, (mode == 1) * sign * speed, (mode == 2) * sign), 1)
    return torch.where(edge[:, None], safe, local)


def platform_command(plan, xy, yaw, remaining, margin, edge, forward_limit=1.5):
    """Keep the requested trajectory inside the 3x3 top and reproject through the live heading."""
    # The platform occupies local x in [-3,0] and y in [-1.5,1.5].
    x, y = xy.unbind(1)
    room = 1.5 - margin
    horizon = remaining.clamp_min(.45)
    vx, vy, wz = plan.unbind(1)
    nx = torch.minimum(vx, (-margin - x).clamp_min(0.) / horizon)
    nx = torch.maximum(nx, (margin - 3. - x).clamp_max(0.) / horizon)
    nx = torch.where(edge, nx.clamp_max(0.), nx)
    ny = torch.minimum(vy, (room - y).clamp_min(0.) / horizon)
    ny = torch.maximum(ny, (-room - y).clamp_max(0.) / horizon)
    c, s = yaw.cos(), yaw.sin()
    bx, by = c * nx + s * ny, c * ny - s * nx
    # Scale both components together so a lateral cap cannot turn a tangent into a crossing.
    scale = torch.maximum(torch.maximum(-bx, by.abs()) / .7, bx / forward_limit).clamp_min(1.)
    return torch.stack((bx / scale, by / scale, wz), 1)
