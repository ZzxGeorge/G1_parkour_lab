"""Stage 3 V3.3-A.1: replace only a fraction of Ground episode openings."""

from copy import deepcopy
import math

import torch
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.transition_sampling import GROUND
from instinct_rl.composable_parkour.v33a1_commands import LongCommandCoverage

from .composable_v32_velocity import V32CommandsCfg, V32Velocity


class V33A1Velocity(V32Velocity):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage.command_stats = LongCommandCoverage(self)
        opt = self.stage.v3.long_straight
        if len(opt.probabilities) != 3 or min(opt.probabilities) < 0 or not math.isclose(sum(opt.probabilities), 1.):
            raise ValueError("Expected three Ground episode probabilities summing to one.")
        if not 0 <= opt.anchor_fraction <= 1 or not 0 <= opt.forward_turn_fraction <= 1:
            raise ValueError("Invalid anchor or forward-turn probability.")
        self._long_anchors = self.vel_command_b.new_tensor(opt.anchors)
        self._straight_ticks = tuple(round(t / env.step_dt) for t in opt.duration_s)
        self._turn_ticks = tuple(round(t / env.step_dt) for t in opt.turn_s)
        if any(not 1 <= lo <= hi for lo, hi in (self._straight_ticks, self._turn_ticks)):
            raise ValueError("Expected positive segment durations.")
        self._next_vx = torch.zeros_like(self.time_left)
        self._next_ticks = torch.zeros_like(self.group)

    @staticmethod
    def _draw_ticks(bounds, remaining, u):
        # Uniform on whole control steps, including the longest feasible duration.
        lo, hi = bounds
        return lo + (u * (remaining - lo + 1).clamp(1, hi - lo + 1)).long()

    def _apply_sequence(self, env_ids, ordinary, group, reset, r):
        # This hook runs only at a real clock boundary. Identical consecutive
        # velocity samples still begin different drift windows.
        s = self.stage
        s.segment_changed[env_ids] |= s.loco[env_ids]
        opt = s.v3.long_straight
        ground = s.loco[env_ids] & (s.loco_type[env_ids] == GROUND)
        remaining = s.deadline[env_ids] - s.tick[env_ids]
        original, pure, _ = opt.probabilities
        opening = ground & reset & (remaining >= self._straight_ticks[0])
        # r[:, 3] is independent of the inherited sequence draw in column 2.
        straight = opening & (r[:, 3] >= original) & (r[:, 3] < original + pure)
        turn = opening & (r[:, 3] >= original + pure) & (remaining >= self._straight_ticks[0] + self._turn_ticks[0])

        # Reuse Fusion's integer clock: sequence=-1 keeps these outside A-E,
        # segment 0 is a turn, 1 its straight continuation or a pure start.
        follow = ground & ~reset & (self.sequence[env_ids] < 0) & (self.segment[env_ids] == 0)
        active = straight | turn | follow
        r[:, 2].masked_fill_(active, 1.)  # no A-E start until the prefix has ended
        super()._apply_sequence(env_ids, ordinary, group, reset, r)

        u = torch.rand((7, len(env_ids)), device=self.device)
        turn_ticks = self._draw_ticks(self._turn_ticks, remaining - self._straight_ticks[0], u[0])
        ticks = self._draw_ticks(self._straight_ticks, remaining - turn * turn_ticks, u[1])
        anchor = self._long_anchors[(u[2] * len(opt.anchors)).long()]
        speed = opt.speed[0] + u[3] * (opt.speed[1] - opt.speed[0])
        vx = torch.where(r[:, 4] < opt.anchor_fraction, anchor, speed)
        # Reserve the entire straight segment before the turn starts.
        vx = torch.where(follow, self._next_vx[env_ids], vx)
        ticks = torch.where(follow, self._next_ticks[env_ids], ticks)
        self._next_vx[env_ids] = vx
        self._next_ticks[env_ids] = ticks

        pivot = turn & (u[4] >= opt.forward_turn_fraction)
        magnitude = opt.turn_rate[0] + u[5] * (opt.turn_rate[1] - opt.turn_rate[0])
        wz = magnitude * torch.where(u[6] < .5, -1., 1.)
        cmd = torch.stack((vx * ~pivot, torch.zeros_like(vx), wz * turn), 1)
        count = torch.where(turn, turn_ticks, ticks)
        kind = torch.where(pivot, 2, torch.where(turn, 8, 1))  # pivot, forward_turn, forward
        self.segment[env_ids] = torch.where(active, (~turn).long(), self.segment[env_ids])
        self.duration_steps[env_ids] = torch.where(active, count, self.duration_steps[env_ids])
        self.time_left[env_ids] = torch.where(active, count * self._env.step_dt, self.time_left[env_ids])
        self.vel_command_b[env_ids] = torch.where(active[:, None], cmd, self.vel_command_b[env_ids])
        self.group[env_ids] = torch.where(active, kind, self.group[env_ids])
        self.is_standing_env[env_ids] = self.group[env_ids] == 0


@configclass
class V33A1CommandsCfg:
    base_velocity = deepcopy(V32CommandsCfg().base_velocity)
    base_velocity.class_type = V33A1Velocity
