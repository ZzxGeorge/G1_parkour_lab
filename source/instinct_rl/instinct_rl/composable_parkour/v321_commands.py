"""One reset-time plan per skill attempt. No commands are redrawn on observation reads."""

from dataclasses import dataclass, field

import torch

from .transition_sampling import REF
from .v3_commands import CORE_NAMES, MULTI, RELEASE, TURN, WITHDRAW, V3CommandCfg, V3Commands
from .v321_arc import approach_geometry


METHOD_NAMES = ("straight", "forward_side", "forward_turn", "mixed")
# Preserve MULTI=5 for V3 statistics and command timing.
PLAN_NAMES = CORE_NAMES + ("forward_turn", "forward_side", "mixed")
FORWARD_TURN, FORWARD_SIDE, MIXED = range(6, 9)


@dataclass
class V321CommandCfg(V3CommandCfg):
    method_probs: tuple = (.60, .10, .20, .10)
    core_probs: dict = field(default_factory=lambda: dict(
        hold=.35, stop=.15, backward=.05, side=.05, turn=.05, multi=.05,
        forward_turn=.15, forward_side=.05, mixed=.10,
    ))
    yaw_limit: float = 1.57
    yaw_full_scale_probability: float = .05  # total, split equally between both signs
    lateral_speed: tuple = (.05, .20)
    mixed_vx: tuple = (-.30, 1.20)
    mixed_vy: tuple = (-.40, .40)
    arc_duration_s: tuple = (.30, .60)
    arc_angle_deg: float = 40.
    path_half_width_m: float = 1.25
    hand_switch_probability: float = .50
    hand_fallback_fraction: float = .40


def sample_yaw(u, cfg):
    """Map the outer p/2 tails to ±limit and stretch the middle uniformly."""
    p = cfg.yaw_full_scale_probability
    if not 0. <= p <= 1.:
        raise ValueError("yaw_full_scale_probability must be in [0, 1].")
    if p == 1.:
        return torch.where(u < .5, -cfg.yaw_limit, cfg.yaw_limit)
    return ((2. * u - 1.) / (1. - p)).clamp(-1., 1.) * cfg.yaw_limit


def draw_range(bounds, u):
    return bounds[0] + u * (bounds[1] - bounds[0])


def mixed_command(u, cfg):
    return torch.stack((draw_range(cfg.mixed_vx, u[0]), draw_range(cfg.mixed_vy, u[1]),
                        sample_yaw(u[2], cfg)), 1)


def yaw_counts(value, mask, limit):
    # Count random choices, never their holding time or reused/reversed values.
    return torch.stack((mask.sum(), (mask & (value == limit)).sum(), (mask & (value == -limit)).sum()))


def yaw_metrics(scope, counts):
    prefix = f"V321/yaw/{scope}/"
    total, positive, negative = counts.unbind()
    return {prefix + "draws": total, prefix + "positive_draws": positive, prefix + "negative_draws": negative,
            prefix + "positive_fraction": positive / total.clamp_min(1),
            prefix + "negative_fraction": negative / total.clamp_min(1)}


class V321Commands(V3Commands):
    @staticmethod
    def _core_probabilities(cfg):
        return tuple(cfg.core_probs[key] for key in PLAN_NAMES)

    def __init__(self, cfg, stage):
        super().__init__(cfg, stage)
        for probs in (self._core_probabilities(cfg), cfg.method_probs):
            if min(probs) < 0 or abs(sum(probs) - 1.) > 1.e-6:
                raise ValueError("Approach and CORE probabilities must each sum to one.")
        self.method_cdf = stage.vx.new_tensor(cfg.method_probs).cumsum(0)[:-1]
        self.method = torch.zeros_like(stage.tick)
        self.multi_kind = torch.zeros_like(stage.tick)
        self.composite = torch.zeros_like(stage.entry_command)
        self.second = torch.zeros_like(self.composite)
        self.join_x = torch.zeros_like(stage.vx)
        self.on_arc = torch.zeros_like(stage.loco)
        self.arc_fallback = torch.zeros_like(stage.loco)
        self.at_hand = torch.zeros_like(stage.loco)
        self.draw_counts = stage.tick.new_zeros((2, 3))

    def draw(self, ids, starts):
        """Called by the reset event before writing the pose, including partial resets."""
        s, cfg = self.stage, self.cfg
        u = torch.rand(7, len(ids), device=ids.device)
        self._assign_plans(ids, u)
        cross = self.requires_cross[ids]
        method = (u[2, :, None] >= self.method_cdf).sum(1).masked_fill(~cross, 0)
        self.method[ids] = method
        vy = draw_range(cfg.lateral_speed, u[3]) * torch.where(u[4] < .5, -1., 1.)
        turning = method >= 2
        wz = sample_yaw(u[5], cfg)
        self.draw_counts[0].add_(yaw_counts(wz, turning, cfg.yaw_limit))
        command = torch.stack((starts.vx, vy * (method % 2), wz * turning), 1)
        self.composite[ids] = command

        active = (method != 0) & (starts.source != REF)
        planned, join, fallback = self._plan_approach(ids, starts, command, active, u[6])
        self.join_x[ids] = join
        self.on_arc[ids] = ~active | (join <= -starts.distance + 1.e-5)
        self.arc_fallback[ids] = fallback
        return planned

    def _plan_approach(self, ids, starts, command, active, sample):
        return approach_geometry(starts, self.stage.trigger_distance[ids], command, active, self.cfg, sample)

    def reset(self, ids):
        # Reuse the intent and plan already chosen by draw(). The actual start
        # distance is now known even for the REF rows initialized from the cache.
        s, cfg = self.stage, self.cfg
        u = torch.rand(20, len(ids), device=ids.device)
        self._reset_timing(ids, u)
        kind, entry = self.kind[ids], self.composite[ids]
        vx, vy, wz = entry.unbind(1)
        rise = kind == FORWARD_TURN
        side = kind == FORWARD_SIDE
        multi = kind == MULTI
        turning = wz != 0.
        # 0 backward -> stop, 1 release yaw -> stop, 2 reverse -> straight,
        # 3 add yaw -> reverse. The last two never interrupt forward motion.
        mode = torch.where(turning, (3*u[0]).long(), 3*(u[0] >= .5).long())
        self.multi_kind[ids] = mode
        release, reverse, add = (multi & (mode == i) for i in (1, 2, 3))
        yaw = sample_yaw(u[1], cfg)
        lateral = draw_range(cfg.lateral_speed, u[12]) * torch.where(u[13] < .5, -1., 1.)
        cmd = self.change[ids]
        cmd[:, 0] = torch.where(rise | side | release | reverse | add, vx, cmd[:, 0])
        cmd[:, 1] = torch.where(side, lateral, torch.where(release | reverse, vy, cmd[:, 1]))
        cmd[:, 2] = torch.where((kind == TURN) | rise | add, yaw, -wz * reverse)
        self.change[ids] = torch.where((kind == MIXED)[:, None], mixed_command(u[14:17], cfg), cmd)
        self.second[ids] = torch.stack((vx * (reverse | add), vy * reverse, -yaw * add), 1)

        # Align some straight -> forward-turn switches with real hand support.
        # No hand contact still gives a deterministic early fallback time.
        hand = s.up[ids] & rise & (self.method[ids] == 0) & (u[17] < cfg.hand_switch_probability)
        self.at_hand[ids] = hand
        early = (s.core_duration[ids] * cfg.hand_fallback_fraction).round().long().clamp_min(1)
        self.switch_step[ids] = torch.where(hand, early, self.switch_step[ids])

        withdrawal = (self.approach[ids] == WITHDRAW) & (self.withdraw_kind[ids] == TURN)
        self.withdraw[ids, 2] = sample_yaw(u[18], cfg) * withdrawal
        post = ((kind == RELEASE) | multi) & (self.change_after[ids] >= 1)
        self.after[ids, 2] = sample_yaw(u[19], cfg) * post
        self.draw_counts[0].add_(yaw_counts(self.withdraw[ids, 2], withdrawal & ~s.loco[ids], cfg.yaw_limit))
        draws = self.requires_cross[ids] & ((kind == TURN) | rise | add | (kind == MIXED))
        self.draw_counts[1].add_(yaw_counts(self.change[ids, 2], draws, cfg.yaw_limit))

    def update(self):
        super().update()
        s = self.stage
        self.on_arc |= s.xy[:, 0] >= self.join_x
        # This runs after recording the outgoing command and before the next one.
        first = self.at_hand & s.core & (s.stats.first_contact[0] == s.tick) & (s.core_ticks < self.switch_step)
        self.switch_step.copy_(torch.where(first, s.core_ticks, self.switch_step))

    def _approach_velocity(self):
        s = self.stage
        use = self.on_arc | (s.xy[:, 0] >= self.join_x)
        cmd = torch.where(use[:, None], self.composite, torch.stack((s.vx, 0.*s.vx, 0.*s.vx), 1))
        return cmd * (s.tick >= s.wait)[:, None]

    def _second_velocity(self, current, released):
        return torch.where(released[:, None], self.second, current)

    def metrics(self):
        counts = self.draw_counts.clone()
        self.draw_counts.zero_()
        return {**yaw_metrics("approach", counts[0]), **yaw_metrics("core", counts[1])}
