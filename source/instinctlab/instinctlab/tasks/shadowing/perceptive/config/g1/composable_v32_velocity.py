"""V3.2 ordinary commands and repeatable Ground sequences on the Fusion clock."""

import math

import torch
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.transition_sampling import GROUND
from instinct_rl.composable_parkour.v32_commands import CommandCoverage, V32CommandCfg
from instinctlab.tasks.locomotion.mdp.amp_commands import GROUPS

from .composable_v3_cfg import V3Velocity
from .composable_velocity import ComposableVelocityCfg


class V32Velocity(V3Velocity):
    group_names = GROUPS + ("forward_turn",)
    tracking_ranges = ((-.7, 1.2), (-.7, .7), (-1.57, 1.57))

    def __init__(self, cfg, env):
        opt = self.options = env.transition.v3.loco
        # The checkpointed V3.2 settings take precedence over the parent term defaults.
        cfg.group_probabilities = opt.group_probabilities
        cfg.rel_standing_envs = opt.group_probabilities[0]
        cfg.resampling_time_range = cfg.final_resampling_time_range = opt.hold_s
        cfg.sequence_fraction = opt.sequence_fraction
        super().__init__(cfg, env)
        self.stage.command_stats = CommandCoverage(self)
        for p in (opt.forward_probabilities, opt.sequence_probabilities):
            if len(p) != 5 or min(p) < 0 or not math.isclose(sum(p), 1.):
                raise ValueError("Expected five probabilities summing to one.")
        if not (0 <= opt.repeat_fraction <= 1 and 0 <= opt.fast_turn_fraction <= 1):
            raise ValueError("Repeat and fast-turn fractions must be in [0, 1].")
        if not env.step_dt <= opt.turn_segment_s[0] <= opt.turn_segment_s[1]:
            raise ValueError("Invalid D/E segment durations.")
        tensor = self.vel_command_b.new_tensor
        self._forward_cdf = tensor(opt.forward_probabilities).cumsum(0)[:-1]
        self._forward_bins = tensor(opt.forward_intervals)
        self._anchors = tensor(opt.forward_anchors)
        self._turn_ranges = tensor(opt.turn_ranges)
        self._seq_cdf = tensor(opt.sequence_probabilities).cumsum(0)[:-1]
        # Extend Fusion's A/B/C tables. Padding is excluded when budgeting a plan.
        de = self.group.new_tensor(((1, 8, 1, -1, -1), (1, 8, 8, 1, -1)))
        self._plans = torch.cat((self._plans, de))
        self._lengths = torch.cat((self._lengths, self.group.new_tensor((3, 4))))
        bounds = (tensor(opt.turn_segment_s) / env.step_dt).round().long()
        self._durations = torch.cat((self._durations, bounds.expand(2, 5, 2)))
        self._counts = self.group.new_zeros((self.num_envs, 5))
        self._curve = self.vel_command_b.new_zeros((self.num_envs, 2))

    def _resample_command(self, env_ids):
        # Keep Fusion's ordinary stand, pivot, adjust, mixed and directional draws.
        super()._resample_command(env_ids)
        group = self.group[env_ids]
        u, v, q, r, sign = torch.rand((5, len(env_ids)), device=self.device)
        slot = torch.bucketize(u, self._forward_cdf, right=True)
        low, high = self._forward_bins[slot.clamp_max(3)].unbind(1)
        anchor = self._anchors[(v * len(self._anchors)).long()]
        forward = torch.where(slot == 4, anchor, torch.lerp(low, high, v))

        lo, hi, slow, fast = self._turn_ranges[(q < self.options.fast_turn_fraction).long()].unbind(1)
        yaw = torch.lerp(slow, fast, r) * torch.where(sign < .5, -1., 1.)
        turn = group == 8
        cmd = self.vel_command_b[env_ids]
        cmd[:, 0] = torch.where(group == 1, forward, torch.where(turn, torch.lerp(lo, hi, v), cmd[:, 0]))
        cmd[:, 1].masked_fill_(turn, 0.)
        cmd[:, 2] = torch.where(turn, yaw, cmd[:, 2])
        self.vel_command_b[env_ids] = cmd

    def _start_plans(self, ids):
        # Sample all durations first. Never start a plan that needs a longer episode.
        u = torch.rand((9, len(ids)), device=self.device)
        seq = torch.bucketize(u[0], self._seq_cdf, right=True)
        low, high = self._durations[seq].unbind(-1)
        counts = low + (u[1:6].T * (high - low + 1)).long()
        counts.masked_fill_(self._plans[seq] < 0, 0)
        fits = counts.sum(1) <= self.stage.deadline[ids] - self.stage.tick[ids]
        self._counts[ids] = counts
        self.sequence[ids] = torch.where(fits, seq, -1)
        self.segment[ids] = torch.where(fits, 0, -1)
        self.mirror[ids] = u[6] < .5
        lo, hi, slow, fast = self.options.turn_ranges[1]
        self._curve[ids, 0] = lo + (hi - lo) * u[7]
        self._curve[ids, 1] = (slow + (fast - slow) * u[8]) * torch.where(u[6] < .5, -1., 1.)

    def _apply_sequence(self, env_ids, ordinary, group, reset, r):
        stage = self.stage
        ground = stage.loco[env_ids] & (stage.loco_type[env_ids] == GROUND)
        seq, next_seg = self.sequence[env_ids], self.segment[env_ids] + 1
        ongoing = ground & ~reset & (seq >= 0) & (next_seg < self._lengths[seq])
        self.sequence[env_ids] = torch.where(ongoing, seq, -1)
        self.segment[env_ids] = torch.where(ongoing, next_seg, -1)
        p = torch.where(reset, self.options.sequence_fraction, self.options.repeat_fraction)
        start = env_ids[ground & ~ongoing & (r[:, 2] < p)]
        if len(start):
            self._start_plans(start)

        seq, seg = self.sequence[env_ids], self.segment[env_ids]
        active = seq >= 0
        count = self._counts[env_ids, seg]
        self.duration_steps[env_ids] = torch.where(active, count, 0)
        self.time_left[env_ids] = torch.where(active, count * self._env.step_dt, self.time_left[env_ids])

        kind = self._plans[seq, seg]
        lateral = (kind == 6) | (kind == 7)
        kind = torch.where(lateral & self.mirror[env_ids], 13 - kind, kind)

        def draw(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * r[:, 6]

        linear = draw(self.cfg.sequence_direction_speed)
        pivot = draw(self.cfg.sequence_yaw_speed) * torch.where(r[:, 7] < .5, -1., 1.)
        vx, yaw = self._curve[env_ids].unbind(1)
        # A/B/C use Fusion's per-segment magnitudes. D/E hold W throughout,
        # and only the second turn of E reverses the shared yaw rate.
        command = torch.stack((
            torch.where(seq >= 3, vx, (kind == 1) * draw(self.cfg.sequence_forward_speed) - (kind == 5) * linear),
            (kind == 6) * linear - (kind == 7) * linear,
            (kind == 2) * pivot + (kind == 8) * torch.where(seg == 2, -yaw, yaw),
        ), 1)
        self.vel_command_b[env_ids] = torch.where(active[:, None], command, ordinary)
        self.group[env_ids] = torch.where(active, kind, group)
        self.is_standing_env[env_ids] = self.group[env_ids] == 0


@configclass
class V32CommandsCfg:
    base_velocity = ComposableVelocityCfg(
        class_type=V32Velocity,
        group_probabilities=V32CommandCfg.group_probabilities,
        rel_standing_envs=V32CommandCfg.group_probabilities[0],
        ranges=ComposableVelocityCfg.Ranges(
            lin_vel_x=V32Velocity.tracking_ranges[0], lin_vel_y=V32Velocity.tracking_ranges[1],
            ang_vel_z=V32Velocity.tracking_ranges[2],
        ),
    )
