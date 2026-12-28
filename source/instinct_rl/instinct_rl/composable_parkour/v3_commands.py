"""V3 skill-command schedules for training only. Every random choice is made at reset."""

from dataclasses import dataclass

import torch


APPROACH_NAMES = ("forward", "stop", "restart", "withdraw")
CORE_NAMES = ("hold", "stop", "backward", "side", "turn", "multi")
FORWARD, STOP, RESTART, WITHDRAW = range(4)
HOLD, RELEASE, BACKWARD, SIDE, TURN, MULTI = range(6)


@dataclass
class V3CommandCfg:
    approach_probs: tuple = (.70, .10, .10, .10)
    core_probs: tuple = (.40, .25, .10, .10, .10, .05)
    cancel_margin_m: tuple = (.15, .42)
    pause_s: tuple = (.45, .85)
    backward_mps: float = .30
    side_mps: float = .40
    yaw_rps: float = 1.
    back_hold_s: tuple = (.30, .45)
    post_change_probability: float = .20
    post_change_s: tuple = (.55, .80)


class V3Commands:
    """Body-frame commands indexed by episode time before commitment and CORE time after."""

    def __init__(self, cfg, stage):
        self.cfg, self.stage = cfg, stage
        self.approach_cdf = stage.vx.new_tensor(cfg.approach_probs).cumsum(0)[:-1]
        self.core_cdf = stage.vx.new_tensor(self._core_probabilities(cfg)).cumsum(0)[:-1]
        self.approach = torch.zeros_like(stage.tick)
        self.kind = torch.zeros_like(stage.tick)
        self.withdraw_kind = torch.zeros_like(stage.tick)
        self.cancel_tick = torch.full_like(stage.tick, -1)
        self.cancel_distance = torch.zeros_like(stage.vx)
        self.pause = torch.zeros_like(stage.tick)
        self.switch_step = torch.full_like(stage.tick, -1)
        self.second_step = torch.full_like(stage.tick, -1)
        self.change_after = torch.zeros_like(stage.tick)
        self.back_hold = torch.zeros_like(stage.tick)
        self.cancelled = torch.zeros_like(stage.up)
        self.requires_cross = torch.zeros_like(stage.up)
        self.withdraw = torch.zeros_like(stage.entry_command)
        self.change = torch.zeros_like(stage.entry_command)
        self.after = torch.zeros_like(stage.entry_command)

    @staticmethod
    def _core_probabilities(cfg):
        return cfg.core_probs

    def _assign_plans(self, ids, u):
        approach = (u[0, :, None] >= self.approach_cdf).sum(1)
        kind = (u[1, :, None] >= self.core_cdf).sum(1)
        self.approach[ids], self.kind[ids] = approach, kind
        self.requires_cross[ids] = ~self.stage.loco[ids] & ((approach == FORWARD) | (approach == RESTART))

    def reset(self, ids):
        u = torch.rand((12, len(ids)), device=self.stage.vx.device)
        self._assign_plans(ids, u)
        self._reset_timing(ids, u)

    def _reset_timing(self, ids, u):
        s, cfg = self.stage, self.cfg
        approach, kind = self.approach[ids], self.kind[ids]

        def draw(bounds, sample):
            lo, hi = bounds
            return lo + sample * (hi - lo)

        def ticks(bounds, sample):
            return (draw(bounds, sample) / s.dt).round().long().clamp_min(1)

        # The original DOWN reference starts just 0.13 m outside its trigger.
        # Cancel before the trigger even on these short approaches.
        trigger = s.trigger_distance[ids]
        room = (s.start_distance[ids] - trigger).clamp_min(0.)
        self.cancel_distance[ids] = trigger + torch.minimum(draw(cfg.cancel_margin_m, u[2]), .8 * room)
        self.cancel_tick[ids] = -1
        self.cancelled[ids] = False
        self.pause[ids] = ticks(cfg.pause_s, u[3])
        direction = torch.where(u[4] < .5, -1., 1.)
        withdraw = BACKWARD + (u[5] * 3).long()
        self.withdraw_kind[ids] = withdraw
        self.withdraw[ids] = torch.stack((
            -cfg.backward_mps * (withdraw == BACKWARD),
            cfg.side_mps * direction * (withdraw == SIDE),
            cfg.yaw_rps * direction * (withdraw == TURN),
        ), 1) * (approach == WITHDRAW)[:, None]

        # At t=0 the student must still receive the entry command. A multi
        # trial presses backward in the first half and releases it in the second.
        duration = s.core_duration[ids]
        first = 1 + (u[6] * (duration - 1) * torch.where(kind == MULTI, .45, 1.)).long()
        second = ((.55 + .4 * u[7]) * duration).long()
        self.switch_step[ids] = first.masked_fill(kind == HOLD, -1)
        self.second_step[ids] = second.masked_fill(kind != MULTI, -1)
        self.change[ids] = torch.stack((
            -cfg.backward_mps * ((kind == BACKWARD) | (kind == MULTI)),
            cfg.side_mps * direction * (kind == SIDE),
            cfg.yaw_rps * direction * (kind == TURN),
        ), 1)

        # Short backward holds leave space at the freshly crossed edge. Some
        # other trials change again later, never at the recovery boundary.
        self.back_hold[ids] = ticks(cfg.back_hold_s, u[8])
        self.change_after[ids] = ticks(cfg.post_change_s, u[9]).masked_fill(
            u[10] >= cfg.post_change_probability, -1)
        self.after[ids, 2] = torch.where(u[11] < .5, -cfg.yaw_rps, cfg.yaw_rps) * (
            (kind == RELEASE) | (kind == MULTI))

    def update(self):
        """Latch a cancelled approach once per step, after advancing the physical pose."""
        s = self.stage
        first = ((self.approach != FORWARD) & ~s.loco & ~s.started & (self.cancel_tick < 0)
                 & (s.tick >= s.wait) & (-s.xy[:, 0] <= self.cancel_distance))
        self.cancel_tick.copy_(torch.where(first, s.tick, self.cancel_tick))
        restart = (self.approach == RESTART) & (s.tick - self.cancel_tick >= self.pause)
        self.cancelled.copy_((self.cancel_tick >= 0) & ~restart & ~s.started)

    def _approach_velocity(self):
        s = self.stage
        forward = torch.zeros_like(self.withdraw)
        forward[:, 0] = s.vx * (s.tick >= s.wait)
        return forward

    def _second_velocity(self, current, released):
        return current.masked_fill_(released[:, None], 0.)

    def command(self):
        """Read without advancing the plan, including during partial environment resets."""
        s = self.stage
        # Withdrawals are sampled in the edge frame. Even when the robot is
        # yawed, a tangent command must have no positive crossing projection.
        nx, ny, wz = self.withdraw.unbind(1)
        c, sn = s.heading.cos(), s.heading.sin()
        withdraw = torch.stack((c*nx + sn*ny, c*ny - sn*nx, wz), 1)
        approach = torch.where(self.cancelled[:, None], withdraw, self._approach_velocity())

        # The recovery step consumes the command at core_ticks-1. Freeze the
        # script there so any pending CORE switches cannot override that input.
        k = s.core_ticks - s.recovered.long()
        changed = (self.switch_step >= 1) & (k >= self.switch_step)
        released = (self.second_step >= 1) & (k >= self.second_step)
        current = torch.where(changed[:, None], self.change, s.entry_command)
        current = self._second_velocity(current, released)

        backward = current[:, 0] < 0.
        change = (self.change_after >= 1) & (s.post_ticks >= self.change_after) & ~backward
        current = torch.where((s.recovered & change)[:, None], self.after, current)
        current.masked_fill_((s.recovered & backward & (s.post_ticks >= self.back_hold))[:, None], 0.)
        return torch.where(s.started[:, None], current, approach)
