"""Step35 command schedules, reusing the C.2 twist sampler and feasibility test."""

from dataclasses import replace

import torch

from .transition_sampling import REF, Starts
from .v3_commands import FORWARD, HOLD, MULTI, RELEASE, STOP, TURN, V3Commands
from .v321_arc import approach_geometry
from .v321_commands import FORWARD_TURN, V321Commands
from .v33c2_commands import SOLE, fits_follow


class StepCommands(V321Commands):
    """One script per reset. Re-time it exactly once when the natural entry speed is known."""

    def __init__(self, cfg, stage):
        # Step35 must not depend on touching a hand to change command.
        super().__init__(replace(cfg, hand_switch_probability=0.), stage)
        self.ratio = torch.zeros_like(self.composite[:, :2])
        self.alternative = torch.zeros_like(self.composite)
        self.use_alternative = torch.zeros_like(stage.down)
        self.fits = stage.down.new_zeros(len(stage.down), 3)
        self.rows = torch.arange(len(stage.down), device=stage.down.device)

    def _plan_approach(self, ids, starts, command, active, sample):
        s = self.stage
        t = s.terrain
        width = torch.where(s.down[ids], .5*t.span[ids]-SOLE-t.offset[ids].abs(), self.cfg.path_half_width_m)
        return approach_geometry(starts, s.trigger_distance[ids], command, active, self.cfg, sample,
                                 half_width=width)

    def prepare(self, ids):
        s = self.stage
        zero = torch.zeros_like(ids)
        source = torch.where(s.entered[ids], REF, 0)
        starts = Starts(source, zero, zero, zero, s.start_distance[ids], zero.float(), zero.float(),
                        s.speed[ids], zero)
        plan = s.eval_plan
        if plan is None and not s.cfg.evaluation:
            starts = self.draw(ids, starts)
            # Full and RSI have no approach, hence no withdrawal or arc.
            ref = s.entered[ids]
            self.requires_cross[ids] |= ref
            self.approach[ids] = torch.where(ref, FORWARD, self.approach[ids])
            self.method[ids] = self.method[ids].masked_fill(ref, 0)
            self.composite[ids, 1:] *= (~ref)[:, None]
        else:
            mode = zero if plan is None else plan.step_mode[ids]
            self.approach[ids] = torch.where(mode == 1, STOP, FORWARD)
            self.requires_cross[ids] = mode != 1
            self.kind[ids] = mode.new_tensor([HOLD, HOLD, RELEASE, TURN, FORWARD_TURN])[mode]
            self.composite[ids] = torch.stack((starts.vx, starts.yaw, starts.yaw), 1)
            self.on_arc[ids] = True
            self.method[ids] = 0
        super().reset(ids)
        self.use_alternative[ids] = False
        self.alternative[ids] = 0.
        if plan is not None or s.cfg.evaluation:
            self.cancel_distance[ids] = s.trigger_distance[ids] + .35
            self.change_after[ids] = -1
            self.change[ids] = 0.
            self.change[ids, 0] = starts.vx * (self.kind[ids] == FORWARD_TURN)
            self.change[ids, 2] = (1 - 2*(ids % 2)) * (self.kind[ids] >= TURN).float()
            self.ratio[ids] = .2
        else:
            self.alternative[ids, 2] = torch.where(torch.rand_like(starts.vx) < .5, 0.,
                                                    torch.where(torch.rand_like(starts.vx) < .5, -1., 1.))
            # Even a brief sidestep must fit the available width before withdrawal.
            t = s.terrain
            margin = (.5*t.span[ids] - SOLE - t.offset[ids].abs()).clamp_min(0.)
            cap = margin / s.cfg.follow_s
            self.withdraw[ids, 1] = self.withdraw[ids, 1].clamp(-cap, cap)
            self.ratio[ids] = torch.stack((self.switch_step[ids], self.second_step[ids]), 1) / s.core_duration[ids, None]
        self._follow_plan(ids)
        return starts

    def retime(self, ids):
        s = self.stage
        # Full UP retains its run-up command through frame 711. Hold or change
        # at early enough fractions to reach the post-switch state before recovery.
        duration = s.core_duration[ids]
        lead = (s.templates.frames[s.down[ids].long()] - s.start_index[ids]).clamp_min(0.)
        lead = (lead / (s.cache.source_fps * s.dt * s.alpha[ids])).ceil().long()
        length = duration - lead
        first, second = self.ratio[ids].unbind(1)
        switch = lead + (first*length).long().clamp_min(1).minimum((length*.60).long())
        release = lead + (second*length).long().minimum((length*.75).long())
        self.switch_step[ids] = switch.masked_fill(self.kind[ids] == HOLD, -1)
        self.second_step[ids] = release.masked_fill(self.kind[ids] != MULTI, -1)

    def _follow_plan(self, ids):
        s, t = self.stage, self.stage.terrain
        # Estimate the top footprint at the start of the UP support tail, not
        # the outcome of the current rollout. Mirroring changes only lateral y.
        group = s.group[ids]
        frame = s.cache.windows[group, 3].float()
        pose = s.cache.sample(group, frame, t.delta_h[ids], s.alpha[ids])
        local = torch.bmm((pose["base_pos_w"] - s.cache.edge_origin[group])[:, None],
                          s.cache.edge_basis[group]).squeeze(1)
        xy = local[:, :2].clone()
        xy[:, 1] += t.offset[ids]
        depth, span = t.depth[ids], t.span[ids]
        choices = torch.stack((self.composite[ids], self.change[ids], self.second[ids], self.alternative[ids]), 1)
        duration = torch.where(choices[:, :, 2].abs() >= .35, s.cfg.turn_s, s.cfg.follow_s)
        fits = fits_follow(choices, xy, torch.zeros_like(depth), depth, span, duration)
        self.fits[ids] = fits[:, :3] | s.down[ids, None]
        s.follow_available[ids] = s.down[ids] | fits[:, 3]

    def update(self):
        # Deliberately skip V321Commands' Climb58 hand-contact trigger.
        V3Commands.update(self)
        self.on_arc |= self.stage.xy[:, 0] >= self.join_x

    def resume_walking(self, recovered):
        s = self.stage
        k = s.local_steps - 1
        switched = (self.switch_step > 0) & (k >= self.switch_step)
        second = (self.second_step > 0) & (k >= self.second_step)
        slot = torch.where(second, 2, switched.long())
        self.use_alternative |= recovered & ~self.fits[self.rows, slot]
        current = self.command()
        length = torch.where(current[:, 2].abs() >= .35, s.turn_steps, s.follow_length)
        s.post_length.copy_(torch.where(recovered, length, s.post_length))
        return current

    def command(self):
        return torch.where(self.use_alternative[:, None], self.alternative, super().command())
