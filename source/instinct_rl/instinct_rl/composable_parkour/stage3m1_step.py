"""Step35 component of the joint PPO task. All indices are compact Step35 rows."""

from dataclasses import dataclass

import torch

from .clock import SupportLimits
from .mirror_motion import CONTROL_HZ
from .stage2m1_step import (LINKS, NATURAL, RSI, DistillationRsi, Stage2M1Step, StepSettings,
                           _features, _heading)
from .stage3m1_commands import StepCommands
from .stage3m1_tracking import StepTracking
from .step35_motion import source_clock
from .step35_rsi import Step35Rsi
from .v3_metrics import command_response
from .v33c2_stage3 import V33C2Settings


APPROACH, ALIGN, CORE, RECOVERY, FOLLOW = range(5)


@dataclass
class StepPPOSettings(StepSettings):
    source_fractions: tuple = (.15, .15, .70)
    trigger_m: tuple = (.719, .235)
    align_m: tuple = (1.35, .80)
    recovery_grace_s: float = .50
    tail_s: float = .25
    turn_s: float = 1.
    ankle_edge_alpha: float = .50


class _PpoRsi(Step35Rsi):
    # Balance sides independently for Full and RSI, as in 2M.1. Only the
    # four checkpointed ordinals and source bins persist across restarts.
    draw = DistillationRsi.draw


def entry_speed(history, count, command):
    """Oldest to newest, no padding bias even for a single measured control step."""
    available = torch.arange(10, 0, -1, device=count.device) <= count[:, None]
    old, recent = (history * available).view(-1, 2, 5).sum(2).unbind(1)
    new_mean = recent / count.clamp(1, 5)
    old_mean = old / (count - 5).clamp(1, 5)
    actual = torch.where(count > 5, .6*new_mean + .4*old_mean, new_mean)
    actual = torch.where(count > 0, actual, command)
    return actual, (.7*actual + .3*command).clamp(.4, 1.2)


class Stage3M1Step(Stage2M1Step):
    """One advance per physical action. Command and reference reads never tick the clock."""

    def __init__(self, down, cache, teacher_cfg, cfg=None, *, links=LINKS, v3=None):
        cfg = cfg or StepPPOSettings()
        super().__init__(down, cache, teacher_cfg, cfg, links=links)
        v3 = v3 or V33C2Settings()
        self.rsi = _PpoRsi(self.group, teacher_cfg.sampling, cache.contacts)
        self.tracker = StepTracking(links, v3.reference, down.device, cfg.ankle_edge_alpha)
        self.limits = SupportLimits()
        self.dt = 1. / CONTROL_HZ
        self.follow_length = round(CONTROL_HZ * cfg.follow_s)
        self.turn_steps = round(CONTROL_HZ * cfg.turn_s)
        self.tail = min(round(CONTROL_HZ * cfg.tail_s), self.follow_length)
        self.grace = round(CONTROL_HZ * cfg.recovery_grace_s)
        self.rows = torch.arange(len(down), device=down.device)
        self.align_distance = self.speed.new_tensor(cfg.align_m)[down.long()]
        self.threshold = self.speed.new_tensor(cfg.trigger_m)[down.long()]
        self._bool_fields += ("recovered", "reliable", "on_top", "no_history", "aux_before_first",
                              "aux_after_first", "changed")
        self._int_fields += ("phase", "recovery_ticks", "post_length", "valid_tail", "response_ticks",
                             "core_duration", "knee_ticks", "wrist_ticks", "cancel_response")
        self._float_fields += ("heading", "beta", "support_z", "cost", "entry_speed", "entry_actual",
                               "trigger_at")
        for key in self._bool_fields + self._int_fields + self._float_fields:
            if not hasattr(self, key):
                like = down.bool() if key in self._bool_fields else self.group if key in self._int_fields else self.speed
                setattr(self, key, torch.zeros_like(like))
        self.xy = self.speed.new_zeros(len(down), 2)
        self.entry_command = self.speed.new_zeros(len(down), 3)
        self.core_command = torch.zeros_like(self.entry_command)
        self.live_command = torch.zeros_like(self.entry_command)
        self.loads = torch.zeros_like(self.xy)
        # Bind the same live tensors that V3's reset-time command planner reads.
        self.vx, self.tick = self.speed, self.metrics.steps
        self.up, self.loco = ~self.down, torch.zeros_like(self.down)
        self.started, self.core_ticks, self.post_ticks = self.entered, self.local_steps, self.follow_steps
        self.wait = torch.zeros_like(self.tick)
        self.commands = StepCommands(v3.commands, self)

    @property
    def walking(self):
        return (self.phase <= ALIGN) | (self.phase == FOLLOW)

    @property
    def amp_gate(self):
        return (1. - .8*self.beta) * (self.walking & self.reliable)

    @property
    def walk_bc(self):
        scale = torch.where(self.phase == ALIGN, .5*(1.-self.beta), 1.)
        return scale * (self.walking & self.reliable)

    def _duration(self, ids):
        return ((self.end_index[ids] - self.start_index[ids]) /
                (self.cache.source_fps * self.dt * self.alpha[ids])).ceil().long()

    def reset(self, ids):
        super().reset(ids)
        self.reliable[ids] = True
        self.phase[ids] = self.active[ids].long() * CORE
        self.entered[ids] = self.active[ids]
        self.trigger_distance[ids] = self.threshold[ids]
        self.core_duration[ids] = self._duration(ids)
        self.post_length[ids] = self.follow_length
        self.entry_speed[ids] = self.speed[ids]
        self.on_top[ids] = self.down[ids]
        self.loads[ids] = self.core_command[ids] = self.entry_command[ids] = 0.

    def initial(self, ids, origins, standing, q, qd):
        root, q, qd = super().initial(ids, origins, standing, q, qd)
        t = self.terrain
        natural = self.source[ids] == NATURAL
        starts = self.commands.prepare(ids)
        # Change the standing pose only for Natural arcs, never the demonstration.
        normal = t.edge_basis[ids, :, 0]
        root[:, :3] += starts.lateral[:, None] * t.edge_basis[ids, :, 1]
        half = .5 * (torch.atan2(normal[:, 1], normal[:, 0]) + starts.yaw)
        root[:, 3] = torch.where(natural, half.cos(), root[:, 3])
        root[:, 6] = torch.where(natural, half.sin(), root[:, 6])
        axis = _heading(root[:, 3:7], normal)
        self._axis[ids] = axis
        self.heading[ids] = torch.atan2(-axis[:, 1], axis[:, 0])
        self.xy[ids, 0] = -self.distance[ids]
        # A reference reset can have a nonzero lateral offset and bounded jitter.
        # Use the same physical edge midpoint as Step35Metrics from the first tick.
        delta = root[:, :3] - origins - t.edge_origin[ids]
        self.xy[ids, 1] = (delta * t.edge_basis[ids, :, 1]).sum(1) + t.offset[ids]
        self.entry_command[ids, :2] = axis * self.speed[ids, None] * (~natural)[:, None]
        self.support_z[ids] = origins[:, 2] + self.on_top[ids] * t.top[ids]
        self.commands.retime(ids)
        self.live_command[ids] = self.commands.command()[ids]
        return root, q, qd

    def command(self, ids, root_quat):
        return self.live_command[ids]

    def _intent(self, command):
        toward = (command[:, :2] * self._axis).sum(1)
        lane = self.xy[:, 1].abs() <= .5*self.terrain.span
        valid = (toward > self.cfg.intent_min_mps) & (self._axis[:, 0] >= self.cfg.heading_cos_min) & lane
        return valid, toward

    def _enter(self, approach, command, physical, root, velocity, feet, foot_velocity, joints, failed):
        """The action that arrives at the trigger is still a walking action."""
        t, cfg = self.terrain, self.cfg
        valid, toward = self._intent(command)
        speed = (velocity * t.edge_basis[:, :, 0]).sum(1)
        self._history[:, :-1] = self._history[:, 1:].clone()
        self._history[:, -1] = speed
        actual, effective = entry_speed(self._history, self.tick, toward)
        slow = approach & valid & (self.distance < .80) & (self.distance > 0.) & (actual < cfg.stall_speed)
        self.stall_steps.add_(1).mul_(slow & (self.tick >= 10))
        self.stalled |= self.stall_steps >= round(CONTROL_HZ * cfg.stall_s)

        valid &= ~self.commands.cancelled
        trigger = approach & valid & ~failed
        trigger &= (self.distance >= 0.) & (self.distance <= self.trigger_distance)
        ids = trigger.nonzero(as_tuple=True)[0]
        if not len(ids):
            return trigger, valid
        direction = self.down[ids].long()
        scale = self._speed_scale(direction, effective[ids])
        load = torch.where(self.down[ids, None], physical["top_load"][ids], physical["ground_load"][ids])
        observed = _features(root[ids], feet[ids], foot_velocity[ids], joints[ids],
                             load >= self.metrics.limits.min_foot_n, t.edge_basis[ids])
        side, cost, confidence = self.templates.score(observed, self._candidates[ids, :, 1:], scale)
        self.group[ids] = 2*direction + side.long()
        self.entered |= trigger
        self.matched |= trigger
        self.no_history |= trigger & (self.tick == 0)
        self.entry_command[ids] = command[ids]
        self.entry_speed[ids], self.entry_actual[ids] = effective[ids], actual[ids]
        self.alpha[ids], self.trigger_at[ids] = scale, self.distance[ids]
        self.cost[ids], self.confidence[ids] = cost, confidence
        self.core_duration[ids] = self._duration(ids)
        self.commands.retime(ids)
        return trigger, valid

    def _support(self, physical, forces, root_vel, gravity, origins):
        lim, t = self.limits, self.terrain
        upper = physical["top_load"].amax(1) >= lim.min_foot_n
        lower = physical["ground_load"].amax(1) >= lim.min_foot_n
        self.on_top.copy_(torch.where(upper ^ lower, upper, self.on_top))
        self.support_z.copy_(origins[:, 2] + self.on_top * t.top)
        self.loads.copy_(physical["top_load"] + physical["ground_load"])
        unloaded = forces[:, 2:].norm(dim=-1).amax(1) <= lim.max_aux_n
        self.reliable.copy_(unloaded & ~(upper & lower) & (gravity[:, 2] < -.85))
        target = torch.where(self.down[:, None], physical["ground_load"], physical["top_load"])
        bearing = self.reliable & (physical["pelvis_height"] >= lim.min_height_m)
        bearing &= (target.sum(1) >= lim.min_total_n) & (target.amax(1) >= lim.min_foot_n)
        stable = bearing & (root_vel[:, 2].abs() <= lim.max_vz_mps)
        return bearing, stable

    def _next_phase(self, trigger, exhausted, recover):
        # Publish the next weights before the next Actor input. Merely
        # requesting that input again must not consume a second control tick.
        self.phase.masked_fill_(trigger, CORE)
        self.phase.masked_fill_(exhausted, RECOVERY)
        self.phase.masked_fill_(recover, FOLLOW)
        intent, _ = self._intent(self.live_command)
        pre = self.phase <= ALIGN
        align = pre & intent & (self.distance <= self.align_distance) & (self.distance >= 0.)
        self.phase.masked_fill_(pre, APPROACH)
        self.phase.masked_fill_(align, ALIGN)
        s = ((self.align_distance - self.distance) / (self.align_distance - self.trigger_distance)).clamp(0., 1.)
        self.beta.copy_(align * s.square() * (3. - 2.*s))
        self.active.copy_(self.phase == CORE)

    @torch.no_grad()
    def advance(self, origins, root_pos, root_quat, root_vel, foot_pos, foot_quat, foot_vel, joint_pos,
                forces, command, fall, *, wrists, knees, gravity, measured):
        """Return the outgoing transaction before auto-reset and commit the next decision."""
        t, metrics = self.terrain, self.metrics
        phase = self.phase.clone()
        approach = phase <= ALIGN
        core, grace, post = phase == CORE, phase == RECOVERY, phase == FOLLOW
        gate = dict(phase=phase, beta=self.beta.clone(), walking=self.walking, reliable=self.reliable.clone(),
                    amp_gate=self.amp_gate, walk_bc=self.walk_bc, support_z=self.support_z.clone())

        # Preserve 1B.3's *combined* consecutive load test even for a
        # wrist-to-knee handoff. A single brush or a load before ALIGN is safe.
        guarded = (phase == ALIGN) | core | grace
        aux = metrics.auxiliary(forces * guarded[:, None, None])
        knee = guarded & (forces[:, 2:4, 2].amax(1) > metrics.limits.max_aux_n)
        wrist = guarded & (forces[:, 4:, 2].amax(1) > metrics.limits.max_aux_n)
        self.knee_ticks.add_(1).mul_(knee)
        self.wrist_ticks.add_(1).mul_(wrist)
        first_before = (metrics.first > 0).any(1)
        self.aux_before_first |= aux & ~first_before
        self.aux_after_first |= aux & first_before
        physical = metrics.update(self.group, root_pos, root_vel, root_pos, foot_pos, foot_quat, forces,
                                  t.edge_origin + origins, t.edge_basis, torch.where(fall, 1, 0),
                                  is_full=self.source != RSI, depth=t.depth, span=t.span, top=t.top,
                                  offset=t.offset)
        self.xy.copy_(physical["pelvis_edge"][:, :2])
        self.distance.copy_(-self.xy[:, 0])
        self._axis.copy_(_heading(root_quat, t.edge_basis[:, :, 0]))
        self.heading.copy_(torch.atan2(-self._axis[:, 1], self._axis[:, 0]))
        bearing, stable = self._support(physical, forces, root_vel, gravity, origins)
        wrong = metrics.wrong_edge | (self.up & (self.distance < 0.) & (self.xy[:, 1].abs() > .5*t.span))
        # The Step35 short-box rule permits a swinging foot over the far
        # edge. After takeover, preserve C.2's requirement to stay on top.
        wrong |= post & ((self.distance > 0.) | (self.up & ((-self.distance > t.depth)
                                                             | (self.xy[:, 1].abs() > .5*t.span))))
        invalid = wrong | fall | aux

        # A tracked action advances exactly one physical tick. The newly
        # triggered rows remain at the first reference state for action zero.
        self.local_steps.add_(core)
        frame, _, reached = source_clock(self.start_index, self.end_index, self.alpha, self.local_steps*self.dt)
        self.frame.copy_(frame)
        exhausted = core & reached
        ref = self.sample(self.rows, origins)
        tracking = self.tracker.score(ref, t.edge_basis, root_pos, root_vel, gravity,
                                      foot_pos, wrists, knees, joint_pos).masked_fill(~core, 0.)
        self.core_command.copy_(torch.where(core[:, None], command, self.core_command))
        switch = self.commands.switch_step
        self.changed |= core & (switch >= 1) & (self.local_steps > switch)
        # Stop/withdraw wins if the robot enters the trigger zone on the
        # cancellation tick. Conversely, a restart already inside the zone
        # can commit immediately with its newly issued approach command.
        was_cancelled = self.commands.cancelled.clone()
        self.commands.update()
        restart = was_cancelled & ~self.commands.cancelled
        entry = torch.where(restart[:, None], self.commands.composite, command)
        trigger, intent = self._enter(approach, entry, physical, root_pos, root_vel, foot_pos,
                                      foot_vel, joint_pos, invalid)

        # Physical completion need not coincide with a reliable control
        # handoff. Neither event requires simultaneous two-foot support.
        prior = self.completed.clone()
        self.completed |= (core | grace) & physical["completed"] & ~invalid
        recover = (core | grace) & self.completed & stable & ~invalid & (self.distance <= 0.)
        self.recovered |= recover
        self.recovery_ticks.add_(grace)
        core_timeout = (grace | exhausted) & (self.recovery_ticks >= self.grace) & ~recover
        failed = fall | wrong | core_timeout
        self.live_command.copy_(self.commands.resume_walking(recover))
        _, _, response, _ = command_response(command, measured)
        self.follow_steps.add_(post)
        tail = post & (self.follow_steps > self.post_length-self.tail)
        self.valid_tail.add_(tail & bearing)
        self.response_ticks.add_(tail & response)
        finish = post & (self.follow_steps >= self.post_length)
        follow_success = finish & (2*self.valid_tail >= self.tail) & (2*self.response_ticks >= self.tail) & ~invalid
        attempt = self.commands.requires_cross
        cancelled = self.commands.cancelled & ~attempt
        elapsed = self.tick - self.commands.cancel_tick
        self.cancel_response.add_(cancelled & response & (elapsed > self.follow_length-self.tail))
        cancel_end = cancelled & (elapsed >= self.follow_length)
        # A leading foot may already be loaded beyond the exit while the
        # pelvis still approaches the DOWN trigger. Count the new strike
        # against a withdrawal only if the crossing intent is absent.
        stray_load = ~intent & ~first_before & physical["first_foot"]
        unintended = approach & ~trigger & ((self.distance < 0.) | physical["crossed"] | stray_load)
        cancel_success = cancel_end & (2*self.cancel_response >= self.tail) & ~unintended & ~invalid
        limit = self.start_distance / self.speed.clamp_min(.4) + self.cfg.timeout_extra_s
        expired = approach & ~trigger & ~invalid & ~cancel_end & ~unintended & (self.tick*self.dt >= limit)
        timeout = expired | core_timeout
        self.missed |= approach & attempt & (expired | unintended)
        done = invalid | unintended | timeout | finish | cancel_end | (recover & ~self.follow_available)
        self._next_phase(trigger, exhausted, recover)

        # Only settle the actually executed reference interval. Keep the last
        # bin open through grace; no FOLLOW fall can be backfilled into RSI.
        skill_end = (core | grace) & (recover | done)
        if self.eval_plan is None and not self.cfg.evaluation:
            self.rsi.record(dict(group=self.group, start_index=self.start_index, source_frame=frame,
                                 completed=recover), skill_end)

        known = self.entered.clone()
        group = torch.where(known, self.group, -1)
        reason = torch.where(wrong & ~fall, 6, physical["failure_code"])
        code = torch.where(done, torch.where(self.completed & ~invalid, 0, reason), -1)
        return done, dict(
            **gate, tracking=tracking, recover=recover, failed=failed,
            start_source=self.source.clone(), step35_group=group, mirror=torch.where(known, group % 2, -1),
            completed=self.completed.clone(), fall=fall.clone(), lead=physical["lead"],
            correct_side=known & (physical["lead"] == group % 2),
            first_foot=physical["first_foot"], second_foot=physical["second_foot"],
            matched=self.matched.clone(), entered=known, trigger_distance=self.trigger_at.clone(),
            alpha=self.alpha.clone(), aux_support=aux, failure_code=code, episode_step=self.tick.clone(),
            recovered=self.recovered.clone(), source_frame=frame, start_index=self.start_index.clone(),
            active=core, missed=self.missed.clone(), reference_done=exhausted, physical_failure=skill_end & ~recover,
            follow_available=self.follow_available.clone(), start_distance=self.start_distance.clone(),
            stalled=self.stalled.clone(), crossed=physical["crossed"], timeout=timeout,
            confidence=self.confidence.clone(), extended=self.extended.clone(),
            wrist_support=self.wrist_ticks >= metrics.limits.aux_steps,
            knee_support=self.knee_ticks >= metrics.limits.aux_steps,
            aux_before_first=self.aux_before_first.clone(), aux_after_first=self.aux_after_first.clone(),
            entry_speed=self.entry_speed.clone(), entry_actual=self.entry_actual.clone(), cost=self.cost.clone(),
            no_history=self.no_history.clone(), complete_then_fall=prior & fall, wrong_edge=wrong,
            core_timeout=core_timeout, follow_success=follow_success, attempt=attempt.clone(),
            cancelled=cancelled.clone(), cancel_success=cancel_success, unintended=unintended,
            cmd_kind=self.commands.kind.clone(), switch_step=torch.where(self.changed, switch, -1),
            entry_command=self.entry_command.clone(), core_command=self.core_command.clone(),
            changed=self.changed.clone(), cancel_tick=self.commands.cancel_tick.clone(),
        )
