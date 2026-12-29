"""Stage 3A GPU episode state. One update per outgoing control step, before auto-reset."""

import math

import torch

from .contacts import ContactLimits
from .transition_metrics import TransitionMetrics
from .transition_sampling import DOWN, EDGE, GROUND, LEFT, LOCO, REF, RIGHT, STOP, UP, WALK, StartSampler


APPROACH, PREPARE, CORE, RECOVER, FOLLOW = range(5)


class TransitionState:
    """Physical events determine rewards and command timing, never the choice of policy."""

    def __init__(self, group, cfg, dt, limits=ContactLimits()):
        self.group, self.cfg, self.dt, self.limits = group, cfg, dt, limits
        self.loco, self.up, self.down = group == LOCO, group == UP, group == DOWN
        self.stats = TransitionMetrics(group.device, cfg.promotion_window, cfg.thresholds, cfg.fixed_levels)
        self.sampler = StartSampler(cfg, group.device, dt)
        self.warmup = True
        self.prepare = torch.where(self.down, cfg.prepare_m[1], cfg.prepare_m[0])
        self.deadline = (torch.tensor(cfg.timeout_s, device=group.device)[group] / dt).round().long()
        self.tail = round(cfg.tail_s / dt)
        self.ramp = round(cfg.ramp_s / dt)
        self.reward_names = ()
        self.phase_vectors = torch.eye(5, device=group.device)
        self.samples = 0

        # Column views permit clearing all history in a few indexed writes during partial resets.
        n = len(group)
        self._flags = group.new_zeros((n, 14), dtype=torch.bool)
        (self.entered, self.core, self.touched, self.top_seen, self.swing, self.crossed,
         self.controlled, self.reached, self.recovered, self.jumped, self.hand, self.knee,
         self.foot, self.released) = self._flags.unbind(1)
        self._counts = group.new_zeros((n, 13))
        (self.tick, self.source, self.level, self.loco_type, self.post, self.wait, self.phase,
         self.double, self.walking, self.flight, self.post_ticks, self.valid_tail, self.lead) = self._counts.unbind(1)
        self._values = group.new_zeros((n, 15), dtype=torch.float32)
        (self.vx, self.start_distance, self.start_z, self.best_progress, self.best_match,
         self.best_lift, self.entry_vx, self.entry_distance, self.heading, self.turn,
         self.final_vx, self.final_speed, self.forward, self.delay_to_load, self.landing_time) = self._values.unbind(1)
        self._vectors = self._values.new_zeros((n, 6, 2))
        self.start_feet, self.entry_support, self.xy, self.targets, self.loads, self.keep = self._vectors.unbind(1)
        self.done = torch.zeros_like(self.up)
        self.reward = torch.zeros_like(self.vx)
        # Older transition tasks use a fixed square. C.2 binds live per-row extents.
        self.depth = torch.full_like(self.vx, 3.)
        self.span = torch.full_like(self.vx, 3.)

    def draw(self, ids):
        return self.sampler.sample(self.group[ids], self.stats.levels)

    def reset(self, ids, starts, local_root, heading):
        """Heading is relative to the edge normal. Use the actual initial pose for ref starts."""
        self._flags[ids] = False
        self._counts[ids] = 0
        self._values[ids] = 0.
        self._vectors[ids] = 0.
        self.source[ids], self.level[ids] = starts.source, starts.level
        self.loco_type[ids], self.post[ids] = starts.loco_type, starts.post
        self.wait[ids], self.vx[ids] = starts.wait, starts.vx
        self.start_distance[ids] = (-local_root[:, 0]).clamp_min(.01)
        self.start_z[ids] = local_root[:, 2]
        self.xy[ids], self.heading[ids] = local_root[:, :2], heading
        self.lead[ids] = -1
        self.keep[ids, 0] = (self.loco[ids] & (starts.loco_type != EDGE)).float()
        self.keep[ids, 1] = (~self.loco[ids] & (starts.source == REF)).float()

    def skill_command(self):
        """Called after scoring and any partial resets, just before the next observation."""
        speed = self.vx * (self.tick >= self.wait)
        post = self.recovered & self.up
        speed = speed.masked_fill(post & (self.post != WALK), 0.)
        sign = (self.post == LEFT).float() - (self.post == RIGHT).float()
        yaw = sign * post * (self.post_ticks < round(self.cfg.turn_command_s / self.dt))
        return torch.stack((speed, torch.zeros_like(speed), yaw), 1)

    def _entry(self, state, command, similarity):
        x = state.root[:, 0]
        toward = command[:, 0] * self.heading.cos() - command[:, 1] * self.heading.sin()
        inside = ~self.loco & (x >= -self.prepare) & (toward > 0.)
        first = ~self.entered & inside
        self.entered |= first
        self.entry_vx.copy_(torch.where(first, state.velocity[:, 0], self.entry_vx))
        self.entry_distance.copy_(torch.where(first, -x, self.entry_distance))
        self.start_feet.copy_(torch.where(first[:, None], state.feet[..., 0], self.start_feet))
        support = torch.where(self.down[:, None], state.top_load, state.ground_load) >= self.limits.min_foot_n
        self.entry_support.copy_(torch.where(first[:, None], support.float(), self.entry_support))
        # Baseline only on the first entry. Walking back and re-entering cannot farm bonuses.
        self.best_match.copy_(torch.where(first, similarity, self.best_match))
        gain = (similarity - self.best_match).clamp_min(0.) * (inside & ~self.core)
        self.best_match.add_(gain)
        return gain

    def _transfer(self, s, top):
        lim = self.limits
        x, y, z = s.root.unbind(1)
        half = .5 * self.span
        lane = y.abs() <= half
        loaded = s.top_load >= lim.min_foot_n
        any_top = loaded.any(1)
        self.top_seen |= self.down & any_top & (x <= 0.)
        self.hand |= self.up & s.hand_top.any(1)
        self.knee |= self.up & s.knee_top.any(1)
        self.foot |= self.up & any_top
        touched = self.hand | self.knee | self.foot
        touch = touched & ~self.touched
        self.touched |= touch
        self.released |= (self.hand | self.knee) & s.unloaded & self.foot

        # Measure the lead foot from preparation, not from the first step at platform center.
        step = s.lead_step(self.start_feet) & self.entered[:, None]
        lead = torch.where(self.down[:, None], step, loaded)
        known = ~self.loco & (self.lead < 0) & (lead.sum(1) == 1)
        self.lead.copy_(torch.where(known, lead[:, 1].long(), self.lead))
        outward = (s.toe_x > 0.) & ~loaded & loaded.flip(1) & (s.feet[..., 1].abs() < half[:, None])
        self.swing |= self.down & self.entered & outward.any(1)
        self.core |= touched | (self.down & (self.swing | (x >= 0.)))
        # Require a supported, controlled exit rather than rewarding a ballistic shortcut.
        lower = (s.ground_load >= lim.min_foot_n) & (s.feet[..., 0] > 0.) & (s.feet[..., 1].abs() <= half[:, None])
        self.flight.add_(1).mul_(self.down & self.top_seen & ~any_top & ~lower.any(1) & ~self.reached)
        self.jumped |= self.flight > round(self.cfg.max_flight_s / self.dt)
        cross = self.top_seen & ~self.crossed & (x >= 0.) & lane
        self.crossed |= cross
        self.controlled |= cross & (self.swing | any_top) & (s.velocity[:, 0] <= self.cfg.max_exit_speed)
        # A leading foot can land before the pelvis crosses. Remember contact independently.
        ground = self.top_seen & lower.any(1)
        arrival = ~self.reached & (self.foot | ground)
        self.reached |= arrival
        self.landing_time.copy_(torch.where(arrival & self.down, self.tick.float(), self.landing_time))
        transfer = (self.up & (x > 0.)) | (self.down & self.controlled & ~self.jumped)
        # Critic sees current support on either surface. Only the destination counts for recovery.
        self.loads.copy_(s.ground_load + s.top_load)
        destination = torch.where(self.down[:, None], s.ground_load, s.top_load)
        target = torch.where(self.down[:, None], lower, loaded)
        self.targets.copy_(torch.maximum(self.targets, (target & self.reached[:, None]).float()))
        height = torch.where(self.down, z + top, z)
        upright = (height >= lim.min_height_m) & (s.gravity[:, 2] < -.80) & s.unloaded
        bearing = upright & (destination.sum(1) >= lim.min_total_n) & target.any(1)
        stable = transfer & self.reached & bearing & (s.velocity[:, 2].abs() <= lim.max_vz_mps)
        self.double.add_(1).mul_(stable & target.all(1))
        self.walking.add_(1).mul_(stable)
        recovered = (self.double >= lim.steps) | (
            (self.walking >= round(self.cfg.walking_support_s / self.dt)) & (self.targets > 0).all(1))
        recover = recovered & ~self.recovered
        self.recovered |= recover
        self.delay_to_load.copy_(torch.where(recover & self.down, (self.tick - self.landing_time) * self.dt,
                                             self.delay_to_load))
        return touch, cross, arrival, recover, bearing

    def _wrong_edge(self, s):
        x, y = s.root[:, :2].unbind(1)
        off_side = y.abs() > .5 * self.span
        platform = self.loco & (self.loco_type != GROUND)
        wrong = platform & ((x > 0) | (x < -self.depth) | off_side | (s.ground_load.amax(1) >= self.limits.min_foot_n))
        wrong |= self.up & (off_side | (x > self.depth) | (self.recovered & (x < 0.)))
        wrong |= self.down & ((off_side & ~self.recovered) | (x < -self.depth) | (self.recovered & (x < 0.)))
        return wrong

    def advance(self, state, top, heading, measured, command, similarity, trusted, regularizers):
        """Consume the observation AFTER one action. All results refer to this outgoing episode."""
        cfg, dt, s = self.cfg, self.dt, state
        self.tick.add_(1)
        self.post_ticks.add_(self.recovered)
        delta = heading - self.heading
        self.turn.add_(torch.atan2(delta.sin(), delta.cos()) * self.recovered)
        dx = s.root[:, :2] - self.xy
        self.forward.add_((dx[:, 0] * self.heading.cos() + dx[:, 1] * self.heading.sin()) * self.recovered)
        self.heading.copy_(heading)
        self.xy.copy_(s.root[:, :2])
        match = self._entry(s, command, similarity)
        touch, cross, arrival, recover, bearing = self._transfer(s, top)
        fall = s.body_force >= cfg.body_contact_n
        wrong = self._wrong_edge(s)
        failed = fall | wrong
        self.recovered &= ~(recover & failed)
        self.phase.copy_(torch.where(self.core, CORE, self.entered.long()))
        self.phase.masked_fill_(self.recovered, RECOVER)
        self.phase.masked_fill_(self.recovered & (self.post_ticks >= self.ramp), FOLLOW)
        # Entering recovery starts a fresh full observation window even at the old deadline.
        duration = torch.where(self.post >= LEFT, round(cfg.turn_s / dt), round(cfg.follow_s / dt))
        tail = self.post_ticks > (duration - self.tail)
        speed = measured[:, :2].norm(dim=1)
        self.final_vx.add_(measured[:, 0] * tail)
        self.final_speed.add_(speed * tail)
        self.valid_tail.add_(bearing & tail)
        signed_turn = self.turn * torch.where(self.post == LEFT, 1., -1.)
        tracked = torch.where(self.post == WALK, (self.final_vx >= self.tail * .5 * self.vx) & (self.forward > 0.),
                              torch.where(self.post == STOP, self.final_speed <= self.tail * .2,
                                          signed_turn >= math.pi / 3))
        finish = self.recovered & (self.post_ticks >= duration)
        completed = finish & tracked & (self.valid_tail >= self.tail * .5) & ~failed
        timeout = (self.tick >= self.deadline) & ~self.recovered & ~failed
        self.done.copy_(failed | finish | timeout)
        error_xy = (measured[:, :2] - command[:, :2]).norm(dim=1)
        error_yaw = (measured[:, 2] - command[:, 2]).abs()
        self.stats.record(dict(
            group=self.group, source=self.source, level=self.level, post=self.post, loco_type=self.loco_type,
            reached=self.reached, recovered=self.recovered, completed=completed, entered=self.entered,
            touched=self.touched, crossed=self.crossed, entry_vx=self.entry_vx, entry_distance=self.entry_distance,
            hand=self.hand, knee=self.knee, released=self.released, jumped=self.jumped,
            delay_to_load=self.delay_to_load, post_active=self.post_ticks > 0,
            entry_support=self.entry_support, lead=self.lead, yaw_delta=self.turn,
            fall=fall, wrong_edge=wrong & ~fall, timeout=timeout, error_xy=error_xy, error_yaw=error_yaw,
        ), self.done)
        self._reward(s, command, error_xy, error_yaw, match, touch, cross, arrival, recover, completed,
                     failed, regularizers)
        self._keep_weights(s, trusted, failed)
        return self.done

    def _keep_weights(self, s, trusted, failed):
        # These weights apply to the NEXT action on the current observation. A natural
        # approach is never tethered to the student, even at a high matching score.
        x, y = s.root[:, :2].unbind(1)
        interior = (x.abs() > .55) & (x > -2.45) & (y.abs() < .95)
        walk = self.loco & ((self.loco_type == GROUND) | ((self.loco_type != EDGE) & interior))
        self.keep[:, 0] = (walk & (s.gravity[:, 2] < -.85) & ~failed).float()
        # Leave room to adjust steps in preparation, even on a reference-start attempt.
        self.keep[:, 1] = (~self.loco & (self.source == REF) & trusted & (self.phase != PREPARE)
                           & ~self.recovered & ~failed).float()

    def _reward(self, s, command, error_xy, error_yaw, match, touch, cross, arrival, recover,
                completed, failed, regularizers):
        cfg, w, dt = self.cfg, self.cfg.rewards, self.dt
        x = s.root[:, 0]
        progress = (1. + x / self.start_distance).clamp(0., 1.)
        approach = (progress - self.best_progress).clamp_min(0.) * (~self.loco & ~self.recovered)
        self.best_progress.add_(approach)
        lift = ((s.root[:, 2] - self.start_z) / (.7585 - self.start_z).clamp_min(.1)).clamp(0., 1.)
        raise_gain = (lift - self.best_lift).clamp_min(0.) * (self.up & self.touched & ~self.recovered)
        self.best_lift.add_(raise_gain)

        scale = 1. - (1. - w.prepare_scale) * (1. + x / self.prepare).clamp(0., 1.)
        # No angular-tracking income for standing still instead of approaching the target.
        effective = (approach * self.start_distance / (dt * self.vx.clamp_min(.1))).clamp(0., 1.)
        forward = effective * self.heading.cos().clamp_min(0.)
        scale *= forward
        scale = torch.where(self.core, w.core_scale, scale)
        scale = torch.where(self.recovered, (self.post_ticks / self.ramp).clamp_max(1.), scale)
        scale = torch.where(self.loco | (command[:, 0].eq(0) & ~self.entered), 1., scale)
        active = (~failed).float()
        terms = dict(
            velocity=dt * w.linear * scale * torch.exp(-error_xy.square() / w.tracking_std**2),
            yaw=dt * w.angular * scale * torch.exp(-error_yaw.square() / w.tracking_std**2),
            approach=w.approach * approach * active, match=w.match * match * active,
            touch=w.touch * touch * active, lift=w.lift * raise_gain * active,
            foot_up=w.foot_up * (arrival & self.up) * active,
            exit=w.exit * cross * active, land=w.land * (arrival & self.down) * active,
            recover=w.recover * recover * active, success=w.success * completed, failure=w.failure * failed,
            time=dt * w.time * ((self.entered | self.core) & ~self.recovered),
            action_rate=dt * w.action_rate * regularizers[0], limits=dt * w.limits * regularizers[1],
            power=dt * w.power * regularizers[2],
        )
        self._finish_reward(terms, s, command, error_xy, error_yaw, forward, completed, failed)

    def _finish_reward(self, terms, s, command, error_xy, error_yaw, forward, completed, failed):
        """Allow the joint task to mix continuous rates before this one accumulation."""
        self._record_reward(terms)

    def _record_reward(self, terms):
        values = torch.stack(tuple(terms.values()))
        self.reward.copy_(values.sum(0))
        if not self.samples:
            self.reward_names = tuple(terms)
            self._sum = values.sum(1)
        else:
            self._sum.add_(values.sum(1))
        self.samples += len(self.group)

    def set_warmup(self, active):
        self.warmup = bool(active)

    def metrics(self):
        self.stats.finish_rollout(self.warmup)
        result = self.stats.metrics()
        if self.samples:
            per_step = self._sum / self.samples
            result.update({f"Transition/reward/{name}": v for name, v in zip(self.reward_names, per_step)})
            self.samples = 0
        return result

    def selection(self):
        return self.stats.selection()

    def state_dict(self):
        return self.stats.state_dict()

    def load_state_dict(self, state):
        self.stats.load_state_dict(state)
