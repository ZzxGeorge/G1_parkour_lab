"""Step35 sub-batch of Stage 2M.1. No policy, simulator or C.2 state in this module."""

from dataclasses import dataclass

import torch

from .contacts import BODIES
from .mirror_motion import CONTROL_HZ
from .step35_ik import JOINTS, LINKS
from .step35_metrics import Step35Metrics
from .step35_motion import source_clock
from .step35_rsi import Step35Rsi
from .step35_terrain import Step35TerrainBatch


FULL, RSI, NATURAL = range(3)
ANKLES = [LINKS.index(name) for name in BODIES[:2]]
KNEES = [JOINTS.index(f"{side}_knee_joint") for side in ("left", "right")]


@dataclass
class StepSettings:
    source_fractions: tuple = (.40, .40, .20)
    common_speed_fraction: float = .30
    up_distance: tuple = (1.9, 2.7)
    down_distance: tuple = (1., 1.75)
    min_runway: float = 1.5
    entry_frames: tuple = (711, 765)
    intent_min_mps: float = .15
    heading_cos_min: float = .7
    fusion_margin: float = .18
    late_margin: float = .12
    max_wait_s: float = .20
    # Ankle longitudinal/vertical offset, ankle velocity XYZ, knee angle, support.
    match_scales: tuple = (.20, .18, 1.25, .75, 1.)
    match_weights: tuple = (.30, .15, .15, .15, .25)
    max_cost: float = 2.50
    min_confidence: float = .10
    timeout_extra_s: float = 3.
    follow_s: float = .50
    exit_margin: float = .20
    stall_s: float = .40
    stall_speed: float = .12
    student_window: int = 10
    min_student_fraction: float = .5
    # Uniform overrides for single-skill Play. A mixed evaluation uses eval_plan.
    evaluation: bool = False
    start_source: int = -1
    mirror: int = -1
    fixed_speed: float | None = None


class DistillationRsi(Step35Rsi):
    """Independent four-group bins, credited only for student exposure in the active reference."""

    def __init__(self, group, cfg, contacts, settings):
        super().__init__(group, cfg, contacts)
        self.recent = self.ema.new_zeros(settings.student_window, len(group))
        self.cursor = 0
        self.min_fraction = settings.min_student_fraction
        self.visited = torch.zeros(len(group), cfg.bins, dtype=torch.bool, device=group.device)
        self.rows = torch.arange(len(group), device=group.device)

    def draw(self, direction, source):
        # Alternation is separate for UP Full, UP RSI, DOWN Full and DOWN RSI.
        # Use the inherited checkpointed reset_count for these four ordinals.
        slot = 2 * direction + source.clamp_max(RSI)
        member = (source[:, None] != NATURAL) & (slot[:, None] == torch.arange(4, device=slot.device))
        ordinal = (member * (member.cumsum(0) + self.reset_count)).sum(1)
        self.reset_count += member.sum(0)
        return (ordinal % 2 == 0).long()

    @torch.no_grad()
    def record(self, row, done, valid, teacher_rollin):
        # This method runs after auto-reset. Only use outgoing data, never live group or source.
        step = slice(-len(self.group), None)
        group = row["step35_group"][step].clamp_min(0)
        active = row["active"][step]
        labeled = active & valid.view(-1)[step].bool()
        executed = labeled & ~teacher_rollin.view(-1)[step].bool()
        self.recent[self.cursor] = torch.where(labeled, executed.float() + 1., 0.)
        self.cursor = (self.cursor + 1) % len(self.recent)
        labeled_n = (self.recent > 0).sum(0)
        student_n = (self.recent > 1).sum(0)
        enough = (labeled_n > 0) & (student_n >= self.min_fraction * labeled_n)
        phase = self.bins.index(group, row["source_frame"][step])
        self.visited[self.rows, phase] |= executed
        settle = done.view(-1)[step].bool() | row["reference_done"][step]
        failure = row["physical_failure"][step]
        # Count one exposure per visited bin in the episode. Neither approach failures
        # nor a completed segment followed by an unsuccessful walking test are taught.
        eligible = (active & settle & (failure | row["completed"][step]))[:, None]
        visits = self.visited & eligible
        failed = visits & (phase[:, None] == torch.arange(self.cfg.bins, device=group.device))
        failed &= (failure & enough)[:, None]
        self.pending.index_add_(0, group, torch.stack((visits, failed), -1).float())
        self.visited.masked_fill_(settle[:, None], False)
        self.recent.masked_fill_(settle[None, :], 0.)


def _heading(quat, direction):
    """Edge normal expressed in the yaw-only body frame."""
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((direction[:, 0]*c + direction[:, 1]*s, direction[:, 1]*c - direction[:, 0]*s), -1)


def _features(root, feet, velocity, q, support, basis):
    rel = torch.bmm(feet - root[:, None], basis)
    return torch.cat((rel[..., 0], rel[..., 2], torch.bmm(velocity, basis).flatten(1),
                      q[:, KNEES], support.float()), -1)


class StepTemplates:
    """Precompute the two candidates at each entry and height node. Interpolate once per reset."""

    def __init__(self, cache, cfg, links):
        device = cache.heights.device
        self.frames = torch.tensor(cfg.entry_frames, dtype=torch.long, device=device)
        group = torch.arange(4, device=device).repeat_interleave(len(cache.heights))
        frame = self.frames[group // 2]
        ref = cache.sample(group, frame.float(), cache.heights.repeat(4), torch.ones_like(frame).float())
        root, basis = ref["base_pos_w"], cache.edge_basis[group]
        support = cache.contacts[group, frame - cache.start[group]]
        ankles = [links.index(name) for name in BODIES[:2]]
        features = _features(root, ref["link_pos_w"][:, ankles], ref["link_lin_vel_w"][:, ankles],
                             ref["joint_pos"], support, basis)
        distance = ((cache.edge_origin[group] - root) * basis[:, :, 0]).sum(1)
        self.data = torch.cat((distance[:, None], features), -1).view(4, len(cache.heights), -1)
        scales = []
        for weight, sigma, count in zip(cfg.match_weights, cfg.match_scales, (2, 2, 6, 2, 2), strict=True):
            scales.extend([(weight / count) ** .5 / sigma] * count)
        self.scale = root.new_tensor(scales)

    def interpolate(self, cache, direction, delta_h):
        lo, hi, weight = cache.bracket(delta_h)
        pair = direction[:, None] * 2 + torch.arange(2, device=direction.device)
        return torch.lerp(self.data[pair, lo[:, None]], self.data[pair, hi[:, None]], weight[:, None, None])

    def score(self, observed, templates, alpha):
        # Unit-speed velocity channels alone change with entry speed.
        error = observed[:, None] - templates
        error[..., 4:10] = observed[:, None, 4:10] - templates[..., 4:10] * alpha[:, None, None]
        original, mirror = (error * self.scale).square().sum(-1).unbind(-1)
        confidence = (original - mirror).abs() / (original + mirror + 1.e-6)
        return mirror < original, torch.minimum(original, mirror), confidence


class Stage2M1Step:
    """All ids in this class are local to the contiguous Step35 sub-batch."""

    def __init__(self, down, cache, teacher_cfg, cfg=None, *, links=LINKS):
        self.cfg = cfg or StepSettings()
        self.teacher_cfg = teacher_cfg
        self.cache = cache
        self.down = down.bool()
        self.group = 2 * self.down.long()
        self.terrain = Step35TerrainBatch(teacher_cfg, self.group, cache)
        self.templates = StepTemplates(cache, self.cfg, links)
        self.metrics = Step35Metrics(len(down), down.device, teacher_cfg.limits)
        self.rsi = DistillationRsi(self.group, teacher_cfg.sampling, cache.contacts, self.cfg)
        self.eval_plan = None
        self.end_index = cache.end[self.group]
        self._range = cache.heights.new_tensor([teacher_cfg.up_alpha, teacher_cfg.down_alpha])
        self._prob = cache.heights.new_tensor(self.cfg.source_fractions).cumsum(0)
        self._candidates = self.templates.data.new_zeros(len(down), 2, self.templates.data.shape[-1])
        self._axis = self._candidates.new_zeros(len(down), 2)
        self._history = self._axis.new_zeros(len(down), 10)
        self._bool_fields = ("active", "entered", "matched", "missed", "completed", "follow_available",
                             "stalled", "seen", "extended")
        self._int_fields = ("source", "start_index", "local_steps", "wait_steps", "stall_steps", "follow_steps",
                            "last_support")
        self._float_fields = ("frame", "speed", "distance", "start_distance", "trigger_distance", "confidence",
                              "follow_speed", "alpha")
        for name in self._bool_fields:
            setattr(self, name, torch.zeros_like(self.down))
        for name in self._int_fields:
            setattr(self, name, torch.zeros_like(self.group))
        for name in self._float_fields:
            setattr(self, name, torch.zeros_like(self.terrain.top))
        self.alpha.fill_(1.)
        self.frame.copy_(cache.windows[self.group, 2])

    def _speed_scale(self, direction, speed):
        low, high = self._range[direction].unbind(1)
        if not self.teacher_cfg.variable_speed:
            return torch.ones_like(speed)
        fixed = self.teacher_cfg.fixed_alpha
        if fixed is not None:
            if isinstance(fixed, (tuple, list)):
                return torch.where(direction.bool(), float(fixed[1]), float(fixed[0]))
            return torch.full_like(speed, float(fixed))
        return torch.lerp(low, high, ((speed - .4) / .8).clamp(0., 1.))

    def reset(self, ids):
        self.metrics.reset(ids)
        for name in (*self._bool_fields, *self._int_fields, *self._float_fields):
            getattr(self, name)[ids] = 0
        self._history[ids] = 0
        cfg = self.cfg
        direction = self.down[ids].long()
        if self.eval_plan is None:
            draw = torch.rand(len(ids), 3, device=ids.device)
            source = (draw[:, :1] >= self._prob[:2]).sum(1)
            if cfg.start_source >= 0:
                source.fill_(cfg.start_source)
            mirror = self.rsi.draw(direction, source)
            if cfg.mirror >= 0:
                mirror.fill_(cfg.mirror)
            speed = torch.where(draw[:, 1] < cfg.common_speed_fraction, .8, .4 + .8 * draw[:, 2])
            if cfg.fixed_speed is not None:
                speed.fill_(cfg.fixed_speed)
        else:
            source = self.eval_plan.start_source[ids]
            mirror = self.eval_plan.mirror[ids]
            speed = self.eval_plan.fixed_speed[ids]
        natural = source == NATURAL
        group = 2 * direction + torch.where(natural, 0, mirror.long())
        self.group[ids] = group
        t = self.terrain
        t.reset(ids)
        # A short box can train a reference start but cannot provide a walking runway.
        # The 3 m slot exists at every curriculum level. Do not change yaw/offset/dh.
        relocate = self.down[ids] & natural & (t.depth[ids] < cfg.min_runway)
        self.extended[ids] = relocate
        t.slot[ids] = torch.where(relocate, 0, t.slot[ids])
        t.place(ids)
        t.short_box[ids] = t.length[ids] <= 1.
        self._candidates[ids] = self.templates.interpolate(self.cache, direction, t.delta_h[ids])
        self.speed[ids] = speed
        alpha = self._speed_scale(direction, speed)
        self.alpha[ids] = alpha
        interior, available = self.rsi.bins.sample(group, alpha, self.rsi.probability)
        source = torch.where((source == RSI) & ~available, FULL, source)
        self.source[ids] = source
        first = torch.where(source == RSI, interior, self.cache.windows[group, 2])
        self.start_index[ids] = torch.where(natural, self.templates.frames[direction], first)
        self.frame[ids] = self.start_index[ids].float()
        self.active[ids] = ~natural

    def sample(self, ids, origins):
        """Return the current teacher pose. The cache already applied dh and scaled velocities."""
        t = self.terrain
        data = self.cache.sample(self.group[ids], self.frame[ids], t.delta_h[ids], self.alpha[ids])
        rot, qrot = t.rotation[ids], t.quat_rotation[ids]
        for name, value in data.items():
            if name.endswith("_w"):
                mat = qrot if "quat" in name else rot
                data[name] = torch.bmm(value[:, None] if value.ndim == 2 else value, mat).view_as(value)
        shift = origins + t.shift[ids]
        data["base_pos_w"] += shift
        data["link_pos_w"] += shift[:, None]
        return data

    def initial(self, ids, origins, standing, q, qd):
        """Full/RSI start on the teacher trajectory, Natural starts upright from rest."""
        t = self.terrain
        data = self.sample(ids, origins)
        root = torch.cat([data["base_" + k + "_w"] for k in ("pos", "quat", "lin_vel", "ang_vel")], 1)
        root[:, :2] += self.cache.safe_jitter(ids, self.group[ids], self.start_index[ids], t, self.teacher_cfg.xy_noise)
        normal, edge = t.edge_basis[ids, :, 0], origins + t.edge_origin[ids]
        natural = (self.source[ids] == NATURAL)[:, None]
        down = self.down[ids]
        d = torch.rand_like(self.speed[ids])
        up_lo, up_hi = self.cfg.up_distance
        down_lo, down_hi = self.cfg.down_distance
        distance = torch.where(down, down_lo + d * ((t.depth[ids] - .30).clamp(down_lo, down_hi) - down_lo),
                               up_lo + d * (up_hi - up_lo))
        start = torch.zeros_like(standing)
        start[:, :3] = edge - normal * distance[:, None]
        start[:, 2] = origins[:, 2] + standing[:, 2] + down * t.top[ids]
        angle = .5 * torch.atan2(normal[:, 1], normal[:, 0])
        start[:, 3], start[:, 6] = angle.cos(), angle.sin()
        root = torch.where(natural, start, root)
        self._axis[ids] = _heading(root[:, 3:7], normal)
        self.distance[ids] = self.start_distance[ids] = ((edge - root[:, :3]) * normal).sum(1)
        return root, torch.where(natural, q, data["joint_pos"]), torch.where(natural, qd, data["joint_vel"])

    def command(self, ids, root_quat):
        self._axis[ids] = _heading(root_quat, self.terrain.edge_basis[ids, :, 0])
        return torch.cat((self.speed[ids, None] * self._axis[ids], self.speed.new_zeros(len(ids), 1)), 1)

    def route(self, visible, trusted):
        self.seen |= visible
        step = self.active & trusted & (self.down | self.seen)
        approaching = (self.source == NATURAL) & ~self.entered & ~self.missed & ~self.completed
        fusion = approaching & (self.distance > self._candidates[:, 0, 0] + self.cfg.fusion_margin)
        fusion &= (self._axis[:, 0] >= self.cfg.heading_cos_min) & (self.speed >= self.cfg.intent_min_mps)
        return step, fusion

    def _approach(self, normal_speed, command, root, feet, velocity, q, physical, fail):
        """Lock one of two templates without mutating the simulator or the student history."""
        cfg, basis = self.cfg, self.terrain.edge_basis
        projected = (command[:, :2] * self._axis).sum(1)
        intent = (projected >= cfg.intent_min_mps) & (self._axis[:, 0] >= cfg.heading_cos_min)
        approaching = (self.source == NATURAL) & ~self.matched & ~self.missed & ~self.completed
        self._history[:, :-1] = self._history[:, 1:].clone()
        self._history[:, -1] = normal_speed
        first, recent = self._history.view(-1, 2, 5).mean(2).unbind(1)
        actual = .60 * recent + .40 * first
        alpha = self._speed_scale(self.down.long(), .70 * actual + .30 * projected)

        slow = approaching & intent & (self.distance <= .80) & (self.distance > 0) & (actual < cfg.stall_speed)
        self.stall_steps.add_(1).mul_(slow & (self.metrics.steps >= 10))
        self.stalled |= self.stall_steps >= round(CONTROL_HZ * cfg.stall_s)

        trigger = self._candidates[:, 0, 0]
        self.entered |= approaching & intent & (self.distance <= trigger)
        near = approaching & self.entered & (self.distance <= trigger)
        self.wait_steps += near.long()
        late = (self.distance < trigger - cfg.late_margin) | (self.wait_steps > round(cfg.max_wait_s * CONTROL_HZ))
        self.missed |= approaching & late
        loads = torch.where(self.down[:, None], physical["top_load"], physical["ground_load"])
        observed = _features(root, feet, velocity, q, loads >= self.metrics.limits.min_foot_n, basis)
        side, cost, confidence = self.templates.score(observed, self._candidates[..., 1:], alpha)
        self.confidence.copy_(torch.where(near, confidence, self.confidence))
        accept = near & ~late & ~fail & intent & (self.metrics.steps >= 10)
        accept &= (cost <= cfg.max_cost) & (confidence >= cfg.min_confidence)
        self.matched |= accept
        self.trigger_distance.copy_(torch.where(accept, self.distance, self.trigger_distance))
        # Mirrored trajectories are reflected about the same physical edge. Keep
        # the box pose and switch every reference channel together via group.
        self.group.copy_(torch.where(accept, 2 * self.down.long() + side.long(), self.group))
        self.alpha.copy_(torch.where(accept, alpha, self.alpha))
        self.active |= accept

    @torch.no_grad()
    def advance(self, origins, root_pos, root_quat, root_vel, foot_pos, foot_quat, foot_vel, joint_pos,
                forces, command, fall):
        """Score the executed action before reset and prepare the reference for the next decision."""
        cfg, t = self.cfg, self.terrain
        basis, edge = t.edge_basis, t.edge_origin + origins
        normal = basis[:, :, 0]
        self.distance.copy_(((edge - root_pos) * normal).sum(1))
        speed = (root_vel * normal).sum(1)
        natural = self.source == NATURAL
        active = self.active.clone()
        following = self.completed & self.follow_available
        aux = self.metrics.auxiliary(forces)
        fail = fall | aux
        # Ask for a physical verdict at every tick. No tracking error can terminate
        # a student, and we only publish the verdict at the chosen evaluation boundary.
        reason = torch.where(fall, 1, torch.where(aux, 4, 0))
        physical = self.metrics.update(self.group, root_pos, root_vel, root_pos, foot_pos, foot_quat,
                                       forces, edge, basis, reason, is_full=self.source != RSI,
                                       depth=t.depth, span=t.span, top=t.top, offset=t.offset)
        self._approach(speed, command, root_pos, foot_pos, foot_vel, joint_pos, physical, fail)
        self._axis.copy_(_heading(root_quat, normal))
        # Matching is a transition into local tick zero. The incoming approach
        # action must not consume the first reference tick or enter the RSI bins.
        self.local_steps += active.long()
        frame, _, reached = source_clock(self.start_index, self.end_index, self.alpha,
                                         self.local_steps / CONTROL_HZ)
        self.frame.copy_(frame)
        reference_done = active & reached
        self.active &= ~reference_done

        # A pure student can complete a Natural trial with either foot even if
        # no teacher matched. In training, keep a matched segment to its endpoint.
        limit = self.start_distance / self.speed.clamp_min(.4) + cfg.timeout_extra_s
        expired = natural & ~self.completed & (self.metrics.steps >= CONTROL_HZ * limit)
        free = natural & (self.missed | cfg.evaluation)
        finish = (~free & reference_done) | (free & physical["completed"]) | expired
        success = ~self.completed & finish & physical["completed"]
        self.completed |= success
        self.active &= ~self.completed
        timeout = expired & ~success
        # A short platform may have insufficient safe space for a walking test.
        room = t.depth + self.distance >= cfg.follow_s * self.speed + cfg.exit_margin
        self.follow_available |= success & natural & (self.down | room)
        self.follow_steps += following.long()
        self.follow_speed += following * speed
        supporting = torch.where(self.down[:, None], self.metrics.ground_counts, self.metrics.top_counts)
        planted = (supporting >= self.metrics.limits.steps).any(1)
        self.last_support.copy_(torch.where(following & planted, self.follow_steps, self.last_support))
        recent = (self.last_support > 0) & (self.follow_steps - self.last_support < self.metrics.tail_steps)
        followed = self.follow_available & (self.follow_steps >= round(CONTROL_HZ * cfg.follow_s))
        mean_speed = self.follow_speed / self.follow_steps.clamp_min(1)
        recovered = followed & ~fail & recent & ~self.metrics.wrong_edge
        recovered &= (mean_speed - self.speed).abs() <= .5 * self.speed + .10
        done = fail | (finish & ~self.follow_available) | followed
        known = ~natural | self.matched
        failure = active & (fail | (finish & ~self.completed))
        code = torch.where(done, torch.where(self.completed & ~fail, 0, physical["failure_code"]), -1)

        # Every value that aliases persistent state must survive the auto-reset.
        score = dict(start_source=self.source.clone(), step35_group=torch.where(known, self.group, -1),
                     completed=self.completed.clone(), fall=fall.clone(), lead=physical["lead"],
                     correct_side=known & (physical["lead"] == self.group % 2),
                     first_foot=physical["first_foot"], second_foot=physical["second_foot"],
                     matched=self.matched.clone(), trigger_distance=self.trigger_distance.clone(),
                     alpha=self.alpha.clone(), aux_support=aux, failure_code=code,
                     episode_step=self.metrics.steps.clone(), recovered=recovered, source_frame=frame,
                     start_index=self.start_index.clone(), active=active, entered=self.entered.clone(),
                     missed=self.missed.clone(), reference_done=reference_done, physical_failure=failure,
                     follow_available=self.follow_available.clone(), start_distance=self.start_distance.clone(),
                     stalled=self.stalled.clone(), crossed=physical["crossed"], timeout=timeout,
                     confidence=self.confidence.clone(), extended=self.extended.clone())
        return done, score
