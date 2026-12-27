"""Stage 3 online reference lock and fixed 50 Hz tracking, with no control authority."""

from dataclasses import dataclass

import torch

from .erem_match import ReferenceBank, RollingMatch, live_features
from .erem_metrics import EremMetrics
from .transition_sampling import REF
from .transition_stage3 import CORE, PREPARE


@dataclass
class EremCfg:
    enabled: bool = True
    prep_guidance_enabled: bool = True
    history_steps: int = 5
    max_cost: float = 1.
    min_confidence: float = .15
    confirm_steps: int = 3
    core_grace_steps: int = 5
    # Source-frame ranges, inclusive. Entries correspond to the event labels in erem_metrics.
    up_windows: tuple = ((44, 100), (78, 100), (94, 112), (106, 126), (170, 195))
    down_windows: tuple = ((250, 280), (270, 295), (290, 308), (270, 300), (290, 308),
                           (304, 316), (310, 320))
    tail_frames: tuple = (-1, -1)  # up, down. Negative selects each group's real endpoint.
    trend_steps: int = 5
    up_distance_m: float = .50
    advance_m: float = .01
    lift_m: float = .12
    down_distance_m: float = .35
    toe_distance_m: float = .10
    crouch_distance_m: float = .30
    drop_m: float = .03
    crouch_vz: float = -.25
    low_pelvis_m: float = .50
    # x, vx, combined height/gravity, vz, ankle position/speed, support, wrists, knees
    up_weights: tuple = (.15, .10, .10, .05, .15, .10, .10, .15, .10)
    down_weights: tuple = (.20, .05, .15, .10, .20, .10, .15, .025, .025)
    match_scales: tuple = (.15, .50, .15, .30, .75, .15, .75, .20, .15)
    track_rate: float = .30
    prep_scale: float = .30
    fade_s: float = .20
    mismatch_steps: int = 5
    mismatch_root_m: float = .40
    mismatch_joints_rad: float = .75
    down_cross_frames: tuple = (304, 326)
    down_cross_x_weight: float = .20
    # root x/z, projected gravity, ankles, wrists, knees, joints, velocity x/z
    track_weights: tuple = (.20, .15, .20, .15, .10, .10, .10)
    track_scales: tuple = (.20, .15, .30, .15, .20, .15, .45, .80, 1.)


def tracking_terms(diff, q_error, source, down, cfg, weights, *, edge_mse=None, edge_alpha=0.):
    """Seven group mean-square errors and their normalized, weighted similarity."""
    x, z, gravity, foot, hand, knee, joint, vx, vz = cfg.track_scales
    low, high = cfg.down_cross_frames
    exit_band = down & (source >= low) & (source <= high)
    # Downward demonstrations exceed the allowed forward speed near the rim.
    wx = torch.where(exit_band, cfg.down_cross_x_weight, .5)
    dv = torch.where(exit_band, 0., .5)
    sq = diff.square()
    errors = torch.stack(((sq[:, 0] + sq[:, 2]) / 2, sq[:, 3:6].mean(1), sq[:, 7:13].mean(1),
                          sq[:, 19:25].mean(1), sq[:, 25:31].mean(1), q_error.square().mean(1),
                          dv*sq[:, 1] + (1.-dv)*sq[:, 6]), 1)
    limbs = errors[:, 2:5]  # ankles, wrists, knees
    if edge_mse is not None:
        # V3.1 uses the same scale for both frames, so mix before division
        # and exponentiation. Keep the original pelvis-relative diagnostics.
        limbs = torch.where(down[:, None], limbs, torch.lerp(limbs, edge_mse, edge_alpha))
    normalized = torch.stack((wx*sq[:, 0]/x**2 + (1.-wx)*sq[:, 2]/z**2,
                              errors[:, 1]/gravity**2, limbs[:, 0]/foot**2, limbs[:, 1]/hand**2,
                              limbs[:, 2]/knee**2, errors[:, 5]/joint**2,
                              dv*sq[:, 1]/vx**2 + (1.-dv)*sq[:, 6]/vz**2), 1)
    score = ((-normalized).exp() * weights).sum(1).clamp(0., 1.)
    return errors, score


class Erem:
    """Only the physical stage owns episode time, commands, milestones and terminations."""

    def __init__(self, cache, links, cfg, stage):
        if not 1 <= cfg.history_steps <= 5:
            raise ValueError("EREM history_steps must be 1..5")
        self.cfg, self.stage = cfg, stage
        self.bank = ReferenceBank(cache, links, cfg)
        self.searches = (RollingMatch(self.bank, cfg, stage.up, False),
                         RollingMatch(self.bank, cfg, stage.down, True))
        n = len(stage.tick)
        self.stats = EremMetrics(stage)
        self._flags = stage.loco.new_zeros(n, 9)
        (self.locked, self.finished, self.squat, self.entered, self.prep_lock,
         self.unlocked_at_core, self.crossed, self.cross_support, self.fading) = self._flags.unbind(1)
        self._times = stage.tick.new_zeros(n, 11)
        (self.ref_group, self.k_lock, self.tick_lock, self.reason, self.best_branch, self.streak,
         self.core_tick, self.bad, self.fade_tick, self.stop, self.track_steps) = self._times.unbind(1)
        self._values = stage.vx.new_zeros(n, 7)
        (self.entry_z, self.lock_cost, self.confidence, self.source_frame,
         self.cross_speed, self.fade_start, self.weight) = self._values.unbind(1)
        self.trends = stage.vx.new_zeros(cfg.trend_steps, n, 3)
        self.cursor = 0
        self.pair_cost = stage.vx.new_full((n, 2), torch.inf)
        self.pair_k = stage.tick.new_zeros(n, 2)
        self.index = torch.zeros_like(stage.tick)
        self.track_weights = stage.vx.new_tensor(cfg.track_weights)
        self.fade_steps = max(1, round(cfg.fade_s / stage.dt))

    def reset(self, ids, group, start):
        """Only REF starts inherit their assigned mirror branch and local clock."""
        self._flags[ids], self._times[ids], self._values[ids] = False, 0, 0.
        self.trends[:, ids] = 0.
        self.best_branch[ids] = -1
        self.pair_cost[ids], self.pair_k[ids] = torch.inf, 0
        for search in self.searches:
            search.reset(ids)
        ref = (self.stage.source[ids] == REF) & ~self.stage.loco[ids]
        self.locked[ids] = ref
        self.ref_group[ids] = torch.where(ref, group, 2*self.stage.down[ids].long())
        self.k_lock[ids] = start * ref
        self.index[ids] = self.k_lock[ids]
        self.source_frame[ids] = self.bank.frames[group, start] * ref

    def _events(self, s, command):
        stage, cfg = self.stage, self.cfg
        x, _, z = s.root.unbind(1)
        toe = s.toe_x.amax(1)
        signal = torch.stack((x, z, toe), 1)
        # Replicate the first observation logically until the full trend interval exists.
        old = self.trends[self.cursor]
        delta = signal - old
        delta.masked_fill_((stage.tick <= 1)[:, None], 0.)
        self.trends.copy_(torch.where((stage.tick <= 1)[None, :, None], signal[None], self.trends))
        old.copy_(signal)
        self.cursor = (self.cursor + 1) % cfg.trend_steps
        self.entry_z.copy_(torch.where(stage.entered & ~self.entered, z, self.entry_z))
        self.entered |= stage.entered
        toward = command[:, 0] * stage.heading.cos() - command[:, 1] * stage.heading.sin() > 0.
        step_up = toward & (x >= -cfg.up_distance_m) & (delta[:, 0] > cfg.advance_m)
        up = torch.where(stage.hand, 2, step_up.long())
        up.masked_fill_(stage.knee, 3)
        up.masked_fill_(stage.foot & self.entered & (z - self.entry_z >= cfg.lift_m), 4)

        top = s.top_load.amax(1) >= stage.limits.min_foot_n
        step_down = (toward & top & (x >= -cfg.down_distance_m) & (toe >= -cfg.toe_distance_m)
                     & ((delta[:, 2] > 0.) | (stage.lead >= 0)))
        self.squat |= (stage.down & stage.entered & (x < 0.) & (x >= -cfg.crouch_distance_m)
                       & ((delta[:, 1] <= -cfg.drop_m) | (s.velocity[:, 2] < cfg.crouch_vz)))
        down = torch.where(self.squat, 2, step_down.long())
        down.masked_fill_(stage.swing, 3)
        down.masked_fill_(stage.swing & self.squat, 4)
        down.masked_fill_(stage.swing & (z < cfg.low_pelvis_m), 5)
        down.masked_fill_(stage.crossed, 6)
        first = stage.crossed & ~self.crossed
        self.cross_speed.copy_(torch.where(first, s.velocity[:, 0], self.cross_speed))
        self.cross_support |= first & (top | stage.swing)
        self.crossed |= stage.crossed
        return torch.where(stage.up, up, down)

    def _choose(self, state, s, window, delta_h, late):
        stage, cfg = self.stage, self.cfg
        first_core = stage.core & (self.core_tick == 0)
        self.core_tick.copy_(torch.where(first_core, stage.tick, self.core_tick))
        core_age = stage.tick - self.core_tick
        self.finished |= (stage.down & stage.reached & ~self.locked)
        unlocked = ~self.locked & ~self.finished & ~stage.loco
        searching = unlocked & ((stage.phase == PREPARE) | (stage.phase == CORE))
        top = s.top_load >= stage.limits.min_foot_n
        ground = s.ground_load >= stage.limits.min_foot_n
        stance = torch.stack((~(top | ground), top, ground), 2).flatten(1).float()
        for search in self.searches:
            cost, k = search.search(state, stance, delta_h, stage.tick, window, searching)
            self.pair_cost[search.ids], self.pair_k[search.ids] = cost, k
        finite = self.pair_cost.isfinite().all(1)
        d0, d1 = self.pair_cost.masked_fill(~finite[:, None], 0.).unbind(1)
        branch = (d1 < d0).long()
        distance = torch.minimum(d0, d1)
        confidence = (d1 - d0).abs() / (d0 + d1 + 1.e-6)
        good = finite & (distance <= cfg.max_cost) & (confidence >= cfg.min_confidence)
        consecutive = self.streak * (self.best_branch == branch) + 1
        self.streak.copy_(torch.where(unlocked, consecutive * good, self.streak))
        self.best_branch.copy_(torch.where(unlocked, branch.masked_fill(~good, -1), self.best_branch))
        # A premature UP foot strike cannot fall back to the ordinary approach window.
        core_window = torch.where(stage.up, window >= 2, window >= 3)
        can_lock = (stage.core & core_window & (core_age <= cfg.core_grace_steps)) | late
        new = searching & can_lock & (self.streak >= cfg.confirm_steps) & good
        phase = torch.where(branch.bool(), self.pair_k[:, 1], self.pair_k[:, 0])
        group = 2*stage.down.long() + branch
        for target, value in ((self.ref_group, group), (self.k_lock, phase), (self.tick_lock, stage.tick),
                              (self.reason, window), (self.lock_cost, distance), (self.confidence, confidence)):
            target.copy_(torch.where(new, value, target))
        self.source_frame.copy_(torch.where(new, self.bank.frames[group, phase], self.source_frame))
        self.locked |= new
        self.prep_lock |= new & late
        self.unlocked_at_core |= first_core & ~self.locked
        self.finished |= stage.core & ~self.locked & (core_age >= cfg.core_grace_steps)

    def _score(self, actual, joints, delta_h):
        """Return the per-term RMS errors, normalized score, and severe mismatch gate."""
        cfg = self.cfg
        group = self.ref_group
        tick = self.k_lock + self.stage.tick - self.tick_lock
        self.index.copy_(torch.where(self.locked & ~self.finished, tick, self.index))
        k = self.index.minimum(self.bank.end[group].clamp_min(0))
        target = self.bank.values[group, k] + delta_h[:, None] * self.bank.slope[group, k]
        finite = actual.isfinite().all(1) & joints.isfinite().all(1) & delta_h.isfinite()
        invalid = ~self.locked | self.finished | ~finite
        diff = (actual - target).masked_fill(invalid[:, None], 0.)
        q_error = (joints - self.bank.joints[group, k]).masked_fill(invalid[:, None], 0.)
        errors, score = tracking_terms(diff, q_error, self.bank.frames[group, k], self.stage.down, cfg,
                                       self.track_weights)
        severe = (errors[:, 0]*2 > cfg.mismatch_root_m**2) | (errors[:, 5] > cfg.mismatch_joints_rad**2)
        return errors.sqrt(), score, severe, finite

    @torch.no_grad()
    def step(self, s, joints, knees, wrists, command, delta_h, completed, failed):
        """Evaluate exactly once after the physical transition, before the environment resets."""
        stage, cfg = self.stage, self.cfg
        window = self._events(s, command)
        late = (window > 0) & (stage.phase == PREPARE) & cfg.prep_guidance_enabled
        actual = live_features(s, knees, wrists)
        uncontrolled = stage.down & stage.crossed & ~stage.controlled
        terminal = stage.done | failed | stage.recovered | uncontrolled
        self.finished |= terminal & ~self.locked
        self._choose(actual, s, window, delta_h, late)
        errors, score, severe, finite = self._score(actual, joints, delta_h)
        self.bad.add_(1).mul_(self.locked & ~self.finished & (severe | ~finite))
        exhausted = self.index > self.bank.end[self.ref_group]
        reason = torch.where(self.bad >= cfg.mismatch_steps, 1, 0)
        reason.masked_fill_(exhausted, 2)
        reason.masked_fill_(terminal, 3)
        reason.masked_fill_(uncontrolled, 4)
        reason.masked_fill_(stage.recovered, 5)
        stop = self.locked & ~self.finished & (reason > 0)
        self.stop.copy_(torch.where(stop, reason, self.stop))
        self.finished |= stop

        strength = torch.where(stage.phase == CORE, 1., cfg.prep_scale * (1. - stage.g) * late)
        fade = self.locked & stage.reached & (stage.down | s.unloaded) & ~self.fading
        self.fade_tick.copy_(torch.where(fade, stage.tick, self.fade_tick))
        self.fade_start.copy_(torch.where(fade, strength, self.fade_start))
        # Even a landing before CORE must not let a later phase change raise the fading weight.
        strength = torch.where(self.fading, torch.minimum(self.weight, strength), strength)
        self.fading |= fade
        faded = self.fade_start * (1. - (stage.tick - self.fade_tick) / self.fade_steps).clamp_min(0.)
        strength = torch.where(self.fading, torch.minimum(strength, faded), strength)
        valid = self.locked & ~self.finished & ~stage.loco & finite
        self.weight.copy_(strength.masked_fill(~valid, 0.))
        self.track_steps.add_(self.weight > 0.)
        reward = stage.dt * cfg.track_rate * self.weight * score
        self.stats.record(self, errors, reward, completed)
        return reward

    def metrics(self):
        return self.stats.finish()
