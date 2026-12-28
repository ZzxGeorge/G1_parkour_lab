"""V3 evaluation on real commands. Only completed natural crossing attempts advance curricula."""

import torch

from .transition_metrics import TransitionMetrics
from .transition_sampling import DOWN, GROUND, NATURAL, UP
from .v3_commands import APPROACH_NAMES, CORE_NAMES


_RESPONSES = ("forward", "stop", "backward", "side", "turn")
_ERRORS = ("root_xz_m", "gravity", "ankles_m", "wrists_m", "knees_m", "joints_rad", "velocity_mps")
_EPISODE = ("group", "source", "level", "requires", "approach", "kind", "started", "recovered",
            "completed", "fall", "wrong", "timeout", "unintended", "reached", "load_time",
            "crossed", "speed", "landing_vz", "controlled", "jumped", "exhausted", "switch",
            "second", "duration", "cancelled")


def command_response(command, measured):
    """Live body-frame command agreement, used for evaluation only."""
    target, actual = command[:, :2], measured[:, :2]
    speed = target.norm(dim=1)
    observed = actual.norm(dim=1)
    projection = (target * actual).sum(1) / speed.clamp_min(1.e-6)
    direction = (projection / observed.clamp_min(1.e-6)).clamp(-1., 1.)
    translation_ok = torch.where(speed >= .1, projection >= .5 * speed, observed <= .20)
    wz = command[:, 2]
    yaw_error = (wz - measured[:, 2]).abs()
    yaw_ok = torch.where(wz.abs() >= .35, measured[:, 2] * wz.sign() >= .5 * wz.abs(), yaw_error <= .35)
    return (target - actual).norm(dim=1), yaw_error, translation_ok & yaw_ok, direction


class V3Metrics(TransitionMetrics):
    core_names = CORE_NAMES
    episode_fields = _EPISODE

    def __init__(self, device, cfg, dt):
        super().__init__(device, cfg.promotion_window, cfg.thresholds, cfg.fixed_levels)
        self.dt = dt
        # Per-direction tracking plus per-command post-recovery and cancellation statistics.
        self.track = torch.zeros(2, 2 + len(_ERRORS), device=device)
        self.response = torch.zeros(4 * len(_RESPONSES), 5, device=device)
        self.flat = torch.zeros(2, device=device)

    def _extra_fields(self, s, core, command):
        """Let later tasks append episode fields to the same pre-reset snapshot."""
        return ()

    def _extra_metrics(self, e, out):
        """Optional diagnostics on the already transferred ended rows."""

    @torch.no_grad()
    def record(self, s, core, post, tracked, errors, completed, fall, wrong, timeout, unintended,
               command, xy, yaw, response, direction):
        plan = s.commands
        ground = s.loco & (s.loco_type == GROUND)
        self.flat.add_(torch.stack((ground.sum(), (xy * ground).sum())))
        self.track.add_(torch.stack((s.up, s.down)).float() @ torch.cat(
            (core[:, None], tracked[:, None], errors * tracked[:, None]), dim=1))

        vx, vy, wz = command.unbind(1)
        label = torch.where(vx < -.1, 2, 0)
        label.masked_fill_(vy.abs() > vx.abs(), 3)
        label = torch.where(command[:, :2].norm(dim=1) < .1, torch.where(wz.abs() >= .35, 4, 1), label)
        bucket = (2 * (~post).long() + s.down.long()) * len(_RESPONSES) + label
        values = torch.stack((torch.ones_like(xy), xy, yaw, response, direction), 1)
        self.response.index_add_(0, bucket, values * (post | plan.cancelled)[:, None])

        # A scheduled change only counts if an action actually used it. A
        # recovery before switch_step leaves the original command in place.
        def issued(step):
            return torch.where((step >= 1) & (s.core_ticks > step), step, -1)

        load_time = (s.tick - s.post_ticks - s.landing_time) * self.dt
        self._steps.append(torch.stack((
            s.done, s.group, s.source, s.level, plan.requires_cross, plan.approach, plan.kind,
            s.started, s.recovered, completed, fall, wrong, timeout, unintended, s.reached, load_time,
            s.crossed, s.cross_speed, s.landing_vz, s.controlled, s.jumped, s.exhausted,
            issued(plan.switch_step), issued(plan.second_step), s.core_duration, plan.cancel_tick >= 0,
            *self._extra_fields(s, core, command),
        ), 1))

    @torch.no_grad()
    def finish_rollout(self, warmup):
        self._selection = None
        self._metrics = out = {}
        if not self._steps:
            return
        rows = torch.cat(self._steps)
        self._steps.clear()
        ended = rows[rows[:, 0].bool(), 1:].cpu()
        e = dict(zip(self.episode_fields, ended.unbind(1), strict=True))
        self._extra_metrics(e, out)
        track, actions, flat = (a.cpu().clone() for a in (self.track, self.response, self.flat))
        self.track.zero_()
        self.response.zero_()
        self.flat.zero_()
        started, recovered, completed = (e[k].bool() for k in ("started", "recovered", "completed"))
        requires = e["requires"].bool()
        switched = e["switch"] >= 1
        timing = (e["switch"] / e["duration"]).mul(3).long().clamp_max(2)

        def mean(key, mask, value):
            if mask.any():
                out[key] = value[mask].float().mean()

        def cohort(prefix, mask, crossing=True):
            if not mask.any():
                return
            out[prefix + "/attempts"] = mask.sum()
            for key, value in (("start_rate", started), ("fall_rate", e["fall"]), ("timeout_rate", e["timeout"]),
                               ("wrong_edge_rate", e["wrong"]), ("unintended_rate", e["unintended"])):
                mean(prefix + "/" + key, mask, value)
            if crossing:
                mean(prefix + "/refusal_rate", mask, e["timeout"].bool() & ~started)
                mean(prefix + "/recovery_rate", mask & started, recovered)
                mean(prefix + "/success_rate", mask, completed)

        for i, (group, name) in enumerate(((UP, "up"), (DOWN, "down"))):
            skill = e["group"] == group
            attempts = skill & requires
            natural = attempts & (e["source"] == NATURAL)
            if not warmup:
                self._advance(i, completed[natural & (e["level"] == int(self.levels[i]))])
            root = f"Transition/{name}/"
            out.update({root + "level": self.levels[i], root + "window_attempts": self.attempts[i],
                        root + "windows": self.windows[i], root + "last_window_success": self.last_rates[i]})
            for j, source in enumerate(("natural", "near", "ref")):
                cohort(root + source, attempts & (e["source"] == j))
            base = f"V3/{name}/"
            for j, approach in enumerate(APPROACH_NAMES):
                mask = skill & (e["approach"] == j)
                cohort(base + "approach/" + approach, mask, j in (0, 2))
                if j:
                    mean(base + "approach/" + approach + "/cancel_issued", mask, e["cancelled"])
            active = skill & started
            for j, kind in enumerate(self.core_names):
                mask = active & (e["kind"] == j)
                key = base + "command/" + kind
                cohort(key, mask)
                if j:
                    mean(key + "/issued_rate", mask, switched)
                    mean(key + "/switch_s", mask & switched, e["switch"] * self.dt)
            mean(base + "command/multi/second_s", active & (e["second"] >= 1), e["second"] * self.dt)
            for j, label in enumerate(("early", "middle", "late")):
                cohort(base + "timing/" + label, active & switched & (timing == j))
            mean(base + "exhausted_rate", active, e["exhausted"])
            reached = active & e["reached"].bool()
            mean(base + "foot_to_stable_rate", reached, recovered)
            mean(base + "foot_to_stable_s", reached & recovered, e["load_time"])
            if group == DOWN:
                cross = active & e["crossed"].bool()
                mean(base + "cross_speed_mps", cross, e["speed"])
                mean(base + "controlled_rate", cross, e["controlled"])
                mean(base + "long_flight_rate", active, e["jumped"])
                mean(base + "landing_vz_mps", reached, e["landing_vz"])
            total, valid, *sums = track[i]
            if total:
                out[base + "tracking/coverage"] = valid / total
            if valid:
                for key, value in zip(_ERRORS, sums, strict=True):
                    out[base + "tracking/" + key] = value / valid
            for context, offset in (("post", i), ("cancel", i + 2)):
                for j, label in enumerate(_RESPONSES):
                    count, xy, yaw, ok, direction = actions[offset * len(_RESPONSES) + j]
                    if count:
                        key = f"{base}{context}/{label}/"
                        out.update({key + "steps": count, key + "error_xy": xy / count,
                                    key + "error_yaw": yaw / count, key + "response_rate": ok / count})
                        if label not in ("stop", "turn"):
                            out[key + "direction_cosine"] = direction / count

        if not warmup:
            self.flat_count += float(flat[0])
            self.flat_sum += float(flat[1])
            if all(self.fresh) and self.flat_count:
                self._selection = (*self.last_rates, self.flat_sum / self.flat_count)
                self.fresh = [False, False]
                self.flat_count = self.flat_sum = 0.
