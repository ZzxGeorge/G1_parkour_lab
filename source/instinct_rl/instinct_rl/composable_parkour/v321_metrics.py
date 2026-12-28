"""V3.2.1 command exposure and physical outcomes, keyed by decisions actually executed."""

import torch

from .transition_sampling import DOWN, REF, UP
from .v3_commands import MULTI
from .v31_metrics import _EVENTS
from .v32_metrics import V32Metrics
from .v321_commands import METHOD_NAMES, PLAN_NAMES


_HOLD = ("hold_straight", "hold_side", "hold_turn", "hold_mixed")
_CORE = _HOLD + PLAN_NAMES[1:]


class V321Metrics(V32Metrics):
    core_names = PLAN_NAMES  # V3/*/command still reports the plans assigned at reset.
    episode_fields = V32Metrics.episode_fields + (
        "method", "fallback", "entry_yaw", "entry_vy", "entry_wz", "hold", "changed", "multi_kind",
        "hand", "hand_knee", "turn_after_hand", "core_timeout", "post_support", "post_response",
    )

    def __init__(self, device, cfg, dt):
        super().__init__(device, cfg, dt)
        self.segments = torch.zeros(2, 2, device=device)
        self.flags = self.previous = None

    @torch.inference_mode()
    def reset(self, ids):
        super().reset(ids)
        if self.flags is not None:
            self.flags[:, ids] = False
            self.previous[ids] = 0.

    def _record_events(self, stage, cohort, events):
        super()._record_events(stage, cohort, events)
        # V3.1's post-window tests exclude falls and wrong-edge endings.
        self.support = events[:, _EVENTS.index("support")]
        self.response_miss = events[:, _EVENTS.index("response")]

    @torch.inference_mode()
    def record_up(self, stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout):
        super().record_up(stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout)
        if self.flags is None:
            self.flags = core.new_zeros(4, len(core))
            self.previous = torch.zeros_like(stage.entry_command)
        # A knee seen before the hand can still bear weight again afterwards.
        self.flags[0] |= stage.up & core & (self.first_contact[0] > 0) & state.knee_top[:, 1]

    @torch.inference_mode()
    def _extra_fields(self, s, core, command):
        plan = s.commands
        hand_tick = self.first_contact[0]
        knee, changed, turned, after_hand = self.flags.unbind()
        vx, vy, wz = command.unbind(1)
        changed.logical_or_(core & (command != s.entry_command).any(1))
        turn = core & (vx > 0) & (wz != 0)
        # The action producing the first hand contact cannot respond to it.
        after_hand.logical_or_(turn & (vy == 0) & ~turned & (hand_tick > 0) & (s.tick > hand_tick))
        turned.logical_or_(turn)

        # A continuous W+Q crossing the trigger boundary is one issued segment.
        new = ~s.loco & (command != self.previous).any(1)
        self.previous.copy_(command)
        full = plan.cfg.yaw_limit
        signs = torch.stack((wz == full, wz == -full), 1)
        self.segments.add_(torch.stack((new & ~s.started, new & core)).float() @ signs.float())

        entry = s.entry_command
        hold = (entry[:, 1] != 0).long() + 2 * (entry[:, 2] != 0).long()
        return (plan.method, plan.arc_fallback, *s.entry_motion.unbind(1), hold, changed,
                plan.multi_kind, hand_tick > 0, knee, after_hand, s.core_timeout, self.support, self.response_miss)

    def _extra_metrics(self, e, out):
        for phase, row in zip(("approach", "core"), self.segments.clone(), strict=True):
            for sign, count in zip(("positive", "negative"), row, strict=True):
                out[f"V321/yaw/{phase}/{sign}_executed"] = count
        self.segments.zero_()

        started, recovered, changed = (e[k].bool() for k in ("started", "recovered", "changed"))
        timeout = e["timeout"].bool() | e["core_timeout"].bool()
        values = torch.stack((torch.ones_like(e["group"]), started, recovered, e["completed"], e["fall"], timeout), 1)

        def outcomes(prefix, names, index, mask):
            totals = values.new_zeros(len(names), values.shape[1])
            totals.index_add_(0, index[mask].long(), values[mask])
            for name, (count, start, recovery, success, falls, expired) in zip(names, totals.tolist(), strict=True):
                if not count:
                    continue
                tag = prefix + name + "/"
                out[tag + "samples"] = count
                out[tag + "start_rate"] = start / count
                if start:
                    out[tag + "recovery_rate"] = recovery / start
                out[tag + "success_rate"] = success / count
                out[tag + "fall_rate"] = falls / count
                out[tag + "timeout_rate"] = expired / count

        # An episode that recovered or fell before its first switch stayed on
        # its actual entry command, even when a TURN or MULTI had been planned.
        kind = torch.where(changed, e["kind"] + len(_HOLD) - 1, e["hold"])
        reference = e["source"] == REF
        for group, name in ((UP, "up"), (DOWN, "down")):
            prefix = f"V321/{name}/"
            attempt = (e["group"] == group) & e["requires"].bool()
            active = attempt & started
            outcomes(prefix + "approach/", METHOD_NAMES, e["method"], attempt & ~reference)
            outcomes(prefix + "ref_approach/", METHOD_NAMES, e["method"], attempt & reference)
            outcomes(prefix + "core/", _CORE, kind, active)
            arc = attempt & ~reference & (e["method"] >= 2)
            if arc.any():
                out[prefix + "arc_fallback_rate"] = e["fallback"][arc].mean()
            if active.any():
                heading = e["entry_yaw"][active]
                out[prefix + "entry/heading_error_deg"] = torch.atan2(heading.sin(), heading.cos()).abs().rad2deg().mean()
                for axis in ("vy", "wz"):
                    actual = e["entry_" + axis][active]
                    out[prefix + "entry/" + axis] = actual.mean()
                    out[prefix + "entry/abs_" + axis] = actual.abs().mean()
            multi = active & changed & (e["kind"] == MULTI)
            if multi.any():
                second = e["second"] >= 1
                out[prefix + "core/multi/second_rate"] = second[multi].float().mean()
                out[prefix + "core/multi/release_turn"] = (multi & (e["multi_kind"] == 1)).sum()
                reverse = (e["multi_kind"] == 2) | ((e["multi_kind"] == 3) & second)
                out[prefix + "core/multi/reverse_turn"] = (multi & reverse).sum()
            if group == UP:
                self._hand_metrics(e, active, changed, recovered, out)

    @staticmethod
    def _hand_metrics(e, active, changed, recovered, out):
        for name, condition in (("straight", ~changed & (e["hold"] == 0)),
                                ("sustained_turn", ~changed & (e["hold"] == 2)),
                                ("turn_after_hand", e["turn_after_hand"].bool() & (e["hold"] == 0))):
            rows = active & condition
            if not rows.any():
                continue
            prefix = f"V321/up/{name}/"
            hand = rows & e["hand"].bool()
            out[prefix + "hand_episodes"] = hand.sum()
            if hand.any():
                out[prefix + "hand_to_knee_rate"] = e["hand_knee"][hand].mean()
            out[prefix + "core_timeout_rate"] = e["core_timeout"][rows].mean()
            post = rows & recovered
            out[prefix + "post_episodes"] = post.sum()
            if post.any():
                unstable = e["post_support"].bool() | e["fall"].bool() | e["wrong"].bool()
                out[prefix + "post_unstable_rate"] = unstable[post].float().mean()
                out[prefix + "post_response_failure_rate"] = e["post_response"][post].mean()
