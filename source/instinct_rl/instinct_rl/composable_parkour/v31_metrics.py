"""V3.1 ascent diagnostics. Episode latches survive PPO rollout boundaries."""

import torch

from .v3_metrics import V3Metrics


_SOURCES = ("natural", "near", "ref")
_EVENTS = ("core", "hand", "knee", "foot", "hand_knee", "knee_foot", "foot_recover",
           "core_timeout", "post", "support", "response", "both", "fall", "wrong")
_RATES = (
    ("hand_contact", "hand", "core"),
    ("right_knee_contact", "knee", "core"),
    ("foot_on_platform", "foot", "core"),
    ("hand_to_knee", "hand_knee", "hand"),
    ("knee_to_foot", "knee_foot", "knee"),
    ("foot_to_recovery", "foot_recover", "foot"),
    ("core_timeout", "core_timeout", "core"),
    ("post_support_failure", "support", "post"),
    ("post_response_failure", "response", "post"),
    ("post_both_failure", "both", "post"),
    ("post_fall", "fall", "post"),
    ("post_wrong_edge", "wrong", "post"),
)


class V31Metrics(V3Metrics):
    def __init__(self, device, cfg, dt):
        super().__init__(device, cfg, dt)
        self.first_contact = None
        self.sources = torch.arange(len(_SOURCES), device=device)[:, None]
        self.up_counts = torch.zeros(len(_SOURCES), len(_EVENTS), device=device)
        self.edge = torch.zeros(4, device=device)

    @torch.inference_mode()
    def reset(self, ids):
        if self.first_contact is not None:
            self.first_contact[:, ids] = 0

    @torch.inference_mode()
    def latch_contacts(self, stage, state, core):
        # Use the same top-face and vertical force tests as the physical transfer.
        # Tick 0 is reset. A later re-contact cannot reverse the observed order.
        if self.first_contact is None:
            self.first_contact = stage.tick.new_zeros((3, len(core)))
        contacts = torch.stack((state.hand_top.any(1), state.knee_top[:, 1],
                                state.top_load.amax(1) >= stage.limits.min_foot_n))
        first = contacts & (stage.up & core) & (self.first_contact == 0)
        self.first_contact.copy_(torch.where(first, stage.tick, self.first_contact))

    @torch.inference_mode()
    def record_up(self, stage, state, core, tracked, ref, recover, finish, completed, fall, wrong, core_timeout):
        self.latch_contacts(stage, state, core)
        h, k, f = self.first_contact.unbind(0)
        hand, knee, foot = h > 0, k > 0, f > 0

        # Only completed windows can fail tail criteria. A fall or wrong edge
        # takes precedence. Support and response can both miss on the same run.
        post = stage.recovered | recover
        miss = post & finish & ~completed & ~fall & ~wrong
        support = miss & (stage.valid_tail * 2 < stage.tail)
        response = miss & (stage.response_ticks * 2 < stage.tail)
        events = torch.stack((
            stage.started, hand, knee, foot, hand & (k >= h), knee & (f >= k), foot & post,
            core_timeout, post, support, response, support & response, post & fall, post & wrong & ~fall,
        ), dim=1)
        ended = stage.started & stage.commands.requires_cross & stage.done
        cohort = (self.sources == stage.source) & ended
        self._record_events(stage, cohort, events.float())

        valid = stage.up & tracked
        self.edge[0].add_(valid.sum())
        self.edge[1:].add_(ref.edge_errors.masked_fill(~valid[:, None], 0.).sum(0))

    def _record_events(self, stage, cohort, events):
        self.up_counts.add_((cohort & stage.up).float() @ events)

    @torch.no_grad()
    def finish_rollout(self, warmup):
        super().finish_rollout(warmup)
        for source, row in zip(_SOURCES, self.up_counts.tolist(), strict=True):
            prefix = f"V31/up/{source}/"
            counts = dict(zip(_EVENTS, row, strict=True))
            self._metrics[prefix + "core_episodes"] = counts["core"]
            self._metrics[prefix + "post_episodes"] = counts["post"]
            for name, numerator, denominator in _RATES:
                if counts[denominator]:
                    self._metrics[prefix + name + "_rate"] = counts[numerator] / counts[denominator]
        samples, *sums = self.edge.tolist()
        if samples:
            for label, total in zip(("wrist", "right_knee", "ankle"), sums, strict=True):
                self._metrics[f"V31/up/tracking/edge_{label}_error"] = total / samples
        self.up_counts.zero_()
        self.edge.zero_()
