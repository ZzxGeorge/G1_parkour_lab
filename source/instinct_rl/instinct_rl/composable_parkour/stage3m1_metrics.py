"""Decision and terminal counts for Step35. No selection or curriculum side effects."""

import torch

from .stage2m1_step import NATURAL
from .v321_commands import PLAN_NAMES


class StepMonitor:
    fields = (
        "start_source", "episode_step", "attempt", "entered", "entry_speed", "entry_actual", "alpha",
        "mirror", "cost", "confidence", "no_history", "first_foot", "second_foot", "completed", "recovered",
        "follow_success", "follow_available", "complete_then_fall", "wrist_support", "knee_support",
        "aux_support", "aux_before_first", "aux_after_first", "fall", "timeout", "core_timeout", "wrong_edge",
        "cancelled", "cancel_success", "unintended", "extended", "changed", "cmd_kind", "switch_step",
    )

    def __init__(self):
        self.rows = []
        self.windows = [torch.empty(0), torch.empty(0)]

    def record(self, down, done, score):
        # Pack once before auto-reset. Avoid per-environment indexing and per-step CPU sync.
        self.rows.append(torch.stack((down, done, *(score[k] for k in self.fields),
                                      *score["entry_command"].unbind(1), *score["core_command"].unbind(1)), 1))

    def finish(self):
        if not self.rows:
            return {}
        all_rows = torch.cat(self.rows)
        self.rows.clear()
        direction, done, source, tick = all_rows[:, :4].long().unbind(1)
        buckets = 3 * direction + source
        samples = torch.zeros(6, 2, device=source.device)
        samples.index_add_(0, buckets, torch.stack((torch.ones_like(tick), tick == 1), 1).float())
        samples = samples.cpu().view(2, 3, 2)
        ended = all_rows[done.bool()].cpu()
        names = ("down", "done", *self.fields, "vx", "vy", "wz", "last_vx", "last_vy", "last_wz")
        e = dict(zip(names, ended.unbind(1), strict=True))
        log = {}

        def mean(name, mask, values):
            if mask.any():
                log[name] = values[mask].mean().item()

        for i, direction in enumerate(("up", "down")):
            base = f"Stage3M1/Step35/{direction}/"
            which = e["down"] == i
            for j, src in enumerate(("Full", "RSI", "Natural")):
                p = base + src + "/"
                sample = which & (e["start_source"] == j)
                log[p+"starts"] = int(samples[i, j, 1])
                log[p+"steps"] = int(samples[i, j, 0])
                log[p+"step_fraction"] = (samples[i, j, 0] / samples[i, :, 0].sum().clamp_min(1)).item()
                log[p+"episodes"] = int(sample.sum())
                mean(p+"extended_rate", sample, e["extended"])
                if j == NATURAL:
                    cancel = sample & ~e["attempt"].bool()
                    log[p+"cancel_plans"] = int(cancel.sum())
                    mean(p+"cancel_success_rate", cancel, e["cancel_success"])
                    mean(p+"cancel_unintended_rate", cancel, e["unintended"])
                    sample &= e["attempt"].bool()
                    window = torch.cat((self.windows[i], e["recovered"][sample]))[-500:]
                    self.windows[i] = window
                    log[p+"recent_attempts"] = len(window)
                    if len(window):
                        log[p+"last500_recovery"] = window.mean().item()
                log[p+"attempts"] = int(sample.sum())
                for key in ("first_foot", "wrist_support", "knee_support", "aux_support", "aux_before_first",
                            "aux_after_first", "fall", "timeout", "core_timeout", "wrong_edge"):
                    mean(p+key+"_rate", sample, e[key])
                for metric, key in (("trigger", "entered"), ("completion", "completed"),
                                    ("recovery", "recovered"), ("follow_success", "follow_success")):
                    mean(p+metric+"_rate", sample, e[key])
                mean(p+"second_given_first", sample & e["first_foot"].bool(), e["second_foot"])
                mean(p+"fall_after_completion", sample & e["completed"].bool(), e["complete_then_fall"])
                space = sample & e["follow_available"].bool()
                log[p+"follow_available"] = int(space.sum())
                log[p+"follow_unavailable"] = int((sample & ~space).sum())
                mean(p+"follow_given_space", space, e["follow_success"])
                active = sample & e["entered"].bool()
                mean(p+"mirror_fraction", active, e["mirror"])
                mean(p+"original_fraction", active, 1. - e["mirror"])
                mean(p+"alpha", active, e["alpha"])
                if j == NATURAL:
                    log[p+"no_history_count"] = int(e["no_history"][active].sum())
                    for key in ("entry_speed", "entry_actual", "cost", "confidence", "no_history"):
                        mean(p+key, active, e[key])
                    changed = active & e["changed"].bool()
                    mean(p+"changed_rate", active, e["changed"])
                    mean(p+"switch_step", changed, e["switch_step"])
                    for key in ("vx", "vy", "wz", "last_vx", "last_vy", "last_wz"):
                        mean(p+"command/"+key, changed, e[key])
                    for k, kind in enumerate(PLAN_NAMES):
                        mean(p+"command/"+kind+"_recovery", active & (e["cmd_kind"] == k), e["recovered"])
        return log
