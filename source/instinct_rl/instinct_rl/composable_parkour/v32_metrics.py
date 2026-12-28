"""V3.2 stability by executed command, independent of the command sampler."""

import torch

from .transition_sampling import GROUND
from .v31_metrics import V31Metrics, _EVENTS, _RATES, _SOURCES


_LOCO = ("ground", "platform", "edge")
_STABILITY = ("forward", "fast_forward", "turn_entry", "turn_sustained", "turn")


class V32Metrics(V31Metrics):
    def __init__(self, device, cfg, dt):
        super().__init__(device, cfg, dt)
        self.down_counts = torch.zeros_like(self.up_counts)
        self.subtypes = torch.arange(len(_LOCO), device=device)[:, None]
        self.exposure = torch.zeros(len(_LOCO), 5, device=device)
        self.stability = torch.zeros(len(_STABILITY), 7, device=device)
        self.entry_steps = round(.5 / dt)
        self.turn_side = self.turn_age = None

    @torch.inference_mode()
    def reset(self, ids):
        super().reset(ids)
        if self.turn_side is not None:
            self.turn_side[ids] = self.turn_age[ids] = 0

    def _record_events(self, stage, cohort, events):
        super()._record_events(stage, cohort, events)
        # Same completed tail windows, exclusions and response tests as ascent.
        self.down_counts.add_((cohort & stage.down).float() @ events)

    @torch.inference_mode()
    def record_locomotion(self, stage, command, error_xy, error_yaw, signals, fall):
        cfg = stage.v3.walk_bc
        vx, vy, wz = command.unbind(1)
        membership = stage.loco & (self.subtypes == stage.loco_type)
        ground = membership[GROUND]
        straight = ground & (vx >= .1) & (vy.abs() < .1) & (wz.abs() < cfg.turn_wz)
        turn = ground & (vx >= cfg.turn_vx) & (wz.abs() >= cfg.turn_wz)

        # The first turning action has age zero. A rollout boundary or a
        # same-direction speed change must not restart the 0.5 s window.
        if self.turn_side is None:
            self.turn_side = torch.zeros_like(wz)
            self.turn_age = torch.zeros_like(stage.tick)
        side = wz.sign() * turn
        entry = turn & (side != self.turn_side)
        self.turn_age.add_(1).masked_fill_(~turn | entry, 0)
        self.turn_side.copy_(side)
        early = self.turn_age < self.entry_steps
        masks = torch.stack((straight & (vx < cfg.fast_vx), straight & (vx >= cfg.fast_vx),
                             turn & early, turn & ~early, turn))
        ones = torch.ones_like(error_xy)
        loaded = signals["loaded"]
        measures = torch.stack((ones, error_xy, error_yaw, signals["tilt"], loaded,
                                signals["slide"] * loaded, fall), 1)
        self.stability.add_(masks.float() @ measures)

        # Count transitions into or across a turn, not the first command at spawn.
        values = torch.stack((ones, stage.done, stage.tick * stage.done, fall, entry & (stage.tick > 1)), 1)
        self.exposure.add_(membership.float() @ values)

    @torch.no_grad()
    def finish_rollout(self, warmup):
        super().finish_rollout(warmup)
        out = self._metrics
        exposure = self.exposure.tolist()
        total = sum(row[0] for row in exposure)
        for name, (steps, episodes, ticks, falls, switches) in zip(_LOCO, exposure, strict=True):
            prefix = f"V32/loco/{name}/"
            out[prefix + "steps"] = steps
            out[prefix + "episodes"] = episodes
            if total:
                out[prefix + "step_fraction"] = steps / total
            if episodes:
                out[prefix + "episode_s"] = ticks * self.dt / episodes
            if steps:
                out[prefix + "falls_per_1000s"] = 1000 * falls / (steps * self.dt)
                if name == "ground":
                    out[prefix + "turn_switches_per_1000_steps"] = 1000 * switches / steps

        for name, row in zip(_STABILITY, self.stability.tolist(), strict=True):
            count, xy, yaw, tilt, loaded, slide, falls = row
            prefix = f"V32/stability/{name}/"
            out[prefix + "samples"] = count
            out[prefix + "falls"] = falls
            if count:
                out[prefix + "error_xy_mps"] = xy / count
                out[prefix + "error_yaw_rad_s"] = yaw / count
                out[prefix + "tilt_deg"] = tilt / count
                out[prefix + "falls_per_1000s"] = 1000 * falls / (count * self.dt)
            if loaded:
                out[prefix + "slide_mps"] = slide / loaded

        for name, row in zip(_SOURCES, self.down_counts.tolist(), strict=True):
            counts = dict(zip(_EVENTS, row, strict=True))
            prefix = f"V32/down/{name}/"
            out[prefix + "post_episodes"] = counts["post"]
            if counts["post"]:
                for label, numerator, denominator in _RATES:
                    if denominator == "post":
                        out[prefix + label + "_rate"] = counts[numerator] / counts["post"]

        self.exposure.zero_()
        self.stability.zero_()
        self.down_counts.zero_()
