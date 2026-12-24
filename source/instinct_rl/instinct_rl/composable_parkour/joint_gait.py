"""Stage 3 gait diagnostics and paired-window model selection, independent of Isaac."""

from dataclasses import dataclass

import torch


@dataclass
class GaitCfg:
    baseline_iterations: int = 50
    relative_margin: float = .25
    slide_margin_mps: float = .03
    tilt_margin_deg: float = 3.
    low_flight_margin: float = .02
    prepare_fade_s: float = .4
    early_recovery_s: float = .2


class GaitMonitor:
    """Bin normal locomotion by the command that produced this physical sample.

    Keep sufficient statistics rather than averaging rates of differently sized
    rollouts. Only complete paired natural windows are used for model selection.
    """

    directions = ("forward", "backward", "side", "pivot", "ordinary")
    checks = ("slide", "tilt", "low_flight")

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.rows = torch.zeros(len(self.directions), 12, device=device)
        self.baseline = torch.zeros(6, dtype=torch.float64)
        self.recent = torch.zeros_like(self.baseline)
        self.passed = False

    def record(self, ordinary, command, error_xy, error_yaw, signals, done, fall):
        vx, vy, wz = command.unbind(1)
        straight = (vy.abs() < .1) & (wz.abs() < .35)
        side = (vx.abs() < .1) & (vy.abs() >= .1) & (wz.abs() < .35)
        pivot = (command[:, :2].norm(dim=1) < .1) & (wz.abs() >= .35)
        masks = torch.stack((straight & (vx >= .1), straight & (vx <= -.1), side, pivot, ordinary))
        loaded = signals["loaded"]
        low = signals["low_speed"]
        values = torch.stack((
            torch.ones_like(error_xy), error_xy, error_yaw, loaded, loaded * signals["slide"],
            signals["clearance"], signals["tilt"], low, low * signals["low_flight"],
            loaded * signals["spin"], done, fall,
        ), 1)
        self.rows.add_((masks & ordinary).float() @ values)

    @staticmethod
    def _ratios(sums):
        # [sum slip, loaded samples, sum tilt, samples, flight samples, low speed samples]
        if (sums[1::2] == 0).any():
            return None
        return sums[::2] / sums[1::2]

    def finish(self, warmup, remaining, paired):
        rows = self.rows.cpu().clone()
        self.rows.zero_()
        result = {}
        for label, row in zip(self.directions, rows):
            prefix = "Transition/gait/" + label + "/"
            count, xy, yaw, loaded, slide, clearance, tilt, low, flight, spin, ended, falls = row.tolist()
            result[prefix + "samples"] = count
            if not count:
                continue
            result.update({prefix + key: value / count for key, value in (
                ("error_xy", xy), ("error_yaw", yaw), ("clearance_m", clearance), ("tilt_deg", tilt))})
            result[prefix + "loaded_samples"] = loaded
            result[prefix + "low_speed_samples"] = low
            result[prefix + "episodes"] = ended
            if loaded:
                result[prefix + "slide_mps"] = slide / loaded
                if label == "pivot":
                    result[prefix + "spin_rad_s"] = spin / loaded
            if low:
                result[prefix + "low_flight_rate"] = flight / low
            if ended:
                result[prefix + "fall_rate"] = falls / ended

        batch = rows[-1, [4, 3, 6, 0, 8, 7]]
        self.passed = False
        if warmup:
            if 0 < remaining <= self.cfg.baseline_iterations:
                self.baseline.add_(batch)
        else:
            self.recent.add_(batch)
        baseline = self._ratios(self.baseline)
        if baseline is not None:
            for key, value in zip(self.checks, baseline):
                result["Transition/balance/baseline_" + key] = value
        if paired and not warmup:
            current = self._ratios(self.recent)
            self.recent.zero_()
            if current is not None and baseline is not None:
                cfg = self.cfg
                absolute = baseline.new_tensor((cfg.slide_margin_mps, cfg.tilt_margin_deg, cfg.low_flight_margin))
                limit = baseline + torch.maximum(absolute, baseline * cfg.relative_margin)
                self.passed = bool((current <= limit).all())
                for key, value, ceiling in zip(self.checks, current, limit):
                    result["Transition/balance/current_" + key] = value
                    result["Transition/balance/limit_" + key] = ceiling
            result["Transition/balance/gait_ok"] = float(self.passed)
        return result

    def state_dict(self):
        return {"baseline": self.baseline.clone(), "recent": self.recent.clone()}

    def load_state_dict(self, state):
        self.baseline.copy_(state["baseline"])
        self.recent.copy_(state["recent"])
        self.rows.zero_()
        self.passed = False
