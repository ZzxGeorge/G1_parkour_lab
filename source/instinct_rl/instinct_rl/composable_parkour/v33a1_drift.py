"""Straight-segment heading rewards and physical trajectory diagnostics at control rate."""

from dataclasses import dataclass

import torch


@dataclass
class DriftCfg:
    enabled: bool = True
    windows_s: tuple = (1., 2.)
    sigma_deg: tuple = (5., 8.)
    weights: tuple = (.25, .25)
    min_vx: float = .30
    max_abs_vy: float = .05
    max_abs_wz: float = 1.e-6


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


class HeadingDrift:
    """A single time cursor, independent validity lengths per environment.

    Each ring entry is the continuous segment heading *before* an action.
    Index 0 therefore contributes to the first 1 s penalty on action 50.
    Invalidating a row only resets its length. Stale values can never score.
    """

    diagnostics_s = (1, 2, 5, 10)
    distances_m = (5, 10)

    def __init__(self, cfg, dt, template):
        self.cfg = cfg
        if (len(cfg.windows_s) != 2 or len(cfg.sigma_deg) != 2 or len(cfg.weights) != 2
                or min(cfg.windows_s) < dt or min(cfg.sigma_deg) <= 0 or min(cfg.weights) < 0):
            raise ValueError("Expected two positive drift windows and tolerances with nonnegative weights.")
        self.windows = tuple(cfg.windows_s) + tuple(t for t in self.diagnostics_s if t not in cfg.windows_s)
        ticks = [round(t / dt) for t in self.windows]
        self.ticks = template.new_tensor(ticks, dtype=torch.long)
        self.sigma = template.new_tensor(cfg.sigma_deg).deg2rad()[:, None]
        self.scales = -dt * template.new_tensor(cfg.weights)[:, None]
        n = len(template)
        self.cursor = 0
        self.history = template.new_zeros(max(ticks), n)
        slots = torch.arange(len(self.history), device=template.device)[:, None]
        self.indices = (slots + 1 - self.ticks) % len(self.history)
        self.age = torch.zeros_like(template, dtype=torch.long)
        self.last_yaw = torch.zeros_like(template)
        self.angle = torch.zeros_like(template)
        self.last_xy = template.new_zeros(n, 2)
        self.origin = torch.zeros_like(self.last_xy)
        self.axis = torch.zeros_like(self.last_xy)
        self.local = torch.zeros_like(self.last_xy)
        self.targets = template.new_tensor(self.distances_m)[:, None]
        self.reached = template.new_zeros(len(self.targets), n, dtype=torch.bool)

        # Columns are count, signed sum, absolute sum. Only these aggregates
        # are read/reset by the logger. No sync or per-env loop during physics.
        self.totals = template.new_zeros(len(self.windows) + 2 + len(self.targets), 3)
        self.reward_sum = template.new_zeros(2)
        self.steps = 0

    def reset(self, ids, yaw, xy):
        self.age[ids] = 0
        self.last_yaw[ids] = yaw
        self.last_xy[ids] = xy

    def step(self, command, walking, changed, yaw, xy, yaw_rate):
        cfg = self.cfg
        vx, vy, wz = command.unbind(1)
        valid = walking & (vx >= cfg.min_vx) & (vy.abs() <= cfg.max_abs_vy) & (wz.abs() < cfg.max_abs_wz)
        self.age.masked_fill_(changed | ~valid, 0)
        fresh = self.age == 0
        self.angle.masked_fill_(fresh, 0.)
        self.history[self.cursor].copy_(self.angle)
        self.angle.add_(wrap(yaw - self.last_yaw) * valid)
        self.age.add_(valid)
        ready = self.age >= self.ticks[:, None]
        delta = self.angle - self.history.index_select(0, self.indices[self.cursor])
        delta.masked_fill_(~ready, 0.)
        self.cursor = (self.cursor + 1) % len(self.history)

        # Wrap only for the reward. Diagnostics retain full turns.
        penalty = self.scales * (1. - torch.exp(-(wrap(delta[:2]) / self.sigma).square()))
        if not cfg.enabled:
            penalty.zero_()
        self.reward_sum.add_(penalty.sum(1))
        self.steps += len(command)

        # Measure signed cross-track displacement at the first *actual* 5/10 m
        # forward crossings, interpolated in the initial pelvis heading frame.
        self.origin.copy_(torch.where(fresh[:, None], self.last_xy, self.origin))
        unit = torch.stack((self.last_yaw.cos(), self.last_yaw.sin()), 1)
        self.axis.copy_(torch.where(fresh[:, None], unit, self.axis))
        dx, dy = (xy - self.origin).unbind(1)
        c, s = self.axis.unbind(1)
        x, y = dx*c + dy*s, dy*c - dx*s
        self.reached.masked_fill_(fresh, False)
        self.local.masked_fill_(fresh[:, None], 0.)
        x0, y0 = self.local.unbind(1)
        hit = valid & ~self.reached & (x >= self.targets)
        u = ((self.targets - x0) / (x - x0).clamp_min(1.e-8)).clamp_(0., 1.)
        lateral = (y0 + u * (y - y0)) * hit
        self.reached |= hit
        self.local[:, 0], self.local[:, 1] = x, y
        self.last_xy.copy_(xy)
        self.last_yaw.copy_(yaw)

        values = torch.cat((delta, self.angle[None], (yaw_rate * valid)[None], lateral))
        masks = torch.cat((ready, valid[None], valid[None], hit))
        self.totals[:, 0].add_(masks.sum(1))
        self.totals[:, 1].add_(values.sum(1))
        self.totals[:, 2].add_(values.abs().sum(1))
        return penalty

    def metrics(self):
        # A missing denominator should produce a gap, not an apparent zero error.
        total = self.totals.cpu().tolist()
        rewards = self.reward_sum.cpu().tolist()
        out = {}

        def record(row, name, signed, absolute, scale=1.):
            count, value, magnitude = row
            out[name + "_samples"] = count
            if count:
                out[signed] = scale * value / count
                out[absolute] = scale * magnitude / count

        degrees = 180. / torch.pi
        for i, duration in enumerate(self.windows):
            tag = f"heading_drift_{duration:g}s"
            record(total[i], tag, "signed_" + tag + "_deg", tag + "_deg", degrees)
            if i < len(rewards):
                key = f"drift_reward_{duration:g}s"
                if total[i][0]:
                    out[key] = rewards[i] / total[i][0]
                out[key + "_per_step"] = rewards[i] / max(self.steps, 1)
        record(total[-4], "straight", "signed_heading_drift_deg", "mean_abs_heading_drift_deg", degrees)
        record(total[-3], "yaw_rate", "mean_signed_yaw_rate", "mean_abs_yaw_rate")
        for target, row in zip(self.distances_m, total[-2:], strict=True):
            key = f"lateral_deviation_{target}m"
            record(row, key, "signed_" + key, key)
        self.totals.zero_()
        self.reward_sum.zero_()
        self.steps = 0
        return {"V33A1/" + k: v for k, v in out.items()}
