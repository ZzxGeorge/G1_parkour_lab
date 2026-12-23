"""Attribute realized tracking, style and costs to the action-time command."""

import torch

from .learner import STEP_DT


GROUPS = ("stand", "forward", "pivot", "adjust", "mixed", "backward", "side_left", "side_right")
COSTS = ("joint_deviation_hip", "hip_roll_action", "hip_yaw_action", "feet_slide")
STEP_TERMS = ("loaded_foot_spin", "moving_swing_clearance", "turn_flight")


def _step_rows(signals, first):
    """Freeze reward-time signals before the next command/physics update."""
    swing = signals["valid_swing"]
    landing = signals["landing"] & ~first[:, None]
    return torch.stack((signals["turn"], signals["side"], *(signals[k] for k in STEP_TERMS),
                        signals["spin_unclipped"], swing.any(1), *swing.unbind(1), *landing.unbind(1)), dim=1)


def _step_stats(rows):
    """Raw rates and conditional fractions, not additional contributions to PPO."""
    result = {}
    for i, gate in enumerate(("turn", "side")):
        prefix = f"StepTune/{gate}/"
        active = rows[:, i]
        count = active.sum()
        denom = count.clamp_min(1)
        result[prefix + "steps"] = count
        sums = (rows[:, 2:] * active[:, None]).sum(0)
        for j, name in enumerate(STEP_TERMS):
            result[prefix + name + "_mean"] = sums[j] / denom
            result[prefix + name + "_fraction"] = ((rows[:, 2 + j] > 0) * active).sum() / denom
        result[prefix + "spin_unclipped_mean"] = sums[3] / denom
        result[prefix + "spin_unclipped_max"] = (rows[:, 5] * active).amax()
        result[prefix + "valid_swing_fraction"] = sums[4] / denom
        for j, foot in enumerate(("left", "right")):
            result[prefix + foot + "_swing_s"] = sums[5 + j] * STEP_DT
            result[prefix + foot + "_landings"] = sums[7 + j]
    return result


class RolloutLog:
    """Maintain the Runner's scalar reward deques with one transfer per rollout."""

    def __init__(self):
        self.rows = []

    def record(self, rewards, dones, returns, lengths):
        ended = dones.reshape(-1).bool()
        self.rows.append(torch.stack((rewards[:, 0], ended, returns[:, 0], lengths), dim=1))
        returns.masked_fill_(ended[:, None], 0.)
        lengths.masked_fill_(ended, 0.)

    def flush(self, frames, episodes, lengths):
        reward, done, total, duration = torch.cat(self.rows).cpu().numpy().T
        self.rows.clear()
        ended = done.astype(bool)
        frames[0].extend(reward[~ended][-frames[0].maxlen:].tolist())
        episodes[0].extend(total[ended][-episodes[0].maxlen:].tolist())
        lengths.extend(duration[ended][-lengths.maxlen:].tolist())


class DirectionMetrics:
    """One vectorized reduction per rollout, including across timed changes."""

    def __init__(self, env, task_weight):
        self.env = env
        self.weight = STEP_DT * task_weight
        names = env.reward_manager.active_terms
        self.step_tune = all(key in names for key in STEP_TERMS)
        if self.step_tune:
            env.fusion_step_diagnostics = {}
        # An ablation can remove a term entirely. Keep only live columns and
        # attribute by name, even if the newly resumed run reorders the terms.
        self.tracked = tuple(key for key in (*COSTS, "track_lin_vel_xy_exp") if key in names)
        self.cols = torch.tensor([names.index(key) for key in self.tracked], dtype=torch.long,
                                 device=env.reward_manager._step_reward.device)
        self.pending = []

    @torch.no_grad()
    def record(self, command, group, age, valid, style, fell, ended):
        robot = self.env.scene["robot"].data
        x, y = robot.root_lin_vel_w[:, :2].unbind(-1)
        a = robot.heading_w
        c, s = a.cos(), a.sin()
        actual = torch.stack((c * x + s * y, c * y - s * x), dim=1)
        target = command[:, :2]
        proj = (actual * torch.nn.functional.normalize(target, dim=1)).sum(1)
        squared = (actual - target).square().sum(1)
        # At a terminal step the scene contains a new pose. Keep the terminal
        # rewards and event counts, exclude that new pose from velocity metrics.
        finite = ~ended & torch.isfinite(actual).all(1)
        values = torch.stack((torch.ones_like(proj), finite, torch.where(finite, proj, 0.),
                              torch.where(finite, squared, 0.), valid, style, fell, ended), dim=1)
        # Isaac Lab publishes weighted rates here. Convert to the contributions
        # actually entering PPO once, including the Fusion task mixture.
        reward = self.env.reward_manager._step_reward.index_select(1, self.cols) * self.weight
        row = (group * 2 + (age >= 50).long(), torch.cat((values, reward), dim=1))
        if self.step_tune:
            signals = self.env.fusion_step_diagnostics
            row += (_step_rows(signals, self.env.amp_first_action),)
            signals.clear()
        self.pending.append(row)

    def summarize(self):
        bins, rows, *steps = (torch.cat(items) for items in zip(*self.pending))
        self.pending.clear()
        totals = rows.new_zeros((2 * len(GROUPS), rows.shape[1])).index_add_(0, bins, rows)
        out = _step_stats(steps[0]) if steps else {}
        for index, group in enumerate(GROUPS):
            for phase, part in enumerate(("start", "steady")):
                n, nv, v, e, valid, style, falls, ends, *terms = totals[2 * index + phase]
                contributions = dict(zip(self.tracked, terms, strict=True))
                denom = n.clamp_min(1)
                speed_n = nv.clamp_min(1)
                prefix = f"Fusion/{group}/{part}/"
                metrics = dict(steps=n, sent=n / len(rows), velocity_samples=nv,
                               v_parallel=v / speed_n, xy_rmse=(e / speed_n).sqrt(),
                               style=style / denom, valid=valid / denom,
                               falls=falls, endings=ends, fall_fraction=falls / ends.clamp_min(1),
                               hip=sum(contributions.get(key, 0.) for key in COSTS[:3]) / denom,
                               feet_slide=contributions.get("feet_slide", 0.) / denom,
                               tracking=contributions.get("track_lin_vel_xy_exp", 0.) / denom)
                out.update({prefix + key: value for key, value in metrics.items()})
        return out
