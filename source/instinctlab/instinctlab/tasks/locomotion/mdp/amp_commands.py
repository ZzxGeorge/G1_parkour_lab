"""Body-frame command curriculum for the independent Stage 1A teacher."""

import math

import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


GROUPS = ("stand", "forward", "pivot", "adjust", "mixed", "backward", "side_left", "side_right")
GROUP_PROBABILITIES = (0.15, 0.20, 0.15, 0.10, 0.20, 0.10, 0.05, 0.05)
COMMAND_RANGES = ((-0.7, 1.5), (-0.7, 0.7), (-1.57, 1.57))
ADJUST_RANGES = ((-0.3, 0.5), (-0.3, 0.3), (-0.5, 0.5))
FORWARD_TARGETS = (0.5, 0.8, 1.0)


class AmpVelocityCommand(UniformVelocityCommand):
    """Sample once per event. The command is final even on the first reset observation."""

    tracking_ranges = COMMAND_RANGES
    group_names = GROUPS

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        probabilities = cfg.group_probabilities
        if (len(probabilities) != len(self.group_names) or min(probabilities) < 0
                or not math.isclose(sum(probabilities), 1.0) or probabilities[0] != cfg.rel_standing_envs
                or cfg.heading_command or cfg.rel_heading_envs):
            raise ValueError("Expected one categorical velocity draw without heading or extra standing draws.")
        if not isinstance(cfg.curriculum_steps, int) or cfg.curriculum_steps < 1:
            raise ValueError("curriculum_steps must be a positive number of control steps.")
        for low, high in (cfg.resampling_time_range, cfg.final_resampling_time_range):
            if not env.step_dt <= low <= high < math.inf:
                raise ValueError("Invalid AMP command hold interval.")
        self._offset = 0
        self._ids = torch.arange(self.num_envs, device=self.device)
        self._cdf = self.vel_command_b.new_tensor(probabilities).cumsum(0)[:-1]
        self._targets = self.vel_command_b.new_tensor(FORWARD_TARGETS)
        limits = (cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z)
        self._limits = self.vel_command_b.new_tensor((limits, ADJUST_RANGES))
        self.group = torch.zeros_like(self.command_counter)
        self._last_reset = torch.full_like(self.command_counter, -1)
        # Pending events are counted on first use. Wrapper and runner both reset
        # before learning, but only the final initial command reaches the actor.
        self._event = torch.zeros_like(self.command_counter)
        self._sent = []

    @property
    def completed_steps(self):
        return self._offset + self._env.common_step_counter

    @property
    def progress(self):
        return min(1.0, self.completed_steps / self.cfg.curriculum_steps)

    @property
    def hold_range(self):
        p = self.progress
        return tuple(a + p * (b - a) for a, b in zip(
            self.cfg.resampling_time_range, self.cfg.final_resampling_time_range, strict=True
        ))

    def _resample(self, env_ids):
        # CommandTerm.reset also accepts slice(None). Its counter is zeroed
        # before this method, while a timer expiry retains a positive counter.
        if isinstance(env_ids, slice):
            env_ids = self._ids[env_ids]
        if not len(env_ids):
            return
        reset = self.command_counter[env_ids] == 0
        self._event[env_ids] = torch.where(reset, 1, 2)
        self._last_reset[env_ids] = torch.where(reset, self._env.common_step_counter, -1)
        self.time_left[env_ids] = self.time_left[env_ids].uniform_(*self.hold_range)
        self._resample_command(env_ids)
        self.command_counter[env_ids] += 1

    def _resample_command(self, env_ids):
        u = torch.rand((len(env_ids), 5), device=self.device)
        group = torch.bucketize(u[:, 0].contiguous(), self._cdf, right=True)
        self.group[env_ids] = group
        standing, forward, pivot = group == 0, group == 1, group == 2
        self.is_standing_env[env_ids] = standing
        self.is_heading_env[env_ids] = False

        # Mixed and fine adjustments use independent components. Move near-idle
        # draws out of the stand prior inside their group, without a second draw.
        low, high = self._limits[(group == 3).long()].unbind(-1)
        cmd = torch.lerp(low, high, u[:, 1:4])
        near_idle = (cmd[:, :2].norm(dim=1) < 0.1) & (cmd[:, 2].abs() < 0.35)
        cmd[:, 0] += near_idle * torch.where(cmd[:, 0] < 0, -0.11, 0.11)

        # Half of pure forward samples use equal-mass anchors, half continuous.
        slot = (u[:, 4] * 6).long()
        speed = torch.where(slot < 3, self._targets[slot % 3],
                            0.11 + (self.cfg.ranges.lin_vel_x[1] - 0.11) * u[:, 1])
        # The AMP motion strata treat |yaw| >= 0.35 as a turn even at zero translation.
        yaw = (0.35 + (self.cfg.ranges.ang_vel_z[1] - 0.35) * u[:, 3]) * torch.where(u[:, 4] < 0.5, -1., 1.)
        # Dedicated translation draws do not spend any probability on diagonals.
        # A quarter hit the ±0.5 m/s evaluation speeds exactly.
        backward, left, right = group == 5, group == 6, group == 7
        magnitude = torch.where(u[:, 4] < .25, .5, .15 + .35 * u[:, 1])
        cmd.masked_fill_((standing | forward | pivot | backward | left | right)[:, None], 0.0)
        cmd[:, 0] = torch.where(forward, speed, cmd[:, 0])
        cmd[:, 0] = torch.where(backward, -magnitude, cmd[:, 0])
        cmd[:, 1] = torch.where(left, magnitude, torch.where(right, -magnitude, cmd[:, 1]))
        cmd[:, 2] = torch.where(pivot, yaw, cmd[:, 2])
        self.vel_command_b[env_ids] = cmd

    def compute(self, dt):
        # Isaac Lab auto-resets before compute() in the same tick. Do not
        # shorten a newly drawn hold before the first action using that command.
        self.time_left.add_((self._last_reset == self._env.common_step_counter) * dt)
        super().compute(dt)

    def record_sent(self, command):
        """Record the raw command seen before the action, including any post-processing."""
        self._sent.append((self._event.clone(), self.group.clone(), command.detach().clone()))
        self._event.zero_()

    def rollout_stats(self):
        """Separate event-weighted draws from step-weighted commands reaching the policy."""
        if not self._sent:
            return {}
        events, groups, commands = (torch.cat(items) for items in zip(*self._sent))
        self._sent.clear()
        low, high = self.hold_range
        stats = {k: commands.new_tensor(v) for k, v in (
            ("steps", self.completed_steps), ("progress", self.progress),
            ("hold_min_s", low), ("hold_max_s", high),
        )}
        for i, cause in enumerate(("reset", "timed"), start=1):
            mask = events == i
            stats[cause + "_count"] = mask.sum().float()
            for index, name in enumerate(self.group_names):
                stats[f"{cause}/{name}"] = (mask & (groups == index)).sum().float()
        x, y, yaw = commands.unbind(-1)
        still = (x == 0) & (y == 0)
        longitudinal = (y == 0) & (yaw == 0)
        lateral = (x == 0) & (yaw == 0)
        straight = longitudinal & (x > 0)
        stats["sent/stand"] = (still & (yaw == 0)).float().mean()
        stats["sent/pivot"] = (still & (yaw != 0)).float().mean()
        stats["sent/forward"] = straight.float().mean()
        stats["sent/backward"] = (longitudinal & (x < 0)).float().mean()
        stats["sent/side_left"] = (lateral & (y > 0)).float().mean()
        stats["sent/side_right"] = (lateral & (y < 0)).float().mean()
        for index in (3, 4):
            stats["sent/" + GROUPS[index]] = ((groups == index) & ~(still | longitudinal | lateral)).float().mean()
        stats["sent/vx_gt_1"] = (x > 1.0).float().mean()
        for point in FORWARD_TARGETS:
            stats[f"sent/forward_{point}"] = (straight & (x == point)).float().mean()
        for axis, values in zip(("vx", "vy", "wz"), commands.T):
            stats[f"sent/{axis}_mean"] = values.mean()
            stats[f"sent/{axis}_min"] = values.min()
            stats[f"sent/{axis}_max"] = values.max()
        return {"Commands/" + k: v for k, v in stats.items()}

    def curriculum_state_dict(self):
        return {"steps": self.completed_steps, "total_steps": self.cfg.curriculum_steps,
                "start": tuple(self.cfg.resampling_time_range), "end": tuple(self.cfg.final_resampling_time_range)}

    def load_curriculum_state_dict(self, state):
        expected = self.curriculum_state_dict()
        if any(state.get(k) != expected[k] for k in ("total_steps", "start", "end")):
            raise ValueError("AMP command schedule changed. Resume with the original schedule parameters.")
        if not isinstance(state.get("steps"), int) or state["steps"] < 0:
            raise ValueError("Invalid AMP command curriculum position.")
        self._offset = state["steps"] - self._env.common_step_counter
        self._sent.clear()
        # The fresh scene already has an RSI pose matched to its first command.
        # Only the hold time depends on progress. Preserve the pose/command pair.
        self.time_left.uniform_(*self.hold_range)
        print(f"[AMP commands] restored step {self.completed_steps}/{self.cfg.curriculum_steps}, "
              f"hold={self.hold_range} s")


@configclass
class AmpVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = AmpVelocityCommand
    group_probabilities: tuple[float, ...] = GROUP_PROBABILITIES
    resampling_time_range: tuple[float, float] = (5.0, 10.0)
    final_resampling_time_range: tuple[float, float] = (2.0, 5.0)
    # Per-environment control steps. A short smoke run or --resume segment
    # must not redefine the denominator of the full training schedule.
    curriculum_steps: int = 20500 * 24
