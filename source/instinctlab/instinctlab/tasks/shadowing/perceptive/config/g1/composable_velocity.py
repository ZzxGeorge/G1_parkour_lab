"""Stage 2 body-frame commands shared by the student and the Fusion teacher."""

import math

import torch
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.stage2_velocity import DIRECTION_COMMANDS, DIRECTIONS
from instinctlab.tasks.locomotion.mdp.amp_commands import COMMAND_RANGES, GROUPS
from instinctlab.tasks.locomotion.mdp.fusion_commands import FusionVelocityCommand, FusionVelocityCommandCfg


class ComposableVelocity(FusionVelocityCommand):
    """Run Fusion's command clock only on locomotion environments."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._mirror_buffer = env.scene["motion_reference"].motion_buffers["mirror"]
        self._eval_commands = self.vel_command_b.new_tensor(tuple(DIRECTION_COMMANDS.values()))
        self._eval_groups = self.group.new_tensor([
            GROUPS.index("pivot" if name.startswith("pivot_") else name) for name in DIRECTIONS
        ])
        # Isaac's default error averages would include skills. Stage 2 records
        # per-axis locomotion errors before auto-reset and before changing goals.
        self.metrics = {}

    def _update_metrics(self):
        pass

    def reset(self, env_ids=None):
        # Keep the native first draw and in-episode sequences on loco. The
        # continuous pure-forward draw (0.11–1.5) spans the full skill range.
        ids = self._ids if env_ids is None else self._ids[env_ids]
        logs = super().reset(ids)
        skill = self._mirror_buffer.sample_group[ids] != 0
        if self.cfg.direction == "random":
            command, group = self.vel_command_b[ids], self.group[ids]
            locked = skill
        else:
            index = (ids % len(DIRECTIONS) if self.cfg.direction == "all"
                     else torch.full_like(ids, DIRECTIONS.index(self.cfg.direction)))
            command, group = self._eval_commands[index], self._eval_groups[index]
            locked = torch.ones_like(skill)

        straight = torch.zeros_like(command)
        straight[:, 0].uniform_(*self.cfg.skill_speed)
        self.vel_command_b[ids] = torch.where(skill[:, None], straight, command)
        group = torch.where(skill, GROUPS.index("forward"), group)
        self.group[ids] = group
        self.is_standing_env[ids] = group == GROUPS.index("stand")
        # An infinite timer alone is insufficient: Fusion's integer segment
        # clock can force resampling as soon as its original prepare time ends.
        self.sequence[ids] = torch.where(locked, -1, self.sequence[ids])
        self.segment[ids] = torch.where(locked, -1, self.segment[ids])
        self.time_left[ids] = torch.where(locked, math.inf, self.time_left[ids])
        return logs


@configclass
class ComposableVelocityCfg(FusionVelocityCommandCfg):
    class_type: type = ComposableVelocity
    asset_name: str = "robot"
    heading_command: bool = False
    rel_heading_envs: float = 0.
    rel_standing_envs: float = .15
    ranges = FusionVelocityCommandCfg.Ranges(
        lin_vel_x=COMMAND_RANGES[0], lin_vel_y=COMMAND_RANGES[1], ang_vel_z=COMMAND_RANGES[2],
    )
    # Start at the trained teacher's final hold interval.
    resampling_time_range: tuple[float, float] = (2., 5.)
    skill_speed: tuple[float, float] = (.4, 1.2)
    direction: str = "random"
