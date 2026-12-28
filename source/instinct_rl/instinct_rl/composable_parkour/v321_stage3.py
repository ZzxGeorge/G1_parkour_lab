"""V3.2.1 keeps the V3.2 clock, recovery events and rewards unchanged."""

from dataclasses import dataclass, field

import torch

from .v32_stage3 import V32Settings, V32State
from .v321_commands import V321CommandCfg, V321Commands
from .v321_metrics import V321Metrics


@dataclass
class V321Settings(V32Settings):
    commands: V321CommandCfg = field(default_factory=V321CommandCfg)
    replay_augmentation_enabled: bool = True
    replay_augmentation_probability: float = .50
    replay_augmentation_start_s: float = .20
    perturbation_enabled: bool = False
    perturbation_probability: float = .15
    perturbation_vy: float = .20
    perturbation_wz: float = .30


class V321State(V32State):
    commands_type = V321Commands
    metrics_type = V321Metrics

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entry_motion = torch.zeros_like(self.entry_command)
        if self.v3.perturbation_enabled:
            self.row_ids = torch.arange(len(self.tick), device=self.tick.device)
            self.kick = torch.zeros_like(self.entry_command)

    def draw(self, ids):
        return self.commands.draw(ids, super().draw(ids))

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        self.entry_motion[ids] = 0.
        if self.v3.perturbation_enabled:
            self.kick[ids] = torch.rand(len(ids), 3, device=ids.device)

    def _on_entry(self, ids, trigger):
        # Measure before applying any kick. Use the same yaw frame as the velocity reward.
        yaw = self.robot_data.heading_w[ids]
        vel = self.robot_data.root_com_vel_w[ids]
        c, s = yaw.cos(), yaw.sin()
        angle = self.heading[ids]
        measured = torch.stack((torch.atan2(angle.sin(), angle.cos()),
                                c * vel[:, 1] - s * vel[:, 0], vel[:, 5]), 1)
        self.entry_motion[ids] = torch.where(trigger[:, None], measured, self.entry_motion[ids])

        cfg = self.v3
        if cfg.perturbation_enabled:
            selected = trigger & (self.kick[ids, 0] < cfg.perturbation_probability)
            rows = self.row_ids[ids][selected]
            if len(rows):
                delta = 2. * self.kick[rows, 1:] - 1.
                lateral = cfg.perturbation_vy * delta[:, 0]
                # PhysX expects COM velocity in world axes. Preserve vertical speed, roll and pitch.
                updated = vel[selected]
                updated[:, 0] -= s[selected] * lateral
                updated[:, 1] += c[selected] * lateral
                updated[:, 5] += cfg.perturbation_wz * delta[:, 1]
                self.write_velocity(updated, env_ids=rows)

    def metrics(self):
        return {**super().metrics(), **self.commands.metrics()}
