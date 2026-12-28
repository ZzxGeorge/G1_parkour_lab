"""Stage 3 V3.2.1 compound-command transitions on the unchanged V3.2 scene."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.v321_stage3 import V321Settings, V321State
from .composable_v32_cfg import ComposableV32Env, ComposableV32EnvCfg


@configclass
class ComposableV321EnvCfg(ComposableV32EnvCfg):
    v3: V321Settings = field(default_factory=V321Settings)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V321_995D"


class ComposableV321Env(ComposableV32Env):
    state_type = V321State

    def _make_transition(self, buf):
        stage = super()._make_transition(buf)
        if stage.v3.perturbation_enabled:
            stage.write_velocity = self.scene["robot"].write_root_com_velocity_to_sim
        return stage
