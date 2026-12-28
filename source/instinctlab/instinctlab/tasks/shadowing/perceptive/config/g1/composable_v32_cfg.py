"""V3.2 changes the locomotion distribution only. The V3 critic reads stage.deadline."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.v32_checkpoint import sync_scene
from instinct_rl.composable_parkour.v32_stage3 import V32Settings, V32State
from .composable_v31_cfg import ComposableV31Env, ComposableV31EnvCfg
from .composable_v32_velocity import V32CommandsCfg


@configclass
class ComposableV32EnvCfg(ComposableV31EnvCfg):
    group_fractions: tuple = (.40, .30, .30)
    v3: V32Settings = field(default_factory=V32Settings)
    commands: V32CommandsCfg = V32CommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V32_995D"
        sync_scene(self)


class ComposableV32Env(ComposableV31Env):
    state_type = V32State
