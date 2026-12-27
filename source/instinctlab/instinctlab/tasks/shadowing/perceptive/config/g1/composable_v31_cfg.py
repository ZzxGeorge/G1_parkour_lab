"""V3.1 reuses the V3 observations, command publisher, original clips and platform."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.v31_stage3 import V31Settings, V31State
from .composable_v3_cfg import ComposableV3Env, ComposableV3EnvCfg


@configclass
class ComposableV31EnvCfg(ComposableV3EnvCfg):
    v3: V31Settings = field(default_factory=V31Settings)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V31_995D"


class ComposableV31Env(ComposableV3Env):
    state_type = V31State
