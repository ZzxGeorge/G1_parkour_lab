"""Heading stability fine-tuning with the original 995D policy interface."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.v33a1_stage3 import V33A1Settings, V33A1State
from .composable_v321_cfg import ComposableV321Env, ComposableV321EnvCfg
from .composable_v33a1_velocity import V33A1CommandsCfg


@configclass
class ComposableV33A1EnvCfg(ComposableV321EnvCfg):
    v3: V33A1Settings = field(default_factory=V33A1Settings)
    commands: V33A1CommandsCfg = V33A1CommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V33A1_995D"


class ComposableV33A1Env(ComposableV321Env):
    state_type = V33A1State
