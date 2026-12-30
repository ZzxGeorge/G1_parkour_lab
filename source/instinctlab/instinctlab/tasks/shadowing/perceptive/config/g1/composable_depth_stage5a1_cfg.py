"""Stage 5A.1 uses the 5A sensor pair at full strength from the first capture."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.depth_stage5a import PushCfg
from .composable_depth_stage5a_cfg import ComposableDepthStage5AEnvCfg, ComposableDepthStage5AEnvCfg_PLAY
from .stage5a_sensors import Stage5ASensorCfg


@configclass
class ComposableDepthStage5A1EnvCfg(ComposableDepthStage5AEnvCfg):
    sensors: Stage5ASensorCfg = field(default_factory=lambda: Stage5ASensorCfg(curriculum_enabled=False, fixed_alpha=1.))
    push: PushCfg = field(default_factory=lambda: PushCfg(enabled=False))

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage5A1_6612D"
        self.scene.num_envs = 2048


@configclass
class ComposableDepthStage5A1EnvCfg_PLAY(ComposableDepthStage5AEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage5A1_6612D_Play"
