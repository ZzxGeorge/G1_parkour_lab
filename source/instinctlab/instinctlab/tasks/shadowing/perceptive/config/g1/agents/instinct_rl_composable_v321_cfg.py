"""Fine-tune V3.2 with compound skill commands and the existing frozen anchors."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v32_cfg import ComposableV32RunnerCfg, V32AlgorithmCfg


@configclass
class V321AlgorithmCfg(V32AlgorithmCfg):
    class_name = "ComposableV321PPO"


@configclass
class ComposableV321RunnerCfg(ComposableV32RunnerCfg):
    experiment_name = "g1_composable_stage3_v321_ppo_995d"
    algorithm: V321AlgorithmCfg = V321AlgorithmCfg()
