"""Fine-tune the complete V3.2.1 policy with the new heading reward."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v321_cfg import ComposableV321RunnerCfg, V321AlgorithmCfg


@configclass
class V33A1AlgorithmCfg(V321AlgorithmCfg):
    class_name = "ComposableV33A1PPO"
    learning_rate = 1.e-5


@configclass
class ComposableV33A1RunnerCfg(ComposableV321RunnerCfg):
    experiment_name = "g1_composable_stage3_v33a1_ppo_995d"
    algorithm: V33A1AlgorithmCfg = V33A1AlgorithmCfg()
    max_iterations = 1000
    save_interval = 100
