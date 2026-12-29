"""V3.3-B keeps the V3.3-A.1 PPO schedule and 995D model."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v33a1_cfg import ComposableV33A1RunnerCfg, V33A1AlgorithmCfg


@configclass
class V33BAlgorithmCfg(V33A1AlgorithmCfg):
    class_name = "ComposableV33BPPO"


@configclass
class ComposableV33BRunnerCfg(ComposableV33A1RunnerCfg):
    experiment_name = "g1_composable_stage3_v33b_ppo_995d"
    algorithm: V33BAlgorithmCfg = V33BAlgorithmCfg()
