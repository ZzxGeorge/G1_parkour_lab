"""Fine-tune the B policy on the independent platform-size curriculum."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v33b_cfg import ComposableV33BRunnerCfg, V33BAlgorithmCfg


@configclass
class V33C2AlgorithmCfg(V33BAlgorithmCfg):
    class_name = "ComposableV33C2PPO"


@configclass
class ComposableV33C2RunnerCfg(ComposableV33BRunnerCfg):
    experiment_name = "g1_composable_stage3_v33c2_ppo_995d"
    algorithm: V33C2AlgorithmCfg = V33C2AlgorithmCfg()
    max_iterations = 500
