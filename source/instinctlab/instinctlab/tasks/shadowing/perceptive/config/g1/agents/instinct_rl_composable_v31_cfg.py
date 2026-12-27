"""Stage 3 V3.1 uses separate skill losses and successful UP replay."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v3_cfg import ComposableV3RunnerCfg, V3AlgorithmCfg


@configclass
class V31AlgorithmCfg(V3AlgorithmCfg):
    class_name = "ComposableV31PPO"
    split_skill_bc: bool = True
    up_bc_coef: float = .50
    down_bc_coef: float = .25
    replay_enabled: bool = True
    replay_capacity: int = 16384
    replay_batch_size: int = 256
    replay_coef: float = .25
    replay_collect_during_warmup: bool = True


@configclass
class ComposableV31RunnerCfg(ComposableV3RunnerCfg):
    experiment_name = "g1_composable_stage3_v31_ppo_995d"
    max_iterations = 1500
    algorithm: V31AlgorithmCfg = V31AlgorithmCfg()
