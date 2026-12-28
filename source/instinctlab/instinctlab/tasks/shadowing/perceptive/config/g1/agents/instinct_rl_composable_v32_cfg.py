"""Fine-tune a complete V3.1 checkpoint, never a Stage 2 actor alone."""

from isaaclab.utils import configclass

from .instinct_rl_composable_v31_cfg import ComposableV31RunnerCfg, V31AlgorithmCfg


@configclass
class V32AlgorithmCfg(V31AlgorithmCfg):
    class_name = "ComposableV32PPO"
    critic_warmup_iterations = 0
    replay_collect_during_warmup = False


@configclass
class ComposableV32RunnerCfg(ComposableV31RunnerCfg):
    experiment_name = "g1_composable_stage3_v32_ppo_995d"
    run_name = "finetune"
    requires_student_init = False
    max_iterations = 500
    save_interval = 100
    algorithm: V32AlgorithmCfg = V32AlgorithmCfg()

    def __post_init__(self):
        super().__post_init__()
        self.init_checkpoint = None
        self.algorithm.fusion_checkpoint = None
