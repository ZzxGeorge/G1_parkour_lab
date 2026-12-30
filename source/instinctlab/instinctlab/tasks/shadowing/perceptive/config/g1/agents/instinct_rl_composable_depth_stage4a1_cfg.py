"""Stage 4A.1. The original 4A network receives the full-strength 5A.1 sensor stream."""

from dataclasses import field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT_4A1, HIDDEN
from instinct_rl.composable_parkour.depth_stage4a1 import DEFAULT_STUDENT
from .instinct_rl_composable_depth_stage4a_cfg import Stage4AAlgorithmCfg, Stage4APlayRunnerCfg, Stage4ARunnerCfg
from .instinct_rl_unified_depth_dagger_cfg import DepthEncodersCfg


@configclass
class Stage4A1PolicyCfg:
    class_name = "instinct_rl.composable_parkour.depth_stage4a1:DepthDaggerActor"
    encoder_configs: DepthEncodersCfg = DepthEncodersCfg()
    actor_hidden_dims: list = list(HIDDEN)


@configclass
class Stage4A1AlgorithmCfg(Stage4AAlgorithmCfg):
    class_name = "ComposableDepthStage4A1Dagger"
    learning_rate = 3.e-5
    policy_normalizer_mode = "stage4a_frozen"
    teacher_takeover_probability: float = 0.
    rollout_mode = "student"
    teacher_rollin_start_prob = 0.
    teacher_rollin_end_prob = 0.
    teacher_rollin_decay_iterations = 0
    training_settings: dict = field(default_factory=dict)


@configclass
class Stage4A1RunnerCfg(Stage4ARunnerCfg):
    policy: Stage4A1PolicyCfg = Stage4A1PolicyCfg()
    algorithm: Stage4A1AlgorithmCfg = Stage4A1AlgorithmCfg()
    experiment_name = EXPERIMENT_4A1
    run_name = "d435i_dr"
    logger = "wandb"
    wandb_project = "G1_Stage4A1"
    requires_student_init = True
    init_checkpoint: str | None = DEFAULT_STUDENT
    frozen_normalizers = ["policy"]
    max_iterations = 2000


@configclass
class Stage4A1PlayRunnerCfg(Stage4APlayRunnerCfg):
    experiment_name = EXPERIMENT_4A1
