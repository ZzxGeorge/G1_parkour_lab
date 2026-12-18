"""Conservative PPO fine-tuning of the distilled height actor; no teacher or AMP."""

import os
from isaaclab.utils import configclass
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg, InstinctRlPpoAlgorithmCfg
from .instinct_rl_unified_height_dagger_cfg import UnifiedHeightPolicyCfg, UnifiedHeightNormalizersCfg
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)


@configclass
class UnifiedHeightPpoAlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    class_name = "PPO"
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.001
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 5e-5
    optimizer_class_name = "Adam"
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0
    clip_min_std = 0.05


@configclass
class G1UnifiedHeightPpoRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg(init_noise_std=0.15)
    algorithm: UnifiedHeightPpoAlgorithmCfg = UnifiedHeightPpoAlgorithmCfg()
    normalizers: UnifiedHeightNormalizersCfg = UnifiedHeightNormalizersCfg()
    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 500
    log_interval = 1
    experiment_name = "g1_unified_height_ppo"
    run_name = "no_amp_start12pct"
    load_run = None
    requires_student_init = True
    init_checkpoint: str | None = None
    frozen_normalizers = ["policy"]
    student_obs_schema = list(zip(OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS))
    init_at_random_ep_len = False

    def __post_init__(self):
        self.init_checkpoint = os.environ.get("STAGE3_STUDENT_CHECKPOINT")


@configclass
class G1UnifiedHeightPpoHist5RunnerCfg(G1UnifiedHeightPpoRunnerCfg):
    experiment_name = "g1_unified_height_ppo_hist5"
    student_obs_schema = [(name, dim * 5) for name, dim in zip(OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS)]


@configclass
class G1UnifiedHeightPpoPlayRunnerCfg(G1UnifiedHeightPpoRunnerCfg):
    requires_student_init = False
    max_iterations = 0


@configclass
class G1UnifiedHeightPpoHist5PlayRunnerCfg(G1UnifiedHeightPpoHist5RunnerCfg):
    requires_student_init = False
    max_iterations = 0
