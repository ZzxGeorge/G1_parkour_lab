"""Stage 3A. Keep the 995D actor, use a fresh asymmetric critic and no teachers."""

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinctlab.utils.wrappers.instinct_rl import InstinctRlNormalizerCfg
from .instinct_rl_unified_height_dagger_cfg import UnifiedHeightNormalizersCfg, UnifiedHeightPolicyCfg
from .instinct_rl_unified_height_ppo_cfg import G1UnifiedHeightPpoRunnerCfg, UnifiedHeightPpoAlgorithmCfg


@configclass
class TransitionNormalizersCfg(UnifiedHeightNormalizersCfg):
    critic: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()


@configclass
class TransitionAlgorithmCfg(UnifiedHeightPpoAlgorithmCfg):
    class_name = "ComposableTransitionPPO"
    critic_warmup_iterations = 300
    critic_warmup_learning_rate = 1.e-4
    learning_rate = 3.e-5
    schedule = "fixed"
    num_learning_epochs = 3
    num_mini_batches = 4
    clip_param = .15
    gamma = .99
    lam = .95
    max_grad_norm = 1.
    entropy_coef = .0005
    clip_min_std = .03
    action_keep_coef = 1.
    action_keep_late_weight = .25
    selection_flat_tolerance = .10  # m/s above the first paired natural window


@configclass
class ComposableTransitionRunnerCfg(G1UnifiedHeightPpoRunnerCfg):
    # Inherit the STAGE3_STUDENT_CHECKPOINT fallback and the existing PPO entry point.
    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg(init_noise_std=.10)
    algorithm: TransitionAlgorithmCfg = TransitionAlgorithmCfg()
    normalizers: TransitionNormalizersCfg = TransitionNormalizersCfg()
    experiment_name = "g1_composable_transition_ppo_995d"
    run_name = "natural"
    requires_student_init = True
    student_obs_schema = list(STUDENT_SCHEMA)
    frozen_normalizers = ["policy"]
    init_at_random_ep_len = False
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 250
