"""Depth PPO with critic warmup and a frozen climb-only DAgger action anchor; no AMP."""

from isaaclab.utils import configclass

from .instinct_rl_masked_transition_ppo_cfg import G1MaskedTransitionPpoRunnerCfg, MaskedTransitionPpoAlgorithmCfg
from .instinct_rl_unified_depth_dagger_cfg import (
    UnifiedDepthPolicyCfg, DepthNormalizersCfg, DEPTH_DIM,
)
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)


@configclass
class MaskedTransitionDepthPpoAlgorithmCfg(MaskedTransitionPpoAlgorithmCfg):
    class_name = "ActionKeepPPO"
    critic_warmup_iterations = 500
    critic_warmup_learning_rate = 1e-4
    action_keep_coef = 1.0
    action_keep_late_weight = 1.0
    # Explicitly override old checkpoints' weaker late-stage weight on resume.
    # Set None to restore the checkpoint's value without an override.
    action_keep_late_weight_on_resume = 1.0


@configclass
class G1MaskedTransitionDepthPpoRunnerCfg(G1MaskedTransitionPpoRunnerCfg):
    algorithm = MaskedTransitionDepthPpoAlgorithmCfg()
    policy = UnifiedDepthPolicyCfg(init_noise_std=0.05)
    normalizers = DepthNormalizersCfg()
    experiment_name = "g1_masked_transition_depth_ppo"
    run_name = "distance_masks_depth"
    requires_teacher_checkpoint = False
    student_obs_schema = list(zip(OMNI_LOCO_OBSERVATION_TERMS[1:], OMNI_LOCO_OBSERVATION_DIMS[1:])) + [
        ("depth_image", DEPTH_DIM)]


@configclass
class G1MaskedTransitionDepthPpoHist5RunnerCfg(G1MaskedTransitionDepthPpoRunnerCfg):
    experiment_name = "g1_masked_transition_depth_ppo_hist5"
    student_obs_schema = [(name, dim * 5) for name, dim in zip(
        OMNI_LOCO_OBSERVATION_TERMS[1:], OMNI_LOCO_OBSERVATION_DIMS[1:])] + [("depth_image", DEPTH_DIM)]

    def __post_init__(self):
        super().__post_init__()
        self.normalizers.policy.passthrough_slices = [(480, 480 + DEPTH_DIM)]


@configclass
class G1MaskedTransitionDepthPpoPlayRunnerCfg(G1MaskedTransitionDepthPpoRunnerCfg):
    requires_student_init = False
    max_iterations = 0


@configclass
class G1MaskedTransitionDepthPpoHist5PlayRunnerCfg(G1MaskedTransitionDepthPpoHist5RunnerCfg):
    requires_student_init = False
    max_iterations = 0
