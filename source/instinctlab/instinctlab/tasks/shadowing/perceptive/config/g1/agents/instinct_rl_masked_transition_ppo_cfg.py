"""PPO initialization and KL-adaptive learning rates for the two-group task."""

from isaaclab.utils import configclass
from .instinct_rl_unified_height_ppo_cfg import G1UnifiedHeightPpoRunnerCfg, UnifiedHeightPpoAlgorithmCfg
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)


@configclass
class MaskedTransitionPpoAlgorithmCfg(UnifiedHeightPpoAlgorithmCfg):
    learning_rate = 1e-5
    schedule = "adaptive"
    desired_kl = 0.01
    clip_param = 0.1
    num_learning_epochs = 3
    entropy_coef = 0.0005


@configclass
class G1MaskedTransitionPpoRunnerCfg(G1UnifiedHeightPpoRunnerCfg):
    algorithm: MaskedTransitionPpoAlgorithmCfg = MaskedTransitionPpoAlgorithmCfg()
    experiment_name = "g1_masked_transition_ppo"
    run_name = "distance_masks"


@configclass
class G1MaskedTransitionPpoHist5RunnerCfg(G1MaskedTransitionPpoRunnerCfg):
    experiment_name = "g1_masked_transition_ppo_hist5"
    student_obs_schema = [(name, dim * 5) for name, dim in zip(OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS)]


@configclass
class G1MaskedTransitionPpoPlayRunnerCfg(G1MaskedTransitionPpoRunnerCfg):
    requires_student_init = False
    max_iterations = 0


@configclass
class G1MaskedTransitionPpoHist5PlayRunnerCfg(G1MaskedTransitionPpoHist5RunnerCfg):
    requires_student_init = False
    max_iterations = 0
