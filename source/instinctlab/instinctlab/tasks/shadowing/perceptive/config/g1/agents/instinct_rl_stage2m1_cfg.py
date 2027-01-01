"""Stage 2M.1. The 995D student is the only deployable policy."""
from isaaclab.utils import configclass

from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg
from .instinct_rl_composable_height_cfg import HeightAlgorithmCfg
from .instinct_rl_unified_height_dagger_cfg import (
    G1UnifiedHeightDaggerPlayRunnerCfg,
    UnifiedHeightNormalizersCfg,
    UnifiedHeightPolicyCfg,
)

EXPERIMENT = "g1_composable_stage2m1_dagger_995d"


@configclass
class Stage2M1AlgorithmCfg(HeightAlgorithmCfg):
    class_name = "Stage2M1DAgger"
    learning_rate = 1.e-4
    optimizer_class_name = "Adam"
    group_weights = [.40, .15, .15, .15, .15]
    resume_training = False
    training_settings: dict = {}
    policy_normalizer_mode = "c2_frozen"
    # The launcher resolves these paths before gym.make, including the saved paths on resume.
    teachers = [
        dict(name="c2", route_id=0, obs_group="policy", checkpoint="",
             expected_obs_dim=995, expected_action_dim=29, require_normalizer=True),
        dict(name="step35", route_id=1, obs_group="teacher_step35", checkpoint="",
             expected_obs_dim=448, expected_action_dim=29, require_normalizer=True,
             expected_algorithm_class="Step35TeacherPPO"),
        dict(name="fusion", route_id=2, obs_group="teacher_fusion", checkpoint="",
             expected_obs_dim=368, expected_action_dim=29, require_normalizer=True,
             expected_algorithm_class="OmniLocoAmpFusionPPO"),
    ]


@configclass
class Stage2M1RunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg()
    algorithm: Stage2M1AlgorithmCfg = Stage2M1AlgorithmCfg()
    normalizers: UnifiedHeightNormalizersCfg = UnifiedHeightNormalizersCfg()
    frozen_normalizers = ["policy"]
    experiment_name = EXPERIMENT
    run_name = "C2_Step35_995D"
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 250
    log_interval = 1
    load_run = None


@configclass
class Stage2M1PlayRunnerCfg(G1UnifiedHeightDaggerPlayRunnerCfg):
    experiment_name = EXPERIMENT
    frozen_normalizers = ["policy"]
