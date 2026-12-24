"""Stage 2 uses the existing height MLP and optimizer, without legacy clip selection."""

import os

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

from .instinct_rl_unified_height_dagger_cfg import (
    G1UnifiedHeightDaggerPlayRunnerCfg,
    UnifiedHeightDaggerAlgorithmCfg,
    UnifiedHeightNormalizersCfg,
    UnifiedHeightPolicyCfg,
)


EXPERIMENT = "g1_composable_height_dagger_995d"
LOCO = (
    "logs/instinct_rl/g1_unified_omni_loco_amp_fusion/"
    "20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt"
)
MIRROR = (
    "logs/instinct_rl/g1_composable_climb58_mirror/"
    "20261224_001118_Climb58Mirror_edge_from20261223_143950/model_19000.pt"
)


@configclass
class HeightAlgorithmCfg(UnifiedHeightDaggerAlgorithmCfg):
    class_name = "ComposableHeightDagger"
    student_obs_dim = STUDENT_DIM
    student_obs_schema = list(STUDENT_SCHEMA)
    loss_weight_obs_group: str | None = None
    teachers = [
        dict(name="loco", route_id=0, obs_group="teacher_loco", checkpoint=LOCO,
             expected_obs_dim=368, expected_action_dim=29, require_normalizer=True,
             expected_algorithm_class="OmniLocoAmpFusionPPO"),
        dict(name="mirror", route_id=1, obs_group="teacher_mirror", checkpoint=MIRROR,
             expected_obs_dim=448, expected_action_dim=29, require_normalizer=True,
             expected_algorithm_class="MirrorTeacherPPO"),
    ]


@configclass
class ComposableHeightRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg()
    algorithm: HeightAlgorithmCfg = HeightAlgorithmCfg()
    normalizers: UnifiedHeightNormalizersCfg = UnifiedHeightNormalizersCfg()
    experiment_name = EXPERIMENT
    run_name = "Fusion_Mirror"
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 500
    log_interval = 1
    load_run = None

    def __post_init__(self):
        for spec, variable in zip(self.algorithm.teachers, ("STAGE2_LOCO_CHECKPOINT", "STAGE2_CLIMB58_CHECKPOINT")):
            spec["checkpoint"] = os.environ.get(variable) or spec["checkpoint"]


@configclass
class ComposableHeightPlayRunnerCfg(G1UnifiedHeightDaggerPlayRunnerCfg):
    experiment_name = EXPERIMENT
