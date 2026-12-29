"""Stage 4A reuses the unified depth encoder and DAgger schedule with a C.2 labeler."""

from dataclasses import field

from isaaclab.utils import configclass
from instinct_rl.composable_parkour.depth_stage4a import (
    DEFAULT_TEACHER, DEPTH_DIM, DEPTH_SCHEMA, EXPERIMENT, PROPRIO_DIM,
)
from .instinct_rl_unified_depth_dagger_cfg import (
    G1UnifiedDepthDaggerRunnerCfg, UnifiedDepthDaggerAlgorithmCfg, UnifiedHeightPpoAlgorithmCfg,
)


@configclass
class Stage4AAlgorithmCfg(UnifiedDepthDaggerAlgorithmCfg):
    class_name = "ComposableDepthDagger"
    student_obs_dim = DEPTH_DIM
    student_obs_schema = list(DEPTH_SCHEMA)
    teachers = [dict(name="c2", route_id=0, checkpoint=DEFAULT_TEACHER, obs_group="teacher",
                     expected_obs_dim=995, expected_action_dim=29, require_normalizer=True)]
    camera_metadata: dict = field(default_factory=dict)
    optimizer_class_name = "Adam"


@configclass
class Stage4ARunnerCfg(G1UnifiedDepthDaggerRunnerCfg):
    algorithm: Stage4AAlgorithmCfg = Stage4AAlgorithmCfg()
    experiment_name = EXPERIMENT
    run_name = "d435i"
    max_iterations = 3000
    save_interval = 250
    init_at_random_ep_len = False

    def __post_init__(self):
        self.normalizers.policy.passthrough_slices = [(PROPRIO_DIM, DEPTH_DIM)]


@configclass
class Stage4APlayRunnerCfg(Stage4ARunnerCfg):
    # Keep registration usable by clients that inspect the generic runner. Play loads the actor directly.
    algorithm: UnifiedHeightPpoAlgorithmCfg = UnifiedHeightPpoAlgorithmCfg(value_loss_coef=0.)
    requires_teacher_checkpoint = False
    max_iterations = 0
