"""Stage 5A. The online actor has the 4A layout, the new asymmetric critic has C.2's hidden widths."""

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.depth_stage4a import DEPTH_DIM, DEPTH_SCHEMA, PROPRIO_DIM
from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT
from instinctlab.utils.wrappers.instinct_rl import InstinctRlNormalizerCfg, InstinctRlOnPolicyRunnerCfg
from .instinct_rl_composable_depth_stage4a_cfg import Stage4APlayRunnerCfg
from .instinct_rl_unified_depth_dagger_cfg import DepthNormalizersCfg, UnifiedDepthPolicyCfg
from .instinct_rl_unified_height_ppo_cfg import UnifiedHeightPpoAlgorithmCfg


@configclass
class Stage5ANormalizersCfg(DepthNormalizersCfg):
    critic: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()


@configclass
class Stage5ABaseAlgorithmCfg(UnifiedHeightPpoAlgorithmCfg):
    class_name = "ComposableDepthStage5APPO"
    critic_warmup_iterations: int = 300
    critic_warmup_learning_rate: float = 1.e-4
    learning_rate = 1.e-5
    schedule = "fixed"
    num_learning_epochs = 3
    num_mini_batches = 4
    clip_param = .15
    clip_min_std = .03
    entropy_coef = .0005
    group_adv_norm: bool = True
    selection_flat_tolerance: float = .10
    fusion_manifest: str = "data/amp_fusion/v1/manifest.json"
    keep_enabled: bool = True
    reference_obs_mode: str = "stage4a"
    keep_loco: float = .25
    keep_fast_turn: float = .15
    keep_approach: float = .25
    keep_up_core: float = .50
    keep_down_core: float = .50


@configclass
class Stage5AAlgorithmCfg(Stage5ABaseAlgorithmCfg):
    keep_follow: float = .25


@configclass
class Stage5ARunnerCfg(InstinctRlOnPolicyRunnerCfg):
    experiment_name = EXPERIMENT
    run_name = "d435i_dr"
    policy: UnifiedDepthPolicyCfg = UnifiedDepthPolicyCfg(init_noise_std=.05, critic_hidden_dims=[256, 128, 128])
    algorithm: Stage5AAlgorithmCfg = Stage5AAlgorithmCfg()
    normalizers: Stage5ANormalizersCfg = Stage5ANormalizersCfg()
    frozen_normalizers = ["policy"]
    requires_student_init = True
    requires_teacher_checkpoint = False
    init_checkpoint: str | None = None
    amp_source_checkpoint: str | None = None
    student_obs_schema = list(DEPTH_SCHEMA)
    num_steps_per_env = 24
    init_at_random_ep_len = False
    max_iterations = 3000
    save_interval = 250

    def __post_init__(self):
        self.normalizers.policy.passthrough_slices = [(PROPRIO_DIM, DEPTH_DIM)]


@configclass
class Stage5APlayRunnerCfg(Stage4APlayRunnerCfg):
    experiment_name = EXPERIMENT
    run_name = "d435i_play"
