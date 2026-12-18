"""One frozen unified PPO teacher -> depth CNN + proprioception MLP DAgger."""

from isaaclab.utils import configclass
from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlConv2dHeadCfg, InstinctRlEncoderActorCriticCfg, InstinctRlNormalizerCfg,
    InstinctRlOnPolicyRunnerCfg,
)
from .instinct_rl_unified_height_dagger_cfg import UnifiedHeightDaggerAlgorithmCfg
from .instinct_rl_unified_height_ppo_cfg import UnifiedHeightPpoAlgorithmCfg
from ..depth_distillation_utils import DEPTH_HEIGHT, DEPTH_WIDTH, DEPTH_HISTORY
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)


DEPTH_DIM = DEPTH_HISTORY * DEPTH_HEIGHT * DEPTH_WIDTH


@configclass
class DepthEncodersCfg:
    @configclass
    class DepthCfg(InstinctRlConv2dHeadCfg):
        channels = [16, 32, 64]
        kernel_sizes = [3, 3, 3]
        strides = [2, 2, 2]
        paddings = [1, 1, 1]
        hidden_sizes = []
        nonlinearity = "ELU"
        output_size = 64
        component_names = ["depth_image"]
        takeout_input_components = True
    depth = DepthCfg()


@configclass
class UnifiedDepthPolicyCfg(InstinctRlEncoderActorCriticCfg):
    init_noise_std = 0.05
    actor_hidden_dims = [256, 128, 128]
    critic_hidden_dims = [128, 128]
    activation = "elu"
    encoder_configs = DepthEncodersCfg()
    critic_encoder_configs = None


@configclass
class UnifiedDepthDaggerAlgorithmCfg(UnifiedHeightDaggerAlgorithmCfg):
    student_obs_dim = 96 + DEPTH_DIM
    student_obs_schema = list(zip(OMNI_LOCO_OBSERVATION_TERMS[1:], OMNI_LOCO_OBSERVATION_DIMS[1:])) + [
        ("depth_image", DEPTH_DIM)]
    loss_weight_obs_group = None
    teachers = [{
        "name": "unified_height_ppo", "route_id": 0, "checkpoint": "",
        # Hist5 height teacher; the base student still uses single-frame proprio.
        "obs_group": "teacher_height", "expected_obs_dim": 3115,
        "expected_action_dim": 29, "action_adapter": "identity", "loss_weight": 1.0,
        "expected_algorithm_class": "PPO", "require_normalizer": True,
    }]


@configclass
class DepthPolicyNormalizerCfg(InstinctRlNormalizerCfg):
    class_name = "EmpiricalNormalizationWithPassthrough"
    passthrough_slices: list = [(96, 96 + DEPTH_DIM)]


@configclass
class DepthNormalizersCfg:
    policy = DepthPolicyNormalizerCfg()


@configclass
class G1UnifiedDepthDaggerRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy = UnifiedDepthPolicyCfg()
    algorithm = UnifiedDepthDaggerAlgorithmCfg()
    normalizers = DepthNormalizersCfg()
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    log_interval = 1
    experiment_name = "g1_unified_depth_dagger"
    run_name = "d435_depth"
    resume = False
    load_run = None
    requires_teacher_checkpoint = True


@configclass
class G1UnifiedDepthDaggerHist5RunnerCfg(G1UnifiedDepthDaggerRunnerCfg):
    experiment_name = "g1_unified_depth_dagger_hist5"

    def __post_init__(self):
        self.algorithm.student_obs_dim = 480 + DEPTH_DIM
        self.algorithm.student_obs_schema = [(name, dim * 5) for name, dim in zip(
            OMNI_LOCO_OBSERVATION_TERMS[1:], OMNI_LOCO_OBSERVATION_DIMS[1:])] + [("depth_image", DEPTH_DIM)]
        self.algorithm.teachers[0]["expected_obs_dim"] = 3115
        self.normalizers.policy.passthrough_slices = [(480, 480 + DEPTH_DIM)]


@configclass
class G1UnifiedDepthDaggerPlayRunnerCfg(G1UnifiedDepthDaggerRunnerCfg):
    # An inference container only: no teacher is constructed during Play.
    algorithm = UnifiedHeightPpoAlgorithmCfg(value_loss_coef=0.0)
    requires_teacher_checkpoint = False
    max_iterations = 0


@configclass
class G1UnifiedDepthDaggerHist5PlayRunnerCfg(G1UnifiedDepthDaggerPlayRunnerCfg):
    experiment_name = "g1_unified_depth_dagger_hist5"

    def __post_init__(self):
        self.normalizers.policy.passthrough_slices = [(480, 480 + DEPTH_DIM)]
