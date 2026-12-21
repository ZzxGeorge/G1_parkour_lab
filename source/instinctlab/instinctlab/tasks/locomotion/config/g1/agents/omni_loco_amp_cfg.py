"""Standalone G1 AMP runner using the common G1 network and PPO parameters."""

import os

from isaaclab.utils import configclass

from instinct_rl.amp_features import (
    AMP_RUN_NAMES, DEFAULT_MOTION_PATH, DEFAULT_STYLE_COEF, DEFAULT_TASK_LERP, training_motion_path,
)
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

from .instinct_rl_ppo_cfg import AlgorithmCfg, NormalizersCfg, PolicyCfg


@configclass
class OmniLocoAmpAlgorithmCfg(AlgorithmCfg):
    class_name = "OmniLocoAmpPPO"
    motion_dir: str = DEFAULT_MOTION_PATH
    amp_dataset: str = "mixed"
    discriminator_reward_coef: float = DEFAULT_STYLE_COEF
    amp_task_reward_lerp: float = DEFAULT_TASK_LERP
    amp_discr_hidden_dims: list[int] = [1024, 512, 256]
    amp_replay_buffer_size: int = 100_000
    amp_num_preload_transitions: int = 200_000
    discriminator_gradient_penalty_coef: float = 10.0
    optimizer_class_name = "Adam"
    entropy_coef = 0.005


@configclass
class G1OmniLocoAmpPlayRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    # PPO's loader reads the same actor, critic and normalizers, ignoring D.
    policy: PolicyCfg = PolicyCfg()
    algorithm: AlgorithmCfg = AlgorithmCfg()
    normalizers: NormalizersCfg = NormalizersCfg()
    num_steps_per_env = 24
    save_interval = 500
    max_iterations = 20500
    load_run = None
    experiment_name = "g1_unified_omni_loco_amp"


@configclass
class G1OmniLocoAmpRunnerCfg(G1OmniLocoAmpPlayRunnerCfg):
    algorithm: OmniLocoAmpAlgorithmCfg = OmniLocoAmpAlgorithmCfg()

    def __post_init__(self):
        self.algorithm.motion_dir = training_motion_path(os.environ.get("AMP_MOTION_DIR") or self.algorithm.motion_dir)
        self.run_name = AMP_RUN_NAMES[self.algorithm.amp_dataset]
