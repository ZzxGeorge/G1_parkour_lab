"""Standalone G1 AMP runner using the common G1 network and PPO parameters."""

import os

from isaaclab.utils import configclass

from instinct_rl.amp_features import AMP_POLICY_DIM, DEFAULT_MOTION_PATH, training_motion_path
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

from .instinct_rl_ppo_cfg import AlgorithmCfg, NormalizersCfg, PolicyCfg


@configclass
class OmniLocoAmpAlgorithmCfg(AlgorithmCfg):
    class_name = "OmniLocoAmpPPO"
    motion_dir: str = DEFAULT_MOTION_PATH
    discriminator_reward_coef: float = 0.002  # per control step, no second dt
    discriminator_loss_func: str = "BCEWithLogitsLoss"
    discriminator_reward_type: str = "log"
    discriminator_kwargs: dict = {"hidden_sizes": [256, 128], "nonlinearity": "ELU"}
    discriminator_optimizer_kwargs: dict = {"lr": 1.0e-4, "weight_decay": 1.0e-4}
    discriminator_gradient_penalty_coef: float = 10.0
    discriminator_batch_size: int = 4096
    discriminator_updates: int = 4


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
        self.run_name = f"amp_obs{AMP_POLICY_DIM}_scale1_walkandrun"
