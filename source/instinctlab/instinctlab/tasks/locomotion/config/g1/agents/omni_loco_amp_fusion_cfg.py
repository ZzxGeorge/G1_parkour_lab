"""Hydra-visible Fusion defaults. Play has no motion prior or dataset dependency."""

import os

from isaaclab.utils import configclass

from instinct_rl.amp_fusion.sampling import DEFAULT_BUCKET_PROBS
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

from .instinct_rl_ppo_cfg import AlgorithmCfg, NormalizersCfg, PolicyCfg


@configclass
class FusionAlgorithmCfg(AlgorithmCfg):
    class_name = "OmniLocoAmpFusionPPO"
    optimizer_class_name = "Adam"
    entropy_coef = 0.005
    fusion_manifest: str = ""
    expert_sampling: str = "stratified"
    bucket_probs: list[float] = list(DEFAULT_BUCKET_PROBS)
    beta: float = 0.5
    task_weight: float = 0.70
    style_scale: float = 4.0
    disc_hidden_dims: list[int] = [512, 256]
    disc_learning_rate: float = 1e-4
    disc_updates: int = 4
    disc_batch_size: int = 2048
    disc_gp: float = 10.0
    disc_grad_clip: float = 1.0
    replay_capacity: int = 131072


@configclass
class G1OmniLocoAmpFusionPlayRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: PolicyCfg = PolicyCfg()
    algorithm: AlgorithmCfg = AlgorithmCfg()
    normalizers: NormalizersCfg = NormalizersCfg()
    experiment_name = "g1_unified_omni_loco_amp_fusion"
    run_name = "fusion_v1"
    num_steps_per_env = 24
    max_iterations = 20500
    save_interval = 500
    load_run = None


@configclass
class G1OmniLocoAmpFusionRunnerCfg(G1OmniLocoAmpFusionPlayRunnerCfg):
    algorithm: FusionAlgorithmCfg = FusionAlgorithmCfg()
    # The full breakdown includes hundreds of per-clip and per-direction tags.
    compact_logs: bool = True

    def __post_init__(self):
        if not self.algorithm.fusion_manifest:
            self.algorithm.fusion_manifest = os.environ.get("G1_FUSION_MANIFEST", "")
