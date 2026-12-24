"""One Stage 2 -> joint PPO run, with the original v1 warmup and PPO hyperparameters."""

import os

from isaaclab.utils import configclass

from .instinct_rl_composable_height_cfg import LOCO
from .instinct_rl_composable_transition_cfg import ComposableTransitionRunnerCfg, TransitionAlgorithmCfg


@configclass
class JointAlgorithmCfg(TransitionAlgorithmCfg):
    class_name = "ComposableJointPPO"
    fusion_checkpoint: str | None = LOCO
    fusion_manifest: str = "data/amp_fusion/v1/manifest.json"
    loco_amp_enabled: bool = True
    walk_teacher: str = "fusion"
    walk_bc_coef: float = 1.
    skill_keep_coef: float = .25
    group_adv_norm: bool = True


@configclass
class ComposableJointRunnerCfg(ComposableTransitionRunnerCfg):
    experiment_name = "g1_composable_transition_joint_ppo_995d"
    run_name = "joint"
    algorithm: JointAlgorithmCfg = JointAlgorithmCfg()

    def __post_init__(self):
        super().__post_init__()
        cfg = self.algorithm
        cfg.fusion_checkpoint = os.environ.get("STAGE3A_FUSION_CHECKPOINT") or cfg.fusion_checkpoint
        cfg.fusion_manifest = os.environ.get("G1_FUSION_MANIFEST") or cfg.fusion_manifest
