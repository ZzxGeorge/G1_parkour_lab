"""V3 shares the Joint optimizer and frozen anchors, with an independent checkpoint format."""

from isaaclab.utils import configclass

from .instinct_rl_composable_joint_cfg import ComposableJointRunnerCfg, JointAlgorithmCfg


@configclass
class V3AlgorithmCfg(JointAlgorithmCfg):
    class_name = "ComposableV3PPO"


@configclass
class ComposableV3RunnerCfg(ComposableJointRunnerCfg):
    experiment_name = "g1_composable_stage3_v3_ppo_995d"
    run_name = "original"
    algorithm: V3AlgorithmCfg = V3AlgorithmCfg()
