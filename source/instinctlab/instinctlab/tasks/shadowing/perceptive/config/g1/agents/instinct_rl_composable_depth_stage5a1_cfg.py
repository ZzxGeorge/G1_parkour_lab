"""Stage 5A.1 retains the 4A visual policy interface and the 5A PPO schedule."""

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT_5A1
from .instinct_rl_composable_depth_stage5a_cfg import (
    Stage5ABaseAlgorithmCfg, Stage5APlayRunnerCfg, Stage5ARunnerCfg,
)


@configclass
class Stage5A1AlgorithmCfg(Stage5ABaseAlgorithmCfg):
    class_name = "ComposableDepthStage5A1PPO"
    keep_reduction: str = "phase"
    keep_coef: float = 1.
    keep_loco: float = .10
    keep_fast_turn: float = .05
    keep_approach: float = .10
    keep_up_follow: float = .10
    keep_down_follow: float = .25
    gradient_interval: int = 50
    # Filled from this invocation's Hydra arguments only, never inherited on resume.
    resume_override_keys: tuple = ()


@configclass
class Stage5A1RunnerCfg(Stage5ARunnerCfg):
    experiment_name = EXPERIMENT_5A1
    run_name = "phase_keep"
    algorithm: Stage5A1AlgorithmCfg = Stage5A1AlgorithmCfg()


@configclass
class Stage5A1PlayRunnerCfg(Stage5APlayRunnerCfg):
    experiment_name = EXPERIMENT_5A1
