"""Five fixed task groups sharing the Stage 2M.1 height actor and C.2 PPO losses."""

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from .instinct_rl_composable_v33c2_cfg import ComposableV33C2RunnerCfg, V33C2AlgorithmCfg
from .instinct_rl_unified_height_dagger_cfg import G1UnifiedHeightDaggerPlayRunnerCfg


EXPERIMENT = "g1_composable_stage3m1_ppo_995d"


@configclass
class Stage3M1AlgorithmCfg(V33C2AlgorithmCfg):
    class_name = "ComposableStage3M1PPO"
    critic_warmup_iterations = 300
    c2_checkpoint: str | None = None
    training_settings: dict = {}


@configclass
class Stage3M1RunnerCfg(ComposableV33C2RunnerCfg):
    experiment_name = EXPERIMENT
    run_name = "Step35_Climb58_from_2M1"
    algorithm: Stage3M1AlgorithmCfg = Stage3M1AlgorithmCfg()
    requires_student_init = True
    max_iterations = 3000


@configclass
class Stage3M1PlayRunnerCfg(G1UnifiedHeightDaggerPlayRunnerCfg):
    experiment_name = EXPERIMENT
    stage3m1_student_only = True
    student_obs_schema = list(STUDENT_SCHEMA)
    frozen_normalizers = ["policy"]
