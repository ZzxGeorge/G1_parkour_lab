"""Stage II: 50/50 Loco/Climb58 action DAgger into one height-scan actor."""

from __future__ import annotations

import os
from pathlib import Path

from isaaclab.utils import configclass

from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    OMNI_LOCO_OBSERVATION_DIMS,
    OMNI_LOCO_OBSERVATION_TERMS,
)
from instinctlab.tasks.shadowing.perceptive.config.g1.perceptive_parkour_cfg import CLIMB_SELECTION_FILE
from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlActorCriticCfg,
    InstinctRlNormalizerCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)


@configclass
class UnifiedHeightPolicyCfg(InstinctRlActorCriticCfg):
    init_noise_std = 0.3
    actor_hidden_dims = [256, 128, 128]
    critic_hidden_dims = [256, 128, 128]
    activation = "elu"


@configclass
class UnifiedHeightDaggerAlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    class_name = "HeterogeneousMultiExpertDagger"
    value_loss_coef = 0.0
    use_clipped_value_loss = False
    clip_param = 0.2
    entropy_coef = 0.0
    num_learning_epochs = 4
    num_mini_batches = 4
    learning_rate = 3e-4
    schedule = "fixed"
    gamma = 0.99
    lam = 0.95
    desired_kl = None
    max_grad_norm = 1.0

    student_obs_dim = 623
    student_obs_schema = list(zip(OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS))
    route_obs_group = "teacher_route"
    valid_mask_obs_group = "teacher_valid_mask"
    loss_weight_obs_group = "teacher_loss_weight"
    rollout_mode = "teacher_rollin"
    teacher_rollin_start_prob = 1.0
    teacher_rollin_end_prob = 0.0
    teacher_rollin_decay_iterations = 2000
    policy_normalizer_mode = "fresh_trainable"
    student_init_checkpoint = None
    buffer_dilation_ratio = 1.0
    teachers = [
        {
            "name": "loco",
            "route_id": 0,
            "checkpoint": "",
            "obs_group": "teacher_loco",
            "expected_obs_dim": 623,
            "expected_action_dim": 29,
            "action_adapter": "identity",
            "loss_weight": 1.0,
        },
        {
            "name": "vault",
            "route_id": 1,
            "checkpoint": "",
            "obs_group": "teacher_vault",
            "expected_obs_dim": 448,
            "expected_action_dim": 29,
            "action_adapter": "identity",
            "loss_weight": 1.0,
        },
    ]


@configclass
class UnifiedHeightNormalizersCfg:
    policy: InstinctRlNormalizerCfg = InstinctRlNormalizerCfg()


@configclass
class G1UnifiedHeightDaggerRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg()
    algorithm: UnifiedHeightDaggerAlgorithmCfg = UnifiedHeightDaggerAlgorithmCfg()
    normalizers: UnifiedHeightNormalizersCfg = UnifiedHeightNormalizersCfg()

    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    log_interval = 1
    experiment_name = "g1_unified_height_dagger"
    load_run = None

    def __post_init__(self):
        self.resume = self.load_run is not None
        self.run_name = "loco_climb58_clip02_50_50_phase_mix"
        paths = {
            "loco": os.environ.get("STAGE2_LOCO_CHECKPOINT", ""),
            "vault": os.environ.get("STAGE2_CLIMB58_CHECKPOINT", ""),
        }
        for spec in self.algorithm.teachers:
            path = paths[spec["name"]]
            if not path:
                env_name = (
                    "STAGE2_CLIMB58_CHECKPOINT" if spec["name"] == "vault" else "STAGE2_LOCO_CHECKPOINT"
                )
                raise ValueError(f"Set {env_name} to an exact model_*.pt path.")
            checkpoint = Path(path).expanduser()
            if not checkpoint.is_file() or not checkpoint.name.startswith("model_") or checkpoint.suffix != ".pt":
                raise FileNotFoundError(f"Stage II {spec['name']} checkpoint not found: {checkpoint}")
            if not (checkpoint.parent / "params" / "agent.yaml").is_file():
                raise FileNotFoundError(f"Stage II {spec['name']} needs params/agent.yaml beside its run checkpoint.")
            if spec["name"] == "vault":
                env_yaml = checkpoint.parent / "params" / "env.yaml"
                if not env_yaml.is_file():
                    raise FileNotFoundError(f"Climb58 teacher needs its original params/env.yaml: {env_yaml}")
                env_text = env_yaml.read_text(encoding="utf-8").lower()
                if CLIMB_SELECTION_FILE.lower() not in env_text:
                    raise ValueError(
                        f"Stage II expects a teacher trained on {CLIMB_SELECTION_FILE}, "
                        f"but {env_yaml} does not identify that motion selection."
                    )
            spec["checkpoint"] = str(checkpoint)
        student_init = os.environ.get("STAGE2_STUDENT_INIT_CHECKPOINT")
        if student_init:
            self.algorithm.student_init_checkpoint = student_init
            self.algorithm.policy_normalizer_mode = "loco_trainable"


@configclass
class G1UnifiedHeightDaggerPlayRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    """Load only the Stage II student and normalizer for playback."""

    policy: UnifiedHeightPolicyCfg = UnifiedHeightPolicyCfg()
    # PPO is only a checkpoint-compatible inference container; play.py does
    # not call update() or construct either teacher.
    algorithm: InstinctRlPpoAlgorithmCfg = InstinctRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.0,
        use_clipped_value_loss=False,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=3e-4,
        optimizer_class_name="AdamW",
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=None,
        max_grad_norm=1.0,
    )
    normalizers: UnifiedHeightNormalizersCfg = UnifiedHeightNormalizersCfg()

    num_steps_per_env = 24
    max_iterations = 0
    save_interval = 500
    experiment_name = "g1_unified_height_dagger"
    load_run = None


@configclass
class UnifiedHeightHist5DaggerAlgorithmCfg(UnifiedHeightDaggerAlgorithmCfg):
    """Keep teacher inputs unchanged while stacking all seven student terms."""

    student_obs_dim = 5 * sum(OMNI_LOCO_OBSERVATION_DIMS)
    student_obs_schema = [
        (name, 5 * dim) for name, dim in zip(OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS)
    ]


@configclass
class G1UnifiedHeightDaggerHist5RunnerCfg(G1UnifiedHeightDaggerRunnerCfg):
    algorithm: UnifiedHeightHist5DaggerAlgorithmCfg = UnifiedHeightHist5DaggerAlgorithmCfg()
    experiment_name = "g1_unified_height_dagger_hist5"

    def __post_init__(self):
        if os.environ.get("STAGE2_STUDENT_INIT_CHECKPOINT"):
            raise ValueError(
                "STAGE2_STUDENT_INIT_CHECKPOINT initializes the 623D student and cannot initialize "
                "the 3115D history student. Unset it before starting this task."
            )
        super().__post_init__()
        self.run_name = "loco_climb58_clip02_50_50_hist5"


@configclass
class G1UnifiedHeightDaggerHist5PlayRunnerCfg(G1UnifiedHeightDaggerPlayRunnerCfg):
    experiment_name = "g1_unified_height_dagger_hist5"
