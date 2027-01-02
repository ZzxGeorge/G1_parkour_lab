"""Register G1 tracking, height and depth tasks for training and playback."""

import gymnasium as gym

from . import agents

task_entry = "instinctlab.tasks.shadowing.perceptive.config.g1"
for suffix, cfg_suffix, runner in (("", "", "Stage3M1RunnerCfg"), ("-Play", "_PLAY", "Stage3M1PlayRunnerCfg")):
    gym.register(
        id=f"Instinct-Composable-Stage3M1-PPO-995D-G1{suffix}-v0",
        entry_point=f"{task_entry}.composable_stage3m1_cfg:ComposableStage3M1Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{task_entry}.composable_stage3m1_cfg:ComposableStage3M1EnvCfg{cfg_suffix}",
            "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_stage3m1_cfg:{runner}",
        },
    )

for suffix, cfg_suffix, runner in (("", "", "Stage2M1RunnerCfg"), ("-Play", "_PLAY", "Stage2M1PlayRunnerCfg")):
    gym.register(
        id=f"Instinct-Composable-Stage2M1-Height-DAgger-995D-G1{suffix}-v0",
        entry_point=f"{task_entry}.composable_stage2m1_cfg:ComposableStage2M1Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{task_entry}.composable_stage2m1_cfg:ComposableStage2M1EnvCfg{cfg_suffix}",
            "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_stage2m1_cfg:{runner}",
        },
    )

# Playback needs only the original clean camera stream and the standalone visual actor.
for version, method, train_entry in (
    ("Stage4A", "DAgger", "composable_depth_stage4a_cfg:ComposableDepthStage4AEnv"),
    ("Stage4A1", "DAgger", "composable_depth_stage4a1_cfg:ComposableDepthStage4A1Env"),
    ("Stage5A", "PPO", "composable_depth_stage5a_cfg:ComposableDepthStage5AEnv"),
    ("Stage5A1", "PPO", "composable_depth_stage5a_cfg:ComposableDepthStage5AEnv"),
):
    module = f"composable_depth_{version.lower()}_cfg"
    for suffix, cfg_suffix, runner, entry in (
        ("", "", "RunnerCfg", train_entry),
        ("-Play", "_PLAY", "PlayRunnerCfg", "composable_depth_stage4a_cfg:ComposableDepthStage4AEnv"),
    ):
        gym.register(
            id=f"Instinct-Composable-{version}-Depth-{method}-6612D-G1{suffix}-v0",
            entry_point=f"{task_entry}.{entry}",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{task_entry}.{module}:ComposableDepth{version}EnvCfg{cfg_suffix}",
                "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_{module}:{version}{runner}",
            },
        )

gym.register(
    id="Instinct-Composable-Stage3-V33C2-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v33c2_cfg:ComposableV33C2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v33c2_cfg:ComposableV33C2EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v33c2_cfg:ComposableV33C2RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V33B-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v33b_cfg:ComposableV33BEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v33b_cfg:ComposableV33BEnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v33b_cfg:ComposableV33BRunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V33A1-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v33a1_cfg:ComposableV33A1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v33a1_cfg:ComposableV33A1EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v33a1_cfg:ComposableV33A1RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V321-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v321_cfg:ComposableV321Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v321_cfg:ComposableV321EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v321_cfg:ComposableV321RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V32-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v32_cfg:ComposableV32Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v32_cfg:ComposableV32EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v32_cfg:ComposableV32RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V31-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v31_cfg:ComposableV31Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v31_cfg:ComposableV31EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v31_cfg:ComposableV31RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Stage3-V3-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_v3_cfg:ComposableV3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_v3_cfg:ComposableV3EnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_v3_cfg:ComposableV3RunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Transition-Joint-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_joint_cfg:ComposableJointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_joint_cfg:ComposableJointEnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_composable_joint_cfg:ComposableJointRunnerCfg",
    },
)

gym.register(
    id="Instinct-Composable-Transition-PPO-995D-G1-v0",
    entry_point=f"{task_entry}.composable_transition_cfg:ComposableTransitionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.composable_transition_cfg:ComposableTransitionEnvCfg",
        "instinct_rl_cfg_entry_point": (
            f"{agents.__name__}.instinct_rl_composable_transition_cfg:ComposableTransitionRunnerCfg"
        ),
    },
)

for play in ("", "Play"):
    gym.register(
        id=f"Instinct-Composable-Height-DAgger-995D-G1{'-Play' if play else ''}-v0",
        entry_point=f"{task_entry}.composable_height_cfg:ComposableHeightEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{task_entry}.composable_height_cfg:ComposableHeight{play}EnvCfg",
            "instinct_rl_cfg_entry_point": (
                f"{agents.__name__}.instinct_rl_composable_height_cfg:ComposableHeight{play}RunnerCfg"
            ),
        },
    )

stage2_env_module = f"{task_entry}.unified_height_dagger_cfg"
stage2_env_entry_points = {
    "Instinct-Unified-Height-Dagger-G1-v0": f"{stage2_env_module}:G1UnifiedHeightDaggerEnv",
    "Instinct-Unified-Height-Dagger-G1-Play-v0": f"{stage2_env_module}:G1UnifiedHeightDaggerEnv",
    "Instinct-Unified-Height-Dagger-Hist5-G1-v0": f"{stage2_env_module}:G1UnifiedHeightDaggerHist5Env",
    "Instinct-Unified-Height-Dagger-Hist5-G1-Play-v0": f"{stage2_env_module}:G1UnifiedHeightDaggerHist5Env",
}
stage3_env_module = f"{task_entry}.unified_height_ppo_cfg"
stage2_env_entry_points.update({
    f"Instinct-Unified-Height-PPO{history}-G1{play}-v0":
        f"{stage3_env_module}:G1UnifiedHeightPpo{'Hist5' if history else ''}Env"
    for history in ("", "-Hist5") for play in ("", "-Play")
})
masked_env_module = f"{task_entry}.masked_transition_ppo_cfg"
stage2_env_entry_points.update({
    f"Instinct-Masked-Transition-PPO{history}-G1{play}-v0":
        f"{masked_env_module}:G1MaskedTransitionPpo{'Hist5' if history else ''}Env"
    for history in ("", "-Hist5") for play in ("", "-Play")
})

depth_env_module = f"{task_entry}.unified_depth_dagger_cfg"
stage2_env_entry_points.update({
    f"Instinct-Unified-Depth-Dagger{history}-G1{play}-v0": f"{depth_env_module}:G1UnifiedDepthDaggerEnv"
    for history in ("", "-Hist5") for play in ("", "-Play")
})

for history in ("", "-Hist5"):
    for play in ("", "-Play"):
        suffix = "Hist5" if history else ""
        gym.register(
            id=f"Instinct-Unified-Depth-Dagger{history}-G1{play}-v0",
            entry_point=f"{depth_env_module}:G1UnifiedDepthDaggerEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{depth_env_module}:G1UnifiedDepthDagger{suffix}EnvCfg{'_PLAY' if play else ''}",
                "instinct_rl_cfg_entry_point": (
                    f"{agents.__name__}.instinct_rl_unified_depth_dagger_cfg:"
                    f"G1UnifiedDepthDagger{suffix}{'Play' if play else ''}RunnerCfg"
                ),
            },
        )

for history in ("", "-Hist5"):
    for play in ("", "-Play"):
        suffix = "Hist5" if history else ""
        gym.register(
            id=f"Instinct-Masked-Transition-Depth-PPO{history}-G1{play}-v0",
            entry_point=f"{task_entry}.masked_transition_depth_ppo_cfg:G1MaskedTransitionDepthPpoEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": (
                    f"{task_entry}.masked_transition_depth_ppo_cfg:"
                    f"G1MaskedTransitionDepthPpo{suffix}EnvCfg{'_PLAY' if play else ''}"
                ),
                "instinct_rl_cfg_entry_point": (
                    f"{agents.__name__}.instinct_rl_masked_transition_depth_ppo_cfg:"
                    f"G1MaskedTransitionDepthPpo{suffix}{'Play' if play else ''}RunnerCfg"
                ),
            },
        )

for task_id, config_file, env_class, runner_file, runner_class in (
    (
        "Instinct-Masked-Transition-PPO-G1-v0", "masked_transition_ppo_cfg",
        "G1MaskedTransitionPpoEnvCfg", "instinct_rl_masked_transition_ppo_cfg", "G1MaskedTransitionPpoRunnerCfg",
    ),
    (
        "Instinct-Masked-Transition-PPO-G1-Play-v0", "masked_transition_ppo_cfg",
        "G1MaskedTransitionPpoEnvCfg_PLAY", "instinct_rl_masked_transition_ppo_cfg", "G1MaskedTransitionPpoPlayRunnerCfg",
    ),
    (
        "Instinct-Masked-Transition-PPO-Hist5-G1-v0", "masked_transition_ppo_cfg",
        "G1MaskedTransitionPpoHist5EnvCfg", "instinct_rl_masked_transition_ppo_cfg", "G1MaskedTransitionPpoHist5RunnerCfg",
    ),
    (
        "Instinct-Masked-Transition-PPO-Hist5-G1-Play-v0", "masked_transition_ppo_cfg",
        "G1MaskedTransitionPpoHist5EnvCfg_PLAY", "instinct_rl_masked_transition_ppo_cfg", "G1MaskedTransitionPpoHist5PlayRunnerCfg",
    ),
    (
        "Instinct-Unified-Height-PPO-G1-v0", "unified_height_ppo_cfg",
        "G1UnifiedHeightPpoEnvCfg", "instinct_rl_unified_height_ppo_cfg", "G1UnifiedHeightPpoRunnerCfg",
    ),
    (
        "Instinct-Unified-Height-PPO-G1-Play-v0", "unified_height_ppo_cfg",
        "G1UnifiedHeightPpoEnvCfg_PLAY", "instinct_rl_unified_height_ppo_cfg", "G1UnifiedHeightPpoPlayRunnerCfg",
    ),
    (
        "Instinct-Unified-Height-PPO-Hist5-G1-v0", "unified_height_ppo_cfg",
        "G1UnifiedHeightPpoHist5EnvCfg", "instinct_rl_unified_height_ppo_cfg", "G1UnifiedHeightPpoHist5RunnerCfg",
    ),
    (
        "Instinct-Unified-Height-PPO-Hist5-G1-Play-v0", "unified_height_ppo_cfg",
        "G1UnifiedHeightPpoHist5EnvCfg_PLAY", "instinct_rl_unified_height_ppo_cfg", "G1UnifiedHeightPpoHist5PlayRunnerCfg",
    ),
    (
        "Instinct-Perceptive-Vault-G1-v0",
        "perceptive_vault_cfg",
        "G1PerceptiveVaultEnvCfg",
        "instinct_rl_vault_cfg",
        "G1PerceptiveVaultPPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Vault-G1-Play-v0",
        "perceptive_vault_cfg",
        "G1PerceptiveVaultEnvCfg_PLAY",
        "instinct_rl_vault_cfg",
        "G1PerceptiveVaultPPORunnerCfg",
    ),
    (
        "Instinct-Composable-Step35-Mirror-G1-v0",
        "step35_teacher_cfg",
        "Step35TeacherEnvCfg",
        "instinct_rl_step35_cfg",
        "Step35TeacherRunnerCfg",
    ),
    (
        "Instinct-Composable-Step35-Mirror-G1-Play-v0",
        "step35_teacher_cfg",
        "Step35TeacherPlayEnvCfg",
        "instinct_rl_step35_cfg",
        "Step35TeacherRunnerCfg",
    ),
    (
        "Instinct-Composable-Climb58-Mirror-G1-v0",
        "mirror_teacher_cfg",
        "MirrorTeacherEnvCfg",
        "instinct_rl_mirror_cfg",
        "MirrorTeacherRunnerCfg",
    ),
    (
        "Instinct-Composable-Climb58-Mirror-G1-Play-v0",
        "mirror_teacher_cfg",
        "MirrorTeacherPlayEnvCfg",
        "instinct_rl_mirror_cfg",
        "MirrorTeacherRunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-Climb58-G1-v0",
        "perceptive_parkour_cfg",
        "G1ParkourClimb58EnvCfg",
        "instinct_rl_parkour_cfg",
        "G1ParkourClimb58PPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-Climb58-G1-Play-v0",
        "perceptive_parkour_cfg",
        "G1ParkourClimb58EnvCfg_PLAY",
        "instinct_rl_parkour_cfg",
        "G1ParkourClimb58PPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-LowStep-G1-v0",
        "perceptive_parkour_cfg",
        "G1ParkourLowStepEnvCfg",
        "instinct_rl_parkour_cfg",
        "G1ParkourLowStepPPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-LowStep-G1-Play-v0",
        "perceptive_parkour_cfg",
        "G1ParkourLowStepEnvCfg_PLAY",
        "instinct_rl_parkour_cfg",
        "G1ParkourLowStepPPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-LowClimb76-G1-v0",
        "perceptive_parkour_cfg",
        "G1ParkourLowClimb76EnvCfg",
        "instinct_rl_parkour_cfg",
        "G1ParkourLowClimb76PPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Parkour-LowClimb76-G1-Play-v0",
        "perceptive_parkour_cfg",
        "G1ParkourLowClimb76EnvCfg_PLAY",
        "instinct_rl_parkour_cfg",
        "G1ParkourLowClimb76PPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Vault-VaeDistill-G1-v0",
        "perceptive_vault_vae_distill_cfg",
        "G1PerceptiveVaultVaeDistillEnvCfg",
        "instinct_rl_vault_vae_distill_cfg",
        "G1PerceptiveVaultVaeDistillPPORunnerCfg",
    ),
    (
        "Instinct-Perceptive-Vault-VaeDistill-G1-Play-v0",
        "perceptive_vault_vae_distill_cfg",
        "G1PerceptiveVaultVaeDistillEnvCfg_PLAY",
        "instinct_rl_vault_vae_distill_cfg",
        "G1PerceptiveVaultVaeDistillPPORunnerCfg",
    ),
    (
        "Instinct-Unified-Height-Dagger-G1-v0",
        "unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerEnvCfg",
        "instinct_rl_unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerRunnerCfg",
    ),
    (
        "Instinct-Unified-Height-Dagger-G1-Play-v0",
        "unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerEnvCfg_PLAY",
        "instinct_rl_unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerPlayRunnerCfg",
    ),
    (
        "Instinct-Unified-Height-Dagger-Hist5-G1-v0",
        "unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerHist5EnvCfg",
        "instinct_rl_unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerHist5RunnerCfg",
    ),
    (
        "Instinct-Unified-Height-Dagger-Hist5-G1-Play-v0",
        "unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerHist5EnvCfg_PLAY",
        "instinct_rl_unified_height_dagger_cfg",
        "G1UnifiedHeightDaggerHist5PlayRunnerCfg",
    ),
):
    gym.register(
        id=task_id,
        entry_point=stage2_env_entry_points.get(task_id, "instinctlab.envs:InstinctRlEnv"),
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{task_entry}.{config_file}:{env_class}",
            "instinct_rl_cfg_entry_point": f"{agents.__name__}.{runner_file}:{runner_class}",
        },
    )
