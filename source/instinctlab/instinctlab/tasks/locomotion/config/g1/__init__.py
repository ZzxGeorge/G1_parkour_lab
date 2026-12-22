"""Register independent G1 teachers without importing either environment."""

import gymnasium as gym


for task_id, cfg_cls in (
    ("Instinct-Unified-OmniLoco-G1-v0", "G1OmniLocoEnvCfg"),
    ("Instinct-Unified-OmniLoco-G1-Play-v0", "G1OmniLocoEnvCfg_PLAY"),
):
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.omni_loco_env_cfg:G1OmniLocoTeacherEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.omni_loco_env_cfg:{cfg_cls}",
            "instinct_rl_cfg_entry_point": f"{__name__}.agents.omni_loco_ppo_cfg:G1OmniLocoPPORunnerCfg",
        },
    )

for task_id, cfg_cls, runner_cls in (
    ("Instinct-Unified-OmniLoco-AMP-G1-v0", "G1OmniLocoAmpEnvCfg", "G1OmniLocoAmpRunnerCfg"),
    ("Instinct-Unified-OmniLoco-AMP-G1-Play-v0", "G1OmniLocoAmpPlayEnvCfg", "G1OmniLocoAmpPlayRunnerCfg"),
):
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.omni_loco_amp_env_cfg:G1OmniLocoAmpEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.omni_loco_amp_env_cfg:{cfg_cls}",
            "instinct_rl_cfg_entry_point": f"{__name__}.agents.omni_loco_amp_cfg:{runner_cls}",
        },
    )


for task_id, cfg_cls, runner_cls in (
    ("Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0", "G1OmniLocoAmpFusionEnvCfg", "G1OmniLocoAmpFusionRunnerCfg"),
    ("Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0", "G1OmniLocoAmpFusionPlayEnvCfg", "G1OmniLocoAmpFusionPlayRunnerCfg"),
):
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.omni_loco_amp_fusion_env_cfg:G1OmniLocoAmpFusionEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.omni_loco_amp_fusion_env_cfg:{cfg_cls}",
            "instinct_rl_cfg_entry_point": f"{__name__}.agents.omni_loco_amp_fusion_cfg:{runner_cls}",
        },
    )


def __getattr__(name):
    """Keep existing direct imports of the original teacher classes working."""
    if name in {"G1OmniLocoEnvCfg", "G1OmniLocoEnvCfg_PLAY", "G1OmniLocoTeacherEnv"}:
        from . import omni_loco_env_cfg

        return getattr(omni_loco_env_cfg, name)
    raise AttributeError(name)
