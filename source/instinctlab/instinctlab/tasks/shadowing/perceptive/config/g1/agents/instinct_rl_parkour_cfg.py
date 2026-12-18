"""Independent PPO run directories for the imported PHP parkour motions."""

from isaaclab.utils import configclass

from .instinct_rl_vault_cfg import G1PerceptiveVaultPPORunnerCfg


@configclass
class G1ParkourClimb58PPORunnerCfg(G1PerceptiveVaultPPORunnerCfg):
    experiment_name = "g1_parkour_climb58_clip02_shadowing"


@configclass
class G1ParkourLowStepPPORunnerCfg(G1PerceptiveVaultPPORunnerCfg):
    experiment_name = "g1_parkour_low_step_shadowing"


@configclass
class G1ParkourLowClimb76PPORunnerCfg(G1PerceptiveVaultPPORunnerCfg):
    experiment_name = "g1_parkour_low_climb76_shadowing"
