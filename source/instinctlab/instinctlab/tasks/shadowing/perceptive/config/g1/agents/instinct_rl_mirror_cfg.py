"""Keep the original tracking PPO, network sizes and separate actor/critic normalizers."""

from isaaclab.utils import configclass
from .instinct_rl_parkour_cfg import G1ParkourClimb58PPORunnerCfg


@configclass
class MirrorTeacherRunnerCfg(G1ParkourClimb58PPORunnerCfg):
    experiment_name = "g1_composable_climb58_mirror"
    max_iterations = 3000
    save_interval = 500

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "MirrorTeacherPPO"
