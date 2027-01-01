"""Stage 1B.3 uses the same networks, normalizers and optimizer as the Climb58 teacher."""
from isaaclab.utils import configclass

from .instinct_rl_mirror_cfg import MirrorTeacherRunnerCfg


@configclass
class Step35TeacherRunnerCfg(MirrorTeacherRunnerCfg):
    experiment_name = "g1_composable_step35_mirror"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "Step35TeacherPPO"
