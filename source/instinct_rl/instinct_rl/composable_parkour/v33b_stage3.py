"""V3.3-B binds one sampled platform height to the scene and all reference consumers."""

from dataclasses import dataclass, field

from .v33a1_stage3 import V33A1Settings, V33A1State
from .v33b_height import HeightCfg, HeightCurriculum, V33BMetrics
from .v33b_reference import UpIK, V33BReference, V33BReferenceCfg


@dataclass
class V33BSettings(V33A1Settings):
    reference: V33BReferenceCfg = field(default_factory=V33BReferenceCfg)
    height: HeightCfg = field(default_factory=HeightCfg)


class V33BState(V33A1State):
    reference_type = V33BReference
    metrics_type = V33BMetrics

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        h0 = float(buffer.cache.edge_origin[0, 2])
        # The scene resets the motion buffer before the physical reset event.
        # Bind the resumed levels before the first such reset, not after runner.load().
        self.heights = HeightCurriculum(self.v3.height, self.group, h0, getattr(cfg, "height_initial_levels", (0, 0)))
        self.stats.heights = buffer.heights = self.heights
        opt = self.v3.reference
        if opt.down_mode != "support_linear" or opt.up_mode not in ("support_ik", "support_linear"):
            raise ValueError("V3.3-B supports UP support_ik/support_linear and DOWN support_linear.")
        buffer.up_ik = None
        if opt.up_mode == "support_ik":
            if any(lo < .47 or hi > .66 for lo, hi in self.v3.height.up_ranges):
                raise ValueError("UP height ranges must fit the 0.47–0.66 m IK bank.")
            buffer.up_ik = UpIK(opt.ik_path, buffer, self.up, self.reference.bodies)
            self.reference.ik = buffer.up_ik
