"""Stage 3 V3.3-C.2. All platform meshes and collision slots have the same ordering."""

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.mirror_terrain import TerrainSettings
from instinct_rl.composable_parkour.v33c2_size import SizeCfg
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings, V33C2State
from .composable_v33b_cfg import ComposableV33BEnv, ComposableV33BEnvCfg, V33BBuffer, V33BBufferCfg
from .mirror_teacher_cfg import _configure_platforms


@dataclass
class SizeTerrain(TerrainSettings):
    short_fraction: float = 0.

    @property
    def sizes(self):
        return SizeCfg().sizes


class V33C2Buffer(V33BBuffer):
    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        ids = self.env_ids_to_assigned_ids(env_ids)
        # B binds delta_h, calls place once and binds the same height to UP IK.
        # No legacy terrain draw, yaw, lateral offset or extra short-box sample.
        self.terrain.slot[ids] = self.sizes.sample(ids)
        super().reset(env_ids, symmetric_augmentation_mask_buffer)
        self.terrain.short_box[ids] = self.terrain.slot[ids] == len(self.terrain.slots) - 1


@configclass
class V33C2BufferCfg(V33BBufferCfg):
    class_type: type = V33C2Buffer
    settings: SizeTerrain = field(default_factory=SizeTerrain)


@configclass
class ComposableV33C2EnvCfg(ComposableV33BEnvCfg):
    v3: V33C2Settings = field(default_factory=V33C2Settings)
    entry_initial_levels: tuple = (0, 0)
    size_initial_levels: tuple = (0, 0)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V33C2_995D"
        buffer = V33C2BufferCfg(group_fractions=self.group_fractions)
        self.scene.motion_reference.motion_buffers = {"mirror": buffer}
        template = self.scene.platforms.rigid_objects["MirrorPlatform0"]
        _configure_platforms(self.scene, buffer.settings, template=template, thickness=buffer.platform_thickness)


class ComposableV33C2Env(ComposableV33BEnv):
    state_type = V33C2State
