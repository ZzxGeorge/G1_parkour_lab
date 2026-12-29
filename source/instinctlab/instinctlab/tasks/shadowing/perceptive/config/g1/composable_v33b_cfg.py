"""Stage 3 V3.3-B. One square collision mesh per scene and one height per episode."""

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.mirror_terrain import TerrainSettings, height_bin
from instinct_rl.composable_parkour.v33b_stage3 import V33BSettings, V33BState
from .composable_transition_cfg import TransitionBufferCfg
from .composable_v3_cfg import V3Buffer
from .composable_v33a1_cfg import ComposableV33A1Env, ComposableV33A1EnvCfg


@dataclass
class SquareTerrain(TerrainSettings):
    @property
    def sizes(self):
        return ((3., 3.),)


class V33BBuffer(V3Buffer):
    """The scene invokes this before reset_transition reads the poses and REF state."""

    up_ik = None

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        symmetric_augmentation_mask_buffer[env_ids] = False
        ids = self.env_ids_to_assigned_ids(env_ids)
        self.start_index[ids] = self.full[self.group[ids]]
        # Keep the fixed square's slot, zero yaw and zero lateral displacement.
        # TerrainBatch.reset(square) would discard the just sampled delta_h.
        t = self.terrain
        height = self.heights.sample(ids)
        t.stage[ids] = self.heights.episode_level[ids].clamp_min(0)
        t.short_box[ids] = False
        t.delta_h[ids] = height - self.heights.h0
        t.height_bin[ids] = height_bin(t.delta_h[ids])
        t.place(ids)
        if self.up_ik is not None:
            self.up_ik.reset(ids, height)

    def _local_samples(self, ids, index, names):
        samples = super()._local_samples(ids, index, names)
        if self.up_ik is None:
            yield from samples
            return
        # Use a single row selection for every channel, before the shared world
        # transform. Only the original UP rows are replaced, including velocities.
        rows = self.up_ik.up[ids].nonzero(as_tuple=True)[0]
        up, k = ids[rows], index[rows]
        for name, values in samples:
            values[rows] = self.up_ik.sample(up, k, name)
            yield name, values


@configclass
class V33BBufferCfg(TransitionBufferCfg):
    class_type: type = V33BBuffer
    settings: SquareTerrain = field(default_factory=SquareTerrain)
    platform_thickness: float = .75


@configclass
class ComposableV33BEnvCfg(ComposableV33A1EnvCfg):
    v3: V33BSettings = field(default_factory=V33BSettings)
    height_initial_levels: tuple = (0, 0)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V33B_995D"
        buffer = V33BBufferCfg(group_fractions=self.group_fractions)
        self.scene.motion_reference.motion_buffers = {"mirror": buffer}
        # Retain Mirror's transform-tracked target for slot zero and the plane.
        # The deep solid continues below ground even at the largest drop.
        box = self.scene.platforms.rigid_objects["MirrorPlatform0"]
        box.spawn.size = (3., 3., buffer.platform_thickness)
        self.scene.platforms.rigid_objects = {"MirrorPlatform0": box}
        scanner = self.scene.height_scanner
        scanner.mesh_prim_paths = scanner.mesh_prim_paths[:2]


class ComposableV33BEnv(ComposableV33A1Env):
    state_type = V33BState
