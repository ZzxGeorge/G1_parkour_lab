"""Isaac motion-reference adapter for the single-clock Stage 1B.2 teacher."""

from dataclasses import field

import torch
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.mirror_motion import CONTROL_HZ, GROUPS, build_cache, group_ids
from instinct_rl.composable_parkour.mirror_terrain import TerrainBatch, TerrainSettings
from instinctlab.motion_reference.motion_buffer import MotionBuffer
from instinctlab.motion_reference.motion_reference_cfg import MotionBufferCfg


class MirrorBuffer(MotionBuffer):
    """Reset, reward, command and termination all index the same 50 Hz tensors."""

    @property
    def num_trajectories(self):
        return len(GROUPS)

    def enable_trajectories(self, traj_ids=None):
        # All workers need all four groups (mp_split_method="None").
        self.cache = build_cache(self.isaac_joint_names, self.link_of_interests, self.cfg.exit_side, self.device)

    def _reference_groups(self, ids):
        return group_ids(ids, self.cfg.group)

    def set_env_ids_assignments(self, env_ids):
        super().set_env_ids_assignments(env_ids)
        ids = torch.arange(env_ids.start, env_ids.stop, device=self.device)
        self.group = self._reference_groups(ids)
        self.terrain = TerrainBatch(self.cfg, self.group, self.cache)
        self.angular_width = torch.ones_like(self.terrain.delta_h)
        self.edge_origin = self.terrain.edge_origin
        self.edge_basis = self.terrain.edge_basis
        self.end_index = self.cache.end[self.group]
        self.start_index = torch.zeros_like(self.group)
        self._membership = self.group[:, None] == torch.arange(len(GROUPS), device=self.device)
        self._reset_count = torch.zeros(len(GROUPS), dtype=torch.long, device=self.device)

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        # Reflection has already been applied in the appropriate edge frame.
        symmetric_augmentation_mask_buffer[env_ids] = False
        ids = self.env_ids_to_assigned_ids(env_ids)
        self.terrain.reset(ids)
        if not self.cfg.rsi:
            self.start_index[ids] = 0
            return
        self._sample_starts(ids)

    def _sample_starts(self, ids):
        # Alternate full and RSI resets *within* each group, including
        # asynchronous single-environment resets. No pooling across groups.
        member = self._membership[ids]
        ordinal = member.cumsum(0) + self._reset_count
        self._reset_count += member.sum(0)
        rsi = ((ordinal % 2 == 0) & member).any(1)
        # A local start always leaves at least one valid action before timeout.
        maximum = self.end_index[ids] - 1
        interior = (torch.rand(len(ids), device=self.device) * maximum).long() + 1
        self.start_index[ids] = torch.where(rsi, interior, 0)

    @property
    def complete_motion_lengths(self):
        return self.end_index / CONTROL_HZ

    @property
    def assigned_motion_lengths(self):
        return (self.end_index - self.start_index) / CONTROL_HZ

    @staticmethod
    def _index(start, elapsed_s):
        return start + torch.round(elapsed_s * CONTROL_HZ).long()

    def index_at(self, elapsed_s):
        """Local cache index for each assigned environment's reference clock."""
        return torch.minimum(self._index(self.start_index, elapsed_s), self.end_index)

    def source_frame_at(self, elapsed_s):
        return self.cache.source_frame[self.group, self.index_at(elapsed_s)]

    def source_s_at(self, elapsed_s):
        return self.source_frame_at(elapsed_s) / self.cache.source_fps

    def get_current_motion_identifiers(self, env_ids=None):
        ids = self.env_ids_to_assigned_ids(env_ids)
        return [f"clip_02/{GROUPS[g]}/{self.cfg.exit_side if g >= 2 else 'entry'}"
                for g in self.group[ids].tolist()]

    def angular_precision(self, index):
        """Relative inverse variance for angular imitation during a height transition."""
        cfg = self.terrain.cfg
        scale = (self.terrain.delta_h.abs() / max(cfg.height_ranges[-1], 1.e-6)).clamp_max(1.)
        return 1. - cfg.angular_relaxation * scale * self.cache.mixed[self.group, index]

    def _sample(self, ids, index, origins, names):
        """Apply support corrections in the cached frame, then rotate world channels only."""
        terrain = self.terrain
        rot, quat = terrain.rotation[ids], terrain.quat_rotation[ids]
        origin = origins + terrain.shift[ids]
        for name, values in self._local_samples(ids, index, names):
            if name.endswith("_w"):
                transform = quat if "quat" in name else rot
                values = torch.bmm(values.flatten(1, -2), transform).view_as(values)
                if name == "base_pos_w":
                    values += origin[:, None]
                elif name == "link_pos_w":
                    values += origin[:, None, None]
            yield name, values

    def _local_samples(self, ids, index, names):
        group, dh = self.group[ids, None], self.terrain.delta_h[ids]
        for name in names:
            values = self.cache.data[name][group, index]
            if name in self.cache.height_delta:
                coeff = self.cache.height_delta[name][group, index]
                values.addcmul_(coeff, dh.view(-1, *([1] * (values.ndim - 1))))
            yield name, values

    def fill_init_reference_state(self, env_ids, env_origins, state_buffer):
        ids = self.env_ids_to_assigned_ids(env_ids)
        names = ("joint_pos", "joint_vel", "base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w")
        for name, values in self._sample(ids, self.start_index[ids, None], env_origins[env_ids], names):
            getattr(state_buffer, name)[env_ids] = values[:, 0]

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        ids = self.env_ids_to_assigned_ids(env_ids)
        end = self.end_index[ids, None]
        index = self._index(self.start_index[ids, None], sample_timestamp)
        data_buffer.validity[env_ids] = index <= end
        index = torch.minimum(index, end)
        for name, values in self._sample(ids, index, env_origins[env_ids], self.cache.data):
            getattr(data_buffer, name)[env_ids] = values
        # MotionReferenceData.make_empty / reset set all joint, base and link
        # masks true. Every tracked channel is present in every mirror group.


@configclass
class MirrorBufferCfg(MotionBufferCfg):
    class_type: type = MirrorBuffer
    group: int = -1  # -1 all four, -2 both descents, 0..3 one group
    exit_side: str = "straight"
    rsi: bool = True
    terrain: str = "square"
    height_delta: float | None = None
    settings: TerrainSettings = field(default_factory=TerrainSettings)
