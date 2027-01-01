"""One per-episode speed and one source clock for all Step35 teacher channels."""

from dataclasses import field

import torch
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.mirror_motion import GROUPS
from instinct_rl.composable_parkour.step35_metrics import Step35Limits
from instinct_rl.composable_parkour.step35_motion import FPS, Step35Cache, source_clock, tracking_scale
from instinct_rl.composable_parkour.step35_rsi import Step35Rsi, Step35RsiCfg
from instinct_rl.composable_parkour.step35_terrain import PLATFORM_THICKNESS, Step35TerrainBatch, Step35TerrainSettings
from instinctlab.motion_reference.motion_buffer import MotionBuffer
from .mirror_buffer import MirrorBuffer, MirrorBufferCfg


class Step35Buffer(MirrorBuffer):
    """The inherited _sample applies only the horizontal placement and yaw of the physical platform."""

    def enable_trajectories(self, traj_ids=None):
        self.cache = Step35Cache(self.isaac_joint_names, self.link_of_interests, self.device)

    def set_env_ids_assignments(self, env_ids):
        MotionBuffer.set_env_ids_assignments(self, env_ids)
        ids = torch.arange(env_ids.start, env_ids.stop, device=self.device)
        self.group = self._reference_groups(ids)
        self.terrain = Step35TerrainBatch(self.cfg, self.group, self.cache)
        self.edge_origin, self.edge_basis = self.terrain.edge_origin, self.terrain.edge_basis
        self.full_start, self.tail, self.end_index = self.cache.windows[self.group, 2:].unbind(-1)
        self.start_index = self.full_start.clone()
        self.alpha = torch.ones_like(self.terrain.delta_h)
        self.is_full = torch.ones_like(ids, dtype=torch.bool)
        self.rsi = Step35Rsi(self.group, self.cfg.sampling, self.cache.contacts)
        self.tracking_weight = self.alpha.clone()
        self._ranges = self.alpha.new_tensor([self.cfg.up_alpha, self.cfg.down_alpha])

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        symmetric_augmentation_mask_buffer[env_ids] = False
        ids = self.env_ids_to_assigned_ids(env_ids)
        self.terrain.reset(ids)
        down = self.group[ids] >= 2
        lo, hi = self._ranges[down.long()].unbind(-1)
        speed = torch.lerp(lo, hi, torch.rand_like(lo))
        fixed = self.cfg.fixed_alpha
        if not self.cfg.variable_speed:
            speed.fill_(1.)
        elif isinstance(fixed, (list, tuple)):
            speed = torch.where(down, float(fixed[1]), float(fixed[0]))
        elif fixed is not None:
            if fixed <= 0.:
                raise ValueError("Step35 fixed_alpha must be positive")
            speed.fill_(fixed)
        self.alpha[ids] = speed
        if self.cfg.rsi:
            self.start_index[ids], self.is_full[ids] = self.rsi.sample(ids, speed)
        else:
            self.start_index[ids], self.is_full[ids] = self.full_start[ids], True

    @property
    def complete_motion_lengths(self):
        return (self.end_index - self.full_start) / (FPS * self.alpha)

    @property
    def assigned_motion_lengths(self):
        return (self.end_index - self.start_index) / (FPS * self.alpha)

    def source_frame_at(self, elapsed_s):
        return source_clock(self.start_index, self.end_index, self.alpha, elapsed_s)[0]

    index_at = source_frame_at

    def get_current_motion_identifiers(self, env_ids=None):
        ids = self.env_ids_to_assigned_ids(env_ids)
        return [f"step35/{GROUPS[g]}" for g in self.group[ids].tolist()]

    def _local_samples(self, ids, index, names):
        group = self.group[ids, None].expand_as(index)
        values = self.cache.sample(group, index.float(), self.terrain.delta_h[ids, None].expand_as(index),
                                   self.alpha[ids, None].expand_as(index))
        for name in names:
            yield name, values[name]

    def fill_init_reference_state(self, env_ids, env_origins, state_buffer):
        super().fill_init_reference_state(env_ids, env_origins, state_buffer)
        if self.cfg.xy_noise:
            ids = self.env_ids_to_assigned_ids(env_ids)
            state_buffer.base_pos_w[env_ids, :2] += self.cache.safe_jitter(
                ids, self.group[ids], self.start_index[ids], self.terrain, self.cfg.xy_noise)

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        ids = self.env_ids_to_assigned_ids(env_ids)
        frame, valid, _ = source_clock(self.start_index[ids, None], self.end_index[ids, None],
                                       self.alpha[ids, None], sample_timestamp)
        data_buffer.validity[env_ids] = valid
        for name, values in self._sample(ids, frame, env_origins[env_ids], self.cache.data):
            getattr(data_buffer, name)[env_ids] = values

    def imitation_weight(self, frame):
        return tracking_scale(frame, self.tail, self.end_index, self.cfg.tail_weight)


@configclass
class Step35BufferCfg(MirrorBufferCfg):
    class_type: type = Step35Buffer
    terrain: str = "curriculum"
    platform_thickness: float = PLATFORM_THICKNESS
    settings: Step35TerrainSettings = field(default_factory=Step35TerrainSettings)
    sampling: Step35RsiCfg = field(default_factory=Step35RsiCfg)
    limits: Step35Limits = field(default_factory=Step35Limits)
    up_alpha: tuple = (.85, 1.)
    down_alpha: tuple = (.90, 1.)
    variable_speed: bool = True
    fixed_alpha: float | None = None
    xy_noise: float = .01
    tail_weight: float = .3
