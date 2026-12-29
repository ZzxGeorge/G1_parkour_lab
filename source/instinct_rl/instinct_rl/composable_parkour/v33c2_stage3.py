"""V3.3-C.2. Bind reset-time dimensions to the B policy and physical measurements."""

from dataclasses import dataclass, field

import torch

from .mirror_metrics import MirrorMetrics
from .transition_match import _offsets
from .transition_sampling import GROUND
from .v33b_stage3 import V33BSettings, V33BState
from .v33c2_commands import V33C2Commands, fit_platform_plan
from .v33c2_size import SizeCfg, SizeCurriculum, V33C2Metrics


@dataclass
class V33C2Settings(V33BSettings):
    size: SizeCfg = field(default_factory=SizeCfg)


class V33C2State(V33BState):
    commands_type = V33C2Commands
    metrics_type = V33C2Metrics

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        self.depth, self.span = buffer.terrain.depth, buffer.terrain.span
        self.platform_margin = torch.full_like(self.vx, self.cfg.platform_margin)
        self.sizes = SizeCurriculum(self.v3.size, self.group, getattr(cfg, "size_initial_levels", (0, 0)))
        self.stats.sizes = buffer.sizes = self.sizes
        levels = getattr(cfg, "entry_initial_levels", (0, 0))
        for i, fixed in enumerate(self.cfg.fixed_levels):
            self.stats.levels[i] = fixed if fixed >= 0 else levels[i]
        # Only REF resets need the unperturbed foot envelope. The height slope
        # changes z only, and rotation about the entry preserves edge-frame xy.
        soles = MirrorMetrics(0, self.group.device)
        self.centres, self.radii = soles.centres, soles.radii

    def draw(self, ids):
        starts = super().draw(ids)
        # Ground has no active slot. Keep its original world spawn and virtual
        # exit frame, even if a smaller, unused LOCO platform was drawn.
        flat = self.loco[ids] & (starts.loco_type == GROUND)
        edge = self.buffer.edge_origin
        edge[ids] = torch.where(flat[:, None], self.buffer.cache.edge_origin[2], edge[ids])
        return starts

    def _on_entry(self, ids, trigger):
        super()._on_entry(ids, trigger)
        # Latch the actual decision, including arcs shortened to zero.
        composite = (self.entry_command[ids, 1:] != 0.).any(1)
        self.commands.entry_arc[ids] |= trigger & composite

    def fit_ref_noise(self, ids, noise):
        """Bound translation in the true exit frame, keeping both Rev10 sole footprints inside."""
        buf = self.buffer
        data = buf.cache.data
        k = buf.start_index[ids]
        ankles = self.reference.ankles
        frame = buf.cache.edge_basis[2].expand(len(ids), -1, -1)
        pos = (data["link_pos_w"][2, k][:, ankles] - buf.cache.edge_origin[2]) @ frame
        quat = data["link_quat_w"][2, k][:, ankles]
        balls = pos[:, :, None] + _offsets(quat, self.centres, frame)
        # The remaining clearance also accommodates the B joint-angle jitter.
        pad = self.radii[..., None] + 3. * self.cfg.ref_joint_noise
        half = self.span[ids] * .5
        lower = torch.stack((-self.depth[ids], -half), 1) - (balls[..., :2] - pad).amin((1, 2))
        upper = torch.stack((torch.zeros_like(half), half), 1) - (balls[..., :2] + pad).amax((1, 2))
        basis = buf.edge_basis[ids, :2, :2]
        local = torch.bmm(noise[:, None], basis).squeeze(1)
        bounded = local.clamp(lower.clamp_max(0.), upper.clamp_min(0.))
        return torch.where(self.down[ids, None], torch.bmm(basis, bounded[..., None]).squeeze(2), noise)

    def fit_platform_plan(self, ids, plan, hold, on_box):
        return fit_platform_plan(self, ids, plan, hold, on_box)

    def _wrong_edge(self, s):
        wrong = super()._wrong_edge(s)
        # UP may approach obliquely on unbounded ground. Enforce the lane
        # at the interaction band and throughout CORE and FOLLOW.
        wrong &= ~(self.up & ~self.started & (s.root[:, 0] < -self.trigger_distance))
        ground = s.ground_load >= self.limits.min_foot_n
        wrong |= self.up & self.recovered & ground.any(1)
        # A foot may land before the pelvis crosses. Do not credit a side
        # landing as a valid descent, even while the pelvis is still on top.
        outside = (s.feet[..., 0] < -self.depth[:, None]) | (s.feet[..., 1].abs() > self.span[:, None]*.5)
        wrong |= self.down & ~self.recovered & (outside & ground).any(1)
        return wrong
