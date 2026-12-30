"""Stage 5A uses the C.2 reward/event clock and adds LOCO-only velocity pushes."""

from dataclasses import asdict, dataclass

import torch

from .transition_sampling import GROUND, LOCO, PLATFORM
from .v33c2_stage3 import V33C2State


@dataclass
class PushCfg:
    enabled: bool = True
    first_s: tuple = (2., 4.)
    interval_s: tuple = (5., 8.)
    ground_mps: float = .20
    platform_mps: float = .10
    platform_margin_m: float = .40
    exempt_s: float = .5


def platform_clearance(xy, depth, span):
    """Signed distance to the nearest side in C.2's exit frame, x in [-depth, 0]."""
    x, y = xy.unbind(1)
    return torch.minimum(torch.minimum(-x, depth + x), .5 * span - y.abs())


class LocoPush:
    """Use the existing per-episode control tick. Observation reads never advance a timer."""

    def __init__(self, cfg, tick, dt):
        self.cfg, self.dt = cfg, dt
        if (any(not 0 < lo <= hi for lo, hi in (cfg.first_s, cfg.interval_s))
                or min(cfg.ground_mps, cfg.platform_mps, cfg.platform_margin_m, cfg.exempt_s) < 0):
            raise ValueError("Expected positive Push intervals and non-negative speeds, clearance and window.")
        self.window = round(cfg.exempt_s / dt)
        self.next_tick = torch.zeros_like(tick)
        self.last_tick = torch.full_like(tick, -1)
        self.masked = tick.new_zeros(())
        self.samples = self.count = 0

    def _draw(self, ids, bounds):
        # Round a continuous delay up to the first control boundary at or after its deadline.
        return torch.empty(ids.shape, device=ids.device).uniform_(*bounds).div_(self.dt).ceil_().long()

    def reset(self, ids):
        self.last_tick[ids] = -1
        if self.cfg.enabled:
            self.next_tick[ids] = self._draw(ids, self.cfg.first_s)

    def exempt(self, tick):
        elapsed = tick - self.last_tick
        return (self.last_tick >= 0) & (elapsed > 0) & (elapsed <= self.window)

    @torch.no_grad()
    def before_physics(self, stage, write_velocity):
        """At k the action is already sampled. The first affected observation is at k+1."""
        cfg, tick = self.cfg, stage.tick
        if not cfg.enabled:
            return
        self.masked.add_(self.exempt(tick).sum())
        self.samples += len(tick)
        due = (tick >= self.next_tick).nonzero(as_tuple=True)[0]
        if not len(due):
            return
        # Consume every deadline, including skipped Edge, skill and near-boundary rows.
        self.next_tick[due] = tick[due] + self._draw(due, cfg.interval_s)
        clearance = platform_clearance(stage.xy[due], stage.depth[due], stage.span[due])
        surface = stage.loco_type[due]
        platform = (surface == PLATFORM) & (clearance >= cfg.platform_margin_m)
        speed = torch.where(surface == GROUND, cfg.ground_mps, platform * cfg.platform_mps)
        active = (stage.group[due] == LOCO) & (speed > 0)
        rows = due[active]
        if not len(rows):
            return
        # Advanced indexing copies the six world-frame COM velocity components.
        velocity = stage.robot_data.root_com_vel_w[rows]
        velocity[:, :2] += torch.empty_like(velocity[:, :2]).uniform_(-1., 1.) * speed[active, None]
        write_velocity(velocity, env_ids=rows)
        self.last_tick[rows] = tick[rows]
        self.count += len(rows)

    def metrics(self):
        out = {"Stage5A/push/count": self.count,
               "Stage5A/push/masked_fraction": self.masked / max(1, self.samples)}
        self.masked.zero_()
        self.samples = self.count = 0
        return out


class DepthStage5AState(V33C2State):
    """C.2 still owns begin_action(), advance(), support latches, rewards and AMP gates."""

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        self.push = LocoPush(cfg.push, self.tick, dt)
        self.joint_config.update(push=asdict(cfg.push))
        self.baseline_remaining = cfg.gait.baseline_iterations
        self.sensor_metrics = None

    def _trusted(self, index):
        # Skip the Stage 2 pose comparison. Keep uses the actual decision phase,
        # including natural starts and CORE after the demonstration has ended.
        return torch.zeros_like(self.loco)

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        self.push.reset(ids)

    def keep_context(self):
        # Snapshot after command publication, before the action. On the step
        # producing recovery the policy still sees CORE, then FOLLOW at k+1.
        return torch.stack((self.group, self.core, self.recovered, self.push.exempt(self.tick)), 1).float()

    def metrics(self):
        result = super().metrics()
        result.update(self.push.metrics())
        if self.sensor_metrics is not None:
            result.update(self.sensor_metrics())
        return result
