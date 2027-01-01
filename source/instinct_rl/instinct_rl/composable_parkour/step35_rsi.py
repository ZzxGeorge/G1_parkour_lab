"""Per-group reference-state initialization on the Step35 source-frame clock."""

from dataclasses import dataclass

import torch

from .mirror_motion import CONTROL_HZ, GROUPS
from .rsi_bins import RsiBins
from .step35_motion import FPS, WINDOWS


@dataclass
class Step35RsiCfg:
    adaptive: bool = True
    bins: int = 10
    ema_alpha: float = .05
    min_visits: int = 16
    uniform_fraction: float = .5
    kernel_size: int = 3
    kernel_decay: float = .8
    min_steps: int = 16
    # Leave enough of the first plant for the second-foot event to be observable.
    up_last_frame: int = 751
    down_last_frame: int = 798


class _SourceBins(RsiBins):
    """Reuse the Stage 2 backwards failure kernel, with discrete supported starts.

    The Stage 2 bins are contiguous 50 Hz ticks. Here each direction spans the
    same number of normalized bins, including phases where no foot is planted.
    """

    def __init__(self, cfg, contacts):
        self.num_bins = cfg.bins
        self.min_steps = cfg.min_steps
        device = contacts.device
        windows = torch.tensor(WINDOWS, device=device).repeat_interleave(2, dim=0)
        stored, _, self.full, _, self.end = windows.unbind(1)
        last = torch.tensor([cfg.up_last_frame, cfg.down_last_frame], device=device).repeat_interleave(2)
        self.frames = stored[:, None] + torch.arange(contacts.shape[1], device=device)
        self.legal = (self.frames > self.full[:, None]) & (self.frames <= last[:, None]) & contacts.any(-1)
        self.frame_bins = self.index(torch.arange(4, device=device)[:, None], self.frames)
        self.legal_counts = torch.zeros(4, cfg.bins, device=device)
        self.legal_counts.scatter_add_(1, self.frame_bins, self.legal.float())
        self.uniform = self.legal_counts / self.legal_counts.sum(-1, keepdim=True).clamp_min(1.)
        # Slide a late/airborne failure back to the nearest preceding legal bin.
        # Rows select candidate starts, columns denote actual failure phases.
        bins = torch.arange(cfg.bins, device=device)
        anchor = torch.where(self.legal_counts > 0, bins, 0).cummax(1).values
        lag = anchor[:, None, :] - bins[None, :, None]
        self._kernel = torch.where((lag >= 0) & (lag < cfg.kernel_size), cfg.kernel_decay ** lag.clamp_min(0), 0.)

    def index(self, group, frames):
        phase = (frames - self.full[group]) / (self.end[group] - self.full[group])
        return (phase * self.num_bins).long().clamp_(0, self.num_bins - 1)

    def sample(self, group, alpha, probabilities):
        # Uniform within each bin, then mask by actual physical time remaining at this speed.
        per_frame = (probabilities / self.legal_counts.clamp_min(1.)).gather(1, self.frame_bins)
        remaining = self.end[group, None] - self.frames[group]
        safe = self.legal[group] & (remaining >= self.min_steps * (FPS / CONTROL_HZ) * alpha[:, None])
        cdf = (per_frame[group] * safe).cumsum(-1)
        mass = cdf[:, -1]
        u = torch.rand_like(mass) * mass
        idx = (cdf <= u[:, None]).sum(-1).clamp_max_(cdf.shape[1] - 1)
        return self.frames[group, idx], mass > 0.


class Step35Rsi:
    """Alternate Full/RSI resets independently in each group, even across partial resets."""

    def __init__(self, group, cfg, contacts):
        self.group, self.cfg = group, cfg
        self.bins = _SourceBins(cfg, contacts)
        self._member = group[:, None] == torch.arange(4, device=group.device)
        self.reset_count = group.new_zeros(4)
        self.visits = torch.zeros_like(self.bins.uniform)
        self.failures = torch.zeros_like(self.visits)
        self.ema = torch.zeros_like(self.visits)
        self.probability = self.bins.uniform.clone()
        self.pending = self.ema.new_zeros((4, cfg.bins, 2))

    def sample(self, ids, alpha):
        group = self.group[ids]
        member = self._member[ids]
        ordinal = self.reset_count + member.cumsum(0)
        self.reset_count += member.sum(0)
        interior, available = self.bins.sample(group, alpha, self.probability)
        is_full = ((ordinal % 2 == 1) & member).any(1) | ~available
        return torch.where(is_full, self.bins.full[group], interior), is_full

    @torch.no_grad()
    def record(self, row, done):
        """Settle each visited bin once at episode end; no per-step exposure bias from speed."""
        group = row["group"]
        done = done.bool().view(-1)
        first = self.bins.index(group, row["start_index"])
        final = self.bins.index(group, row["source_frame"])
        bins = torch.arange(self.cfg.bins, device=group.device)
        visited = done[:, None] & (bins >= first[:, None]) & (bins <= final[:, None])
        failure = (done & ~row["completed"])[:, None] & (bins == final[:, None])
        self.pending.index_add_(0, group, torch.stack((visited, failure), -1).float())

    def _distribution(self):
        cfg = self.cfg
        rates = torch.where(self.visits >= cfg.min_visits, self.ema, 0.)
        adaptive = self.bins.probabilities(rates)
        mix = 1. - cfg.uniform_fraction if cfg.adaptive else 0.
        self.probability.copy_(torch.lerp(self.bins.uniform, adaptive, mix))

    def update(self):
        visits, failures = self.pending.unbind(-1)
        self.visits += visits
        self.failures += failures
        rate = failures / visits.clamp_min(1.)
        self.ema.copy_(torch.where(visits > 0, torch.lerp(self.ema, rate, self.cfg.ema_alpha), self.ema))
        self.pending.zero_()
        self._distribution()
        peak, index = self.probability.max(1)
        entropy = -(self.probability * self.probability.clamp_min(1.e-12).log()).sum(1)
        values = dict(sampling_entropy=entropy, max_probability=peak, most_sampled_bin=index.float(),
                      peak_failure_ema=self.ema.amax(1))
        return {f"Step35RSI/{name}/{key}": data[i] for i, name in enumerate(GROUPS) for key, data in values.items()}

    def state_dict(self):
        return {key: getattr(self, key).clone() for key in
                ("visits", "failures", "ema", "probability", "pending", "reset_count")}

    def load_state_dict(self, state):
        for key in ("visits", "failures", "ema", "pending", "reset_count"):
            getattr(self, key).copy_(state[key])
        self._distribution()
