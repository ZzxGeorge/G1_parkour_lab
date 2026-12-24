"""Map Climb58 source-frame limits to legal starts on the 50 Hz reference clock."""

import torch

from .mirror_motion import CONTROL_HZ


def full_start_indices(cache, cfg):
    """First 50 Hz tick at or after each requested NPZ frame, independent of RSI bounds."""
    frames = cache.source_frame
    targets = frames.new_tensor([cfg.up_full_start_frame, cfg.down_full_start_frame]).repeat_interleave(2)
    starts = torch.searchsorted(frames, targets[:, None]).squeeze(1)
    if (starts >= cache.end).any():
        raise ValueError("Each Climb58 Full start must leave at least one control step.")
    return starts


class RsiBins:
    """Static bin geometry for the four independent Mirror references."""

    def __init__(self, cache, cfg):
        frames = cache.source_frame
        self.steps_per_bin = round(CONTROL_HZ * cfg.adaptive_bin_duration_s)
        size, decay = cfg.adaptive_kernel_size, cfg.adaptive_kernel_decay
        if self.steps_per_bin < 1 or size < 1 or not 0. <= decay <= 1.:
            raise ValueError("RSI needs at least one tick per bin, a positive kernel size and decay in [0,1].")
        self.bin_counts = cache.end // self.steps_per_bin + 1  # include the final physical outcome
        self.num_bins = (frames.shape[1] - 1) // self.steps_per_bin + 1

        # The cached NPZ coordinates are fractional and descent rows are padded.
        # Include both source bounds, but leave at least one executable action.
        bounds = frames.new_tensor([cfg.up_rsi_frames, cfg.down_rsi_frames]).repeat_interleave(2, dim=0)
        self.first = torch.searchsorted(frames, bounds[:, :1].contiguous()).squeeze(1)
        stop = torch.searchsorted(frames, bounds[:, 1:].contiguous(), right=True).squeeze(1)
        self.stop = torch.minimum(stop, cache.end)
        if (self.first >= self.stop).any():
            raise ValueError("No executable Climb58 RSI frames in the configured source interval.")

        bins = torch.arange(self.num_bins, device=frames.device)
        left = bins * self.steps_per_bin
        self._start = torch.maximum(left, self.first[:, None])
        right = torch.minimum(left + self.steps_per_bin, self.stop[:, None])
        self.legal_counts = (right - self._start).clamp_min(0)
        self.uniform = self.legal_counts / (self.stop - self.first)[:, None]

        # Rows are starts i, columns are failures j. For late failures slide the
        # *whole* preparation kernel back to the last accessible window.
        last = (self.stop - 1) // self.steps_per_bin
        anchor = torch.minimum(bins, last[:, None])
        lag = anchor[:, None, :] - bins[None, :, None]
        active = (lag >= 0) & (lag < size) & (bins < self.bin_counts[:, None, None])
        self._kernel = torch.where(active, decay ** lag.clamp_min(0), 0.)

    def probabilities(self, ema):
        """Non-causal weighted failure rate, normalized independently per skill."""
        # Pro-rate clipped edge bins by how many legal starts they actually offer.
        weights = (self._kernel * ema[:, None, :]).sum(-1) * self.legal_counts
        mass = weights.sum(-1, keepdim=True)
        return torch.where(mass > 0., weights / mass.clamp_min(1.e-30), self.uniform)

    def sample(self, group, adaptive, probabilities):
        """Draw a bin and a uniform legal tick in it, with frame-uniform fallback."""
        distribution = torch.where(adaptive[:, None], probabilities[group], self.uniform[group])
        cdf = distribution.cumsum(-1)
        u, v = torch.rand((2, group.numel()), device=group.device)
        # Scale by the actual CDF endpoint to avoid selecting padded tail bins.
        selected = (cdf <= (u * cdf[:, -1])[:, None]).sum(-1)
        return self._start[group, selected] + (v * self.legal_counts[group, selected]).long()
