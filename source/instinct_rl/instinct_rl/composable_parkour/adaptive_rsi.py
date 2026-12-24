"""Stage 2 failure statistics and the rollout-level RSI curriculum.

The environment owns one sampler. It draws reset states from the last finished
rollout. DAgger supplies actual roll-in decisions and action errors after each
step, using only the outgoing episode snapshot for attribution.
"""

import torch

from .mirror_motion import CONTROL_HZ, GROUPS
from .rsi_bins import RsiBins, full_start_indices


FULL, UNIFORM, ADAPTIVE = range(3)


class AdaptiveRsi:
    def __init__(self, cache, cfg, num_envs):
        self.cfg = cfg
        if not (0 < cfg.full_start_fraction < 1 and 0 <= cfg.adaptive_final_fraction <= 1 - cfg.full_start_fraction
                and 0 <= cfg.adaptive_start_iteration < cfg.adaptive_end_iteration):
            raise ValueError("Invalid Stage 2 RSI fractions or curriculum iterations.")
        if not (0 < cfg.adaptive_ema_alpha <= 1 and 0 < cfg.adaptive_min_student_fraction <= 1
                and cfg.adaptive_min_visits >= 1 and cfg.adaptive_student_window_s > 0):
            raise ValueError("Invalid Stage 2 failure statistics settings.")
        self.bins = RsiBins(cache, cfg)
        self.full_starts = full_start_indices(cache, cfg)
        self.lengths = self.bins.bin_counts.tolist()
        self.iteration = 0
        self.ema = torch.zeros_like(self.bins.uniform)
        self.probability = self.bins.uniform.clone()
        self.ready = torch.zeros_like(cache.end, dtype=torch.bool)
        self._first_bin = self.bins.first // self.bins.steps_per_bin
        self._accessible = torch.arange(self.bins.num_bins, device=cache.end.device) >= self._first_bin[:, None]
        self._pending = self.ema.new_zeros((*self.ema.shape, 5))
        self.visits, self.failures, self.tracking, self.mse_sum, self.mse_count = (
            torch.zeros_like(self.ema) for _ in range(5)
        )
        # Recent realized student actions, including the step causing an outcome.
        self.window = max(1, round(CONTROL_HZ * cfg.adaptive_student_window_s))
        self._recent = self.ema.new_zeros((self.window, num_envs))
        self._cursor = 0

    @property
    def target_ratio(self):
        """Fraction of all skill starts, measured in completed training iterations."""
        cfg = self.cfg
        if not cfg.adaptive_rsi_enabled:
            return 0.
        elapsed = self.iteration - cfg.adaptive_start_iteration
        duration = cfg.adaptive_end_iteration - cfg.adaptive_start_iteration
        return cfg.adaptive_final_fraction * min(1., max(0., elapsed / duration))

    def sample(self, group, ordinal):
        """An ordinal of zero denotes a loco placeholder. Keep the original alternating full starts."""
        fraction = 1. - self.cfg.full_start_fraction
        # Compute the increment in the per-group quota, even on asynchronous resets.
        rsi = (ordinal > 0) & ((ordinal * fraction).floor() > ((ordinal - 1) * fraction).floor())
        draw = torch.rand(group.shape, device=group.device)
        adaptive = rsi & self.ready[group] & (draw < self.target_ratio / fraction)
        tick = self.bins.sample(group, adaptive, self.probability)
        source = torch.where(adaptive, ADAPTIVE, torch.where(rsi, UNIFORM, FULL))
        # A Full draw and an RSI draw can land on the same tick. Loco has no skill clock.
        full = torch.where(ordinal > 0, self.full_starts[group], 0)
        return torch.where(rsi, tick, full), source

    @torch.no_grad()
    def record(self, row, done, valid, teacher_rollin, mse):
        """One at-risk visit per episode/bin, settled at its last tick or termination.

        This avoids both counting ten visits per failure and assigning an exit
        failure to a different rollout than its denominator. Censored exits
        (e.g. tracking only) never supply a false success or physical failure.
        """
        skill = row["group"] > 0
        group = (row["group"] - 1).clamp_min(0)
        step = row["episode_step"]
        self._recent[self._cursor].copy_(~teacher_rollin.view(-1))
        self._cursor = (self._cursor + 1) % self.window
        fraction = self._recent.sum(0) / step.clamp(1, self.window)
        self._recent.masked_fill_(done[None, :], 0.)

        tick = row["cache_index"]
        width = self.bins.steps_per_bin
        settled = done | ((tick + 1) % width == 0)
        observed = ~done | row["physical_failure"] | row["completed"]
        visit = skill & valid & settled & observed & (fraction >= self.cfg.adaptive_min_student_fraction)
        if self.cfg.adaptive_full_only:
            visit &= row["start_source"] == FULL
        failed = visit & row["physical_failure"]
        lost = skill & row["tracking_lost"]
        # Physical outcomes are located at the post-action clock. MSE describes
        # the action taken one tick earlier and never affects the sampling law.
        flat = self._pending.view(-1, 5)
        offset = group * self.bins.num_bins
        flat[:, :3].index_add_(0, offset + tick // width, torch.stack((visit, failed, lost), 1).float())
        labeled = skill & valid
        action_tick = torch.maximum(row["start_index"], tick - 1)
        flat[:, 3:].index_add_(0, offset + action_tick // width,
                              torch.stack((torch.where(labeled, mse, 0.), labeled), 1))

    def _distribution(self):
        # Only bins with enough visits influence sampling. A late loss can
        # inform a preparation window even when its own bin cannot be sampled.
        rates = torch.where(self.visits >= self.cfg.adaptive_min_visits, self.ema, 0.)
        self.ready.copy_(((rates > 0) & self._accessible).any(1))
        self.probability.copy_(self.bins.probabilities(rates))

    def finish_rollout(self, iteration):
        self.iteration = int(iteration)
        visits, failures, tracking, mse_sum, mse_count = self._pending.unbind(2)
        self.visits += visits
        self.failures += failures
        self.tracking += tracking
        self.mse_sum += mse_sum
        self.mse_count += mse_count
        rate = failures / (visits + 1.e-8)
        updated = torch.lerp(self.ema, rate, self.cfg.adaptive_ema_alpha)
        self.ema.copy_(torch.where(visits > 0, updated, self.ema))
        self._distribution()
        self._pending.zero_()

    def metrics(self):
        p = self.probability
        # As in BeyondMimic, normalize entropy by the log of the number of choices.
        legal = (self.bins.legal_counts > 0).sum(1).clamp_min(2)
        entropy = -(p * p.clamp_min(1.e-12).log()).sum(1) / legal.log()
        peak, hardest = p.max(1)
        mean = self.ema.sum(1) / (self.visits > 0).sum(1).clamp_min(1)
        metrics = {"sampling_entropy": entropy, "max_sampling_probability": peak,
                   "hardest_bin": torch.where(self.ready, hardest, -1).float(), "mean_failure_rate": mean}
        return {f"Distill/{name}/{key}": value[i] for i, name in enumerate(GROUPS) for key, value in metrics.items()}

    def diagnostics(self):
        interval = self.cfg.adaptive_bin_log_interval
        if interval <= 0 or (self.iteration != 1 and self.iteration % interval):
            return None
        values = dict(failure_rate=self.ema, probability=self.probability, visits=self.visits,
                      failures=self.failures, tracking_lost=self.tracking,
                      action_mse=self.mse_sum / self.mse_count.clamp_min(1))
        return {name: {key: value[i, :n] for key, value in values.items()}
                for i, (name, n) in enumerate(zip(GROUPS, self.lengths))}

    def state_dict(self):
        return dict(iteration=self.iteration, steps_per_bin=self.bins.steps_per_bin, visits=self.visits,
                    failures=self.failures, ema=self.ema, tracking=self.tracking, probability=self.probability,
                    mse_sum=self.mse_sum, mse_count=self.mse_count, enabled=self.cfg.adaptive_rsi_enabled)

    def restore(self, state, iteration):
        """Load statistics into a new scene. Respect this run's ablation switch."""
        self.iteration = int(iteration)
        self._recent.zero_()
        self._pending.zero_()
        if state is not None:
            if state["steps_per_bin"] != self.bins.steps_per_bin:
                raise ValueError("Cannot resume RSI statistics with a different bin duration.")
            for key in ("visits", "failures", "ema", "tracking", "mse_sum", "mse_count"):
                getattr(self, key).copy_(state[key])
        self._distribution()
