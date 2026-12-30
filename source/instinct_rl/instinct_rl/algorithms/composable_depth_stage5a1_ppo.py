"""Stage 5A.1. Preserve scarce climb and recovery decisions independently of their frequency."""

import math

import torch

from instinct_rl.composable_parkour.stage5a1_gradients import gradient_metrics
from .composable_depth_stage5a_ppo import ComposableDepthStage5APPO
from .ppo import PPO


PHASES = ("loco", "fast_turn", "approach", "up_core", "down_core", "up_follow", "down_follow")


def phase_keep_terms(mean, reference, masks, weights, reduction):
    """One term per decision group. The final Push column has zero weight and its own count."""
    error = (mean - reference.detach()).square().mean(dim=-1)
    counts = masks.sum(0)
    sums = (masks * error[:, None]).sum(0)
    denominator = counts.clamp_min(1) if reduction == "phase" else error.numel()
    return weights * (sums / denominator), counts, sums.detach()


class ComposableDepthStage5A1PPO(ComposableDepthStage5APPO):
    checkpoint_key = "stage5a1_version"
    checkpoint_name = "Stage 5A.1"
    segments = PHASES + ("push",)
    split_follow = True
    switches = (ComposableDepthStage5APPO.common_switches
                + tuple("keep_" + name for name in PHASES)
                + ("keep_reduction", "keep_coef", "gradient_interval"))

    def __init__(self, actor_critic, *, keep_reduction="phase", keep_coef=1.,
                 keep_loco=.10, keep_fast_turn=.05, keep_approach=.10,
                 keep_up_follow=.10, keep_down_follow=.25, gradient_interval=50,
                 resume_override_keys=(), **kwargs):
        self.keep_reduction, self.keep_coef = keep_reduction, keep_coef
        self.keep_up_follow, self.keep_down_follow = keep_up_follow, keep_down_follow
        self.gradient_interval = gradient_interval
        self.resume_override_keys = resume_override_keys
        self._probe = False
        super().__init__(actor_critic, keep_loco=keep_loco, keep_fast_turn=keep_fast_turn,
                         keep_approach=keep_approach, **kwargs)

    def _configure_keep(self):
        super()._configure_keep()
        if self.keep_reduction not in ("phase", "global"):
            raise ValueError("keep_reduction must be 'phase' or 'global'.")
        if not math.isfinite(self.keep_coef) or self.keep_coef < 0:
            raise ValueError("keep_coef must be finite and non-negative.")
        if not isinstance(self.gradient_interval, int) or self.gradient_interval < 0:
            raise ValueError("gradient_interval must be a non-negative integer (0 disables the probe).")

    def compute_losses(self, minibatch):
        losses, parts, stats = PPO.compute_losses(self, minibatch)
        if self.keep_enabled:
            terms, counts, sums = phase_keep_terms(
                self.actor_critic.action_mean, minibatch.keep_actions,
                minibatch.keep_segments[:, None] == self.segment_ids, self.keep_table, self.keep_reduction,
            )
            # PPO.update applies keep_coef to this entry. Use the scaled value only for diagnostics here.
            losses["keep"] = terms.sum()
            self.keep_totals[0].add_(counts)
            self.keep_totals[1].add_(sums)
            self.keep_totals[2].add_(self.keep_coef * terms.detach())
            if self._probe:
                self._probe = False
                self._metrics.update(gradient_metrics(
                    self.actor_critic, losses["surrogate_loss"], self.keep_coef * losses["keep"],
                ))
        return losses, parts, stats

    def _keep_metrics(self, counts, sums, contributions, warmup):
        super()._keep_metrics(counts, sums, contributions, warmup)
        fractions = counts / counts.sum().clamp_min(1)
        for i, name in enumerate(self.segments):
            self._metrics[f"Stage5A/keep/{name}/fraction"] = fractions[i]
        # Preserve the original FOLLOW series for side-by-side comparisons with 5A.
        prefix = "Stage5A/keep/follow/"
        follow = slice(PHASES.index("up_follow"), PHASES.index("down_follow") + 1)
        self._metrics[prefix + "samples"] = counts[follow].sum() / (1 if warmup else self.num_learning_epochs)
        self._metrics[prefix + "mse"] = sums[follow].sum() / counts[follow].sum().clamp_min(1)
        self._metrics[prefix + "weighted_loss"] = (
            contributions[follow].sum() / (self.num_learning_epochs * self.num_mini_batches))

    def update(self, current_learning_iteration):
        # Runner passes the completed iteration count, including warmup and resumed iterations.
        step = current_learning_iteration + 1 - self.critic_warmup_iterations
        self._probe = (self.keep_enabled and not self.in_critic_warmup and self.gradient_interval > 0
                       and step % self.gradient_interval == 0)
        losses, stats = super().update(current_learning_iteration)
        if "keep" in losses:
            # PPO returns detached, unscaled means. Log the actual contribution to total_loss.
            losses["keep"] = self.keep_coef * losses["keep"]
        return losses, stats
