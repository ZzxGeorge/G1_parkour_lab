"""Command-invariant skill supervision. The student always sees the live command."""

import math

import torch

from instinct_rl.composable_parkour.v32_checkpoint import migrate_v32
from instinct_rl.composable_parkour.v321_commands import mixed_command, yaw_counts, yaw_metrics
from .composable_v3_ppo import COMMAND
from .composable_v32_ppo import ComposableV32PPO


class ComposableV321PPO(ComposableV32PPO):
    checkpoint_key = "stage3_v321_version"
    checkpoint_name = "Stage 3 V3.2.1"
    source_fields = ("v31_source", "v32_source")

    def import_v32(self, state, path):
        return migrate_v32(state, path, self)

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        self.replay_counts = torch.zeros(4, dtype=torch.long, device=self.device)

    def _stage2_input(self, raw, ids, obs_pack):
        inputs = raw.index_select(0, ids)
        aux = obs_pack["v3_state"].index_select(0, ids)
        straight = torch.zeros_like(aux[:, :3])
        straight[:, 0] = aux[:, 0].clamp(.4, 1.2)
        inputs[:, COMMAND] = torch.where(aux[:, 4:].bool(), straight, inputs[:, COMMAND])
        return inputs

    def _replay_batch(self):
        # sample() uses index_select. Mutate just that copy before the original
        # replay path normalizes it once. No changes to labels or PPO storage.
        raw, labels, ticks = self.replay.sample(self.replay_batch_size)
        cfg = self.stage.v3
        eligible = ticks >= math.ceil(cfg.replay_augmentation_start_s / self.stage.dt - 1.e-8)
        self.replay_counts[0].add_(eligible.sum())
        if cfg.replay_augmentation_enabled:
            u = torch.rand(4, len(raw), device=raw.device)
            mask = eligible & (u[3] < cfg.replay_augmentation_probability)
            command = mixed_command(u[:3], cfg.commands)
            raw[:, COMMAND] = torch.where(mask[:, None], command, raw[:, COMMAND])
            self.replay_counts[1:].add_(yaw_counts(command[:, 2], mask, cfg.commands.yaw_limit))
        return raw, labels

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        counts = self.replay_counts.clone()
        self.replay_counts.zero_()
        eligible, augmented = counts[:2]
        self._metrics.update(yaw_metrics("replay", counts[1:]))
        self._metrics["V321/replay/eligible_samples"] = eligible
        self._metrics["V321/replay/augmented_samples"] = augmented
        self._metrics["V321/replay/augmented_fraction"] = augmented / eligible.clamp_min(1)
        return losses, stats
