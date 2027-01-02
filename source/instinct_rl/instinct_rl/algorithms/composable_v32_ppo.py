"""V3.2 shares V3.1's entire update except for the walking imitation term."""

import torch

from instinct_rl.composable_parkour.v32_checkpoint import migrate_v31
from instinct_rl.composable_parkour.v32_walk import SCENES, walk_loss, walk_scene
from .composable_v3_ppo import COMMAND
from .composable_v31_ppo import ComposableV31PPO


class ComposableV32PPO(ComposableV31PPO):
    checkpoint_key = "stage3_v32_version"
    checkpoint_name = "Stage 3 V3.2"
    source_fields = ("v31_source",)
    group_names = "LOCO/UP/DOWN"
    switches = ComposableV31PPO.switches + ("learning_rate",)

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        self.walk_cfg = self.stage.v3.walk_bc
        self.walk_weights = self.walk_cfg.weights(self.device)
        self.walk_scene = torch.zeros_like(self.core_source, dtype=torch.long)
        self.scene_ids = torch.arange(len(SCENES), device=self.device)
        self.walk_totals = torch.zeros(3, len(SCENES), device=self.device)
        for key in self.source_fields:
            setattr(self, key, None)

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        # Save a decision-time label, not the next command after physics or auto-reset.
        command = obs_pack["action_keep_raw_policy"][:, COMMAND]
        self.walk_scene[self.storage.step].copy_(walk_scene(command, self.groups, self.walk_cfg))
        return super().act_with_obs_pack(obs, critic_obs, obs_pack)

    def _walk_bc_error(self, minibatch, error):
        return error

    def compute_losses(self, minibatch):
        losses, parts, stats = super().compute_losses(minibatch)
        scene = self.walk_scene[minibatch.time_ids, minibatch.env_ids]
        valid = minibatch.keep_weights[:, 0]
        error = (self.actor_critic.action_mean - minibatch.keep_actions).square().mean(-1)
        scaled = self._walk_bc_error(minibatch, error)
        losses["walk_bc"] = walk_loss(scaled, valid, scene, self.walk_weights)
        stats["Transition/keep/walk_loss"] = losses["walk_bc"].detach() * self.walk_bc_coef
        with torch.no_grad():
            masks = (scene[:, None] == self.scene_ids) * valid[:, None]
            sums = (masks * error[:, None]).sum(0)
            self.walk_totals[0].add_(masks.sum(0))
            self.walk_totals[1].add_(sums)
            if scaled is not error:
                sums = (masks * scaled[:, None]).sum(0)
            self.walk_totals[2].add_(sums * self.walk_weights / valid.sum().clamp_min(1.))
        return losses, parts, stats

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        counts, sums, contributions = self.walk_totals
        # Each transition appears once per epoch. The four weighted losses sum
        # to the actual minibatch-averaged contribution in the PPO objective.
        for i, name in enumerate(SCENES):
            prefix = f"V32/walk_bc/{name}/"
            self._metrics[prefix + "valid_samples"] = counts[i] / self.num_learning_epochs
            self._metrics[prefix + "mse"] = sums[i] / counts[i].clamp_min(1.)
            self._metrics[prefix + "weighted_loss"] = (
                contributions[i] * self.walk_bc_coef / (self.num_learning_epochs * self.num_mini_batches)
            )
        self.walk_totals.zero_()
        return losses, stats

    def import_v31(self, state, path):
        return migrate_v31(state, path, self)

    def state_dict(self):
        saved = super().state_dict()
        saved.update({key: getattr(self, key) for key in self.source_fields})
        return saved

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for key in self.source_fields:
            setattr(self, key, state_dict.get(key))
        counts = tuple(map(len, self.rows))
        levels = self.stage.stats.levels.tolist()
        replay = (f"{self.replay.size}/{self.replay_capacity}, frozen={self.replay.frozen}"
                  if self.replay is not None else "disabled")
        source = self.source_fields[-1]
        print(f"[{self.checkpoint_name}] {source}={getattr(self, source)}, {self.group_names}={counts}, lr={self.learning_rate:g}, "
              f"warmup={self.in_critic_warmup}, levels={levels}, replay={replay}")
