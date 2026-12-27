"""Stage 3 V3. The student always acts on live commands, including during CORE."""

import torch

from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from .composable_joint_ppo import ComposableJointPPO


COMMAND_START = STUDENT_SCHEMA[0][1]  # the 527-point scan precedes the command
COMMAND = slice(COMMAND_START, COMMAND_START + 3)


class ComposableV3PPO(ComposableJointPPO):
    checkpoint_key = "stage3_v3_version"
    checkpoint_name = "Stage 3 V3"
    gradient_interval = 50
    _probe = False

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        self.core_source = torch.empty(self.storage.actions.shape[:2], dtype=torch.int8, device=self.device)

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        # Capture the decision-time mode and source before auto-reset can overwrite them.
        # The environment supplies walking reliability and the fixed-frame trust mask.
        aux = obs_pack["v3_state"].to(self.device)
        core = aux[:, 4].bool()
        self.core_source[self.storage.step].copy_(aux[:, 3].masked_fill(~core, -1))
        weights = obs_pack["action_keep"].to(self.device) * torch.stack((~core, core), 1)
        return super().act_with_obs_pack(obs, critic_obs, dict(obs_pack, v3_state=aux, action_keep=weights))

    def _stage2_input(self, raw, ids, obs_pack):
        # index_select makes a private copy. Substitute the latched command BEFORE
        # Stage 2 RMS, preserving the true scan, joint history and executed actions.
        inputs = raw.index_select(0, ids)
        aux = obs_pack["v3_state"].index_select(0, ids)
        inputs[:, COMMAND] = torch.where(aux[:, 4:].bool(), aux[:, :3], inputs[:, COMMAND])
        return inputs

    def compute_returns(self, last_critic_obs):
        super().compute_returns(last_critic_obs)
        if self.in_critic_warmup:
            return
        # Use rollout means rather than sampled actions or an average of minibatch
        # ratios. Only one source byte per transition is needed beyond Joint storage.
        s = self.storage
        n = s.step
        valid = s.keep_weights[:n, :, 1].bool()
        error = (s.mu[:n] - s.keep_actions[:n]).square().mean(-1)
        totals = []
        for source in range(3):
            rows = self.core_source[:n] == source
            active = rows & valid
            totals.append(torch.stack((rows.sum(), active.sum(), (error * active).sum())))
        for name, (count, used, total) in zip(("natural", "near", "ref"), torch.stack(totals).tolist()):
            prefix = f"V3/bc/{name}/"
            self._metrics[prefix + "core_samples"] = count
            self._metrics[prefix + "valid_samples"] = used
            if count:
                self._metrics[prefix + "valid_fraction"] = used / count
            if used:
                self._metrics[prefix + "mse"] = total / used

    def update(self, current_learning_iteration):
        self._probe = (current_learning_iteration - self.critic_warmup_iterations) % self.gradient_interval == 0
        return super().update(current_learning_iteration)

    def compute_losses(self, minibatch):
        losses, parts, stats = super().compute_losses(minibatch)
        valid = minibatch.keep_weights[:, 1]
        if self._probe and valid.any():
            # One matched subset per probe. autograd.grad leaves .grad untouched,
            # and retain_graph preserves the ordinary single PPO backward pass.
            self._probe = False
            clipped = torch.maximum(parts["surrogate"], parts["surrogate_clipped"])
            policy = (clipped * valid).sum() / valid.sum()
            params = tuple(self.actor_critic.actor.parameters())

            def gradient(loss):
                grads = torch.autograd.grad(loss, params, retain_graph=True)
                return torch.cat([g.flatten() for g in grads])

            ppo = gradient(policy)
            bc = gradient(self.skill_keep_coef * losses["skill_keep"])
            self._metrics["V3/bc/grad_norm_ratio"] = bc.norm() / ppo.norm().clamp_min(1.e-8)
            self._metrics["V3/bc/grad_cosine"] = torch.cosine_similarity(bc, ppo, dim=0)
        return losses, parts, stats
