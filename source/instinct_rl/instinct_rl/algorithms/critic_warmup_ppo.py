"""PPO with a value-only warmup under the fixed, transferred student policy."""

import math
from collections import defaultdict

import torch

from .ppo import PPO


class CriticWarmupPPO(PPO):
    def __init__(self, actor_critic, critic_warmup_iterations=500,
                 critic_warmup_learning_rate=1e-4, **kwargs):
        if (isinstance(critic_warmup_iterations, bool)
                or not isinstance(critic_warmup_iterations, int) or critic_warmup_iterations < 0):
            raise ValueError("critic_warmup_iterations must be a non-negative integer.")
        if not math.isfinite(critic_warmup_learning_rate) or critic_warmup_learning_rate <= 0:
            raise ValueError("critic_warmup_learning_rate must be finite and positive.")
        if actor_critic.is_recurrent:
            raise ValueError("CriticWarmupPPO currently supports feed-forward policies only.")
        super().__init__(actor_critic, **kwargs)
        self.critic_warmup_iterations = critic_warmup_iterations
        self.critic_warmup_learning_rate = critic_warmup_learning_rate
        self.critic_warmup_completed = 0
        self._ppo_learning_rate = self.learning_rate
        self._original_trainability = {name: param.requires_grad for name, param in actor_critic.named_parameters()}
        critic_modules = [getattr(actor_critic, name, None) for name in ("critic", "critics", "critic_encoders")]
        self._critic_parameter_ids = {id(param) for module in critic_modules if module is not None
                                      for param in module.parameters()}
        actor_modules = [getattr(actor_critic, name, None) for name in ("actor", "encoders")]
        actor_parameter_ids = {id(param) for module in actor_modules if module is not None for param in module.parameters()}
        if not self._critic_parameter_ids or self._critic_parameter_ids & actor_parameter_ids:
            raise ValueError("Critic warmup requires a separate critic without shared actor parameters.")
        self._apply_training_phase()
        if self.in_critic_warmup:
            print(f"[Critic warmup] {critic_warmup_iterations} updates at lr={critic_warmup_learning_rate:g}; "
                  "actor, actor encoders and exploration std are frozen.")

    @property
    def in_critic_warmup(self):
        return self.critic_warmup_completed < self.critic_warmup_iterations

    def _freeze_actor_mode(self):
        # Freezing parameters alone would not freeze BatchNorm running buffers.
        for name in ("actor", "encoders"):
            module = getattr(self.actor_critic, name, None)
            if module is not None:
                module.eval()

    def _apply_training_phase(self):
        warmup = self.in_critic_warmup
        for name, param in self.actor_critic.named_parameters():
            param.requires_grad_(self._original_trainability[name] and
                                 (not warmup or id(param) in self._critic_parameter_ids))
            if not param.requires_grad:
                param.grad = None
        if warmup:
            self._freeze_actor_mode()
        else:
            for name in ("actor", "encoders"):
                module = getattr(self.actor_critic, name, None)
                if module is not None:
                    module.train(self.actor_critic.training)
        self.learning_rate = self.critic_warmup_learning_rate if warmup else self._ppo_learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def act(self, obs, critic_obs):
        if self.in_critic_warmup:
            # The runner calls actor_critic.train() before the first rollout.
            self._freeze_actor_mode()
        return super().act(obs, critic_obs)

    def update(self, current_learning_iteration):
        if not self.in_critic_warmup:
            losses, stats = super().update(current_learning_iteration)
            self._ppo_learning_rate = self.learning_rate
        else:
            self.current_learning_iteration = current_learning_iteration
            losses, stats = defaultdict(float), defaultdict(float)
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            for batch in generator:
                values = self.actor_critic.evaluate(batch.critic_obs)
                # A newly initialized value function should fit returns freely:
                # no PPO value clipping, surrogate, entropy or KL-based LR update.
                value_loss = (values - batch.returns).square().mean()
                loss = self.value_loss_coef * value_loss
                self.gradient_step(loss, stats)
                losses["value_loss"] += value_loss.detach()
                losses["total_loss"] += loss.detach()
            updates = self.num_learning_epochs * self.num_mini_batches
            losses = {name: value / updates for name, value in losses.items()}
            stats = {name: value / updates for name, value in stats.items()}
            self.storage.clear()
            self.critic_warmup_completed += 1
            if not self.in_critic_warmup:
                self._apply_training_phase()
                print(f"[Critic warmup] Finished {self.critic_warmup_completed} updates; "
                      f"normal PPO enabled at lr={self.learning_rate:g} ({self.schedule}).")
            stats["critic_warmup_active"] = torch.tensor(1., device=self.device)
        stats.setdefault("critic_warmup_active", torch.tensor(0., device=self.device))
        stats["critic_warmup_completed"] = torch.tensor(float(self.critic_warmup_completed), device=self.device)
        stats["critic_warmup_remaining"] = torch.tensor(float(max(
            0, self.critic_warmup_iterations - self.critic_warmup_completed)), device=self.device)
        return losses, stats

    def state_dict(self):
        state = super().state_dict()
        state["critic_warmup_state"] = {
            "iterations": self.critic_warmup_iterations,
            "completed": self.critic_warmup_completed,
            "learning_rate": self.critic_warmup_learning_rate,
            "ppo_learning_rate": self._ppo_learning_rate,
        }
        return state

    def load_state_dict(self, state_dict):
        state = state_dict.get("critic_warmup_state")
        if state is not None:
            iterations, completed = state["iterations"], state["completed"]
            if (type(iterations) is not int or type(completed) is not int
                    or not 0 <= completed <= iterations):
                raise ValueError("Invalid checkpoint critic warmup progress.")
            if not all(math.isfinite(state[key]) and state[key] > 0
                       for key in ("learning_rate", "ppo_learning_rate")):
                raise ValueError("Invalid checkpoint critic warmup learning rates.")
        super().load_state_dict(state_dict)
        if state is not None:
            # Resume the saved phase, even when Play/default config uses another duration.
            self.critic_warmup_iterations = state["iterations"]
            self.critic_warmup_completed = state["completed"]
            self.critic_warmup_learning_rate = state["learning_rate"]
            self._ppo_learning_rate = state["ppo_learning_rate"]
        else:
            # Existing PPO checkpoints already trained their critic. Do not unexpectedly
            # restart a warmup when resuming a run created before this feature.
            self.critic_warmup_completed = self.critic_warmup_iterations
            self._ppo_learning_rate = self.optimizer.param_groups[0]["lr"]
        self._apply_training_phase()
        if state is None:
            print("[Critic warmup] Existing PPO checkpoint has no warmup state; continuing normal PPO.")
        else:
            phase = "critic warmup" if self.in_critic_warmup else "normal PPO"
            print(f"[Critic warmup] Restored {self.critic_warmup_completed}/{self.critic_warmup_iterations} "
                  f"completed updates; {phase}, lr={self.learning_rate:g}.")
