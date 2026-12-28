"""Critic warmup + PPO with a frozen, climb-only DAgger action anchor."""

from copy import deepcopy
from types import SimpleNamespace
import math

import torch

from .critic_warmup_ppo import CriticWarmupPPO
from instinct_rl.storage.rollout_storage import RolloutStorage


class ActionKeepStorage(RolloutStorage):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_actions = torch.zeros_like(self.actions)
        self.keep_weights = torch.zeros(*self.actions.shape[:2], 2, device=self.device)

    def get_minibatch_from_selection(self, T_select, B_select):
        batch = super().get_minibatch_from_selection(T_select, B_select)
        return SimpleNamespace(**batch._asdict(), env_ids=B_select, time_ids=T_select,
                               keep_actions=self.keep_actions[T_select, B_select],
                               keep_weights=self.keep_weights[T_select, B_select])


class ActionKeepPPO(CriticWarmupPPO):
    def __init__(self, actor_critic, action_keep_coef=1.0, action_keep_late_weight=0.1,
                 action_keep_late_weight_on_resume=None, **kwargs):
        for name, value in (("action_keep_coef", action_keep_coef),
                            ("action_keep_late_weight", action_keep_late_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if action_keep_late_weight_on_resume is not None and (
                not math.isfinite(action_keep_late_weight_on_resume) or action_keep_late_weight_on_resume < 0):
            raise ValueError("action_keep_late_weight_on_resume must be None or finite and non-negative.")
        super().__init__(actor_critic, **kwargs)
        self.action_keep_coef = action_keep_coef
        self.action_keep_late_weight = action_keep_late_weight
        self.action_keep_late_weight_on_resume = action_keep_late_weight_on_resume
        self.reference_policy = None
        self.reference_normalizer = None

    def configure_policy_normalizer(self, normalizer, obs_format):
        self._normalizer_template = normalizer

    def initialize_action_reference(self):
        """Called only AFTER loading the DAgger actor and policy normalizer."""
        self.reference_policy = deepcopy(self.actor_critic).eval().requires_grad_(False)
        normalizer = self._normalizer_template
        self.reference_normalizer = deepcopy(normalizer).eval().requires_grad_(False) if normalizer is not None else None

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        old = self.storage
        self.storage = ActionKeepStorage(old.num_envs, old.num_transitions_per_env,
            old.obs_shape, old.critic_obs_shape, old.actions_shape, old.num_rewards, self.device)

    def prepare_observation_pack(self, pack):
        # Keep the SAME noisy/history observation, before the learner normalizer.
        if self.action_keep_coef > 0:
            pack = dict(pack)
            pack["action_keep_raw_policy"] = pack["policy"].to(self.device).clone()
        return pack

    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        index = self.storage.step
        self.storage.keep_actions[index].zero_()
        self.storage.keep_weights[index].zero_()
        if self.action_keep_coef > 0 and not self.in_critic_warmup:
            if self.reference_policy is None:
                raise RuntimeError("Action keeping needs a DAgger reference. Start with --init_checkpoint; "
                                   "old PPO checkpoints without a saved reference require action_keep_coef=0.")
            weights = obs_pack["action_keep"].to(self.device)
            if weights.shape != (obs.shape[0], 2):
                raise ValueError("action_keep observation must contain two stage weights per environment.")
            active = weights.sum(-1) > 0
            self.storage.keep_weights[index].copy_(weights)
            if active.any():
                with torch.no_grad():
                    raw = obs_pack["action_keep_raw_policy"][active]
                    ref_obs = self.reference_normalizer(raw) if self.reference_normalizer is not None else raw
                    self.storage.keep_actions[index, active] = self.reference_policy.act_inference(ref_obs)
        return self.act(obs, critic_obs)

    def compute_losses(self, minibatch):
        losses, intermediates, stats = super().compute_losses(minibatch)
        error = (self.actor_critic.action_mean - minibatch.keep_actions).square().mean(-1)
        early, late = minibatch.keep_weights.unbind(-1)
        # Mean over the full batch: loco samples contribute exactly zero.
        losses["action_keep"] = (error * (early + self.action_keep_late_weight * late)).mean()
        for name, weight in (("early", early), ("late", late)):
            stats[f"action_keep_{name}_mse"] = (error.detach() * weight).sum() / weight.sum().clamp_min(1)
            stats[f"action_keep_{name}_fraction"] = weight.mean()
        return losses, intermediates, stats

    def state_dict(self):
        state = super().state_dict()
        if self.reference_policy is not None:
            state["action_keep_reference"] = {
                "policy": self.reference_policy.state_dict(),
                "normalizer": self.reference_normalizer.state_dict() if self.reference_normalizer is not None else None,
                "coef": self.action_keep_coef, "late_weight": self.action_keep_late_weight,
            }
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        state = state_dict.get("action_keep_reference")
        if state is not None:
            self.initialize_action_reference()
            self.reference_policy.load_state_dict(state["policy"])
            if (state["normalizer"] is None) != (self.reference_normalizer is None):
                raise ValueError("Reference normalizer configuration differs from checkpoint.")
            if self.reference_normalizer is not None:
                self.reference_normalizer.load_state_dict(state["normalizer"])
            self.action_keep_coef = state["coef"]
            self.action_keep_late_weight = state["late_weight"]
            if self.action_keep_late_weight_on_resume is not None:
                self.action_keep_late_weight = self.action_keep_late_weight_on_resume
                print(f"[Action keep] Resume late weight: checkpoint={state['late_weight']:g}, "
                      f"configured override={self.action_keep_late_weight:g}; frozen reference restored unchanged.")
