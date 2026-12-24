"""Stage 3A training lifecycle around the existing action anchor and critic warmup."""

import math

import torch

from instinct_rl.amp_fusion.metrics import RolloutLog
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.utils.utils import get_subobs_size
from .action_keep_ppo import ActionKeepPPO
from .composable_dagger import validate_student_checkpoint


class ComposableTransitionPPO(ActionKeepPPO):
    save_completed_iterations = True
    student_schema_validator = staticmethod(validate_student_checkpoint)
    checkpoint_key = "stage3a_version"
    checkpoint_name = "Stage 3A"

    def __init__(self, actor_critic, selection_flat_tolerance=.10, **kwargs):
        super().__init__(actor_critic, **kwargs)
        self.rollout_log = RolloutLog()  # Single reward, one device-to-host log copy per rollout.
        self.selection_flat_tolerance = selection_flat_tolerance
        self.flat_baseline = None
        self.best_min = 0.
        self.save_best_natural = False
        self._metrics = {}

    def configure_action_contract(self, env):
        self.env = env
        self.stage = env.unwrapped.transition
        self.stage.set_warmup(self.in_critic_warmup)

    def configure_policy_normalizer(self, normalizer, obs_format):
        schema = tuple((name, math.prod(shape)) for name, shape in obs_format["policy"].items())
        if normalizer is None or schema != STUDENT_SCHEMA or get_subobs_size(obs_format["action_keep"]) != 2:
            raise ValueError("Expected the Stage 2 policy input and RMS plus separate walk/ref keep weights.")
        super().configure_policy_normalizer(normalizer, obs_format)

    def compute_returns(self, last_critic_obs):
        super().compute_returns(last_critic_obs)
        # Finish this rollout before update() can switch out of value-only warmup.
        self._metrics = dict(self.stage.metrics())
        # Compare rollout-time predictions to unnormalized GAE targets before fitting.
        # Pool all steps and environments. Constant targets have no variance to explain.
        returns = self.storage.returns
        variance = returns.var(unbiased=False)
        residual = (returns - self.storage.values).var(unbiased=False)
        self._metrics["Critic/explained_variance"] = torch.where(
            variance > 1.e-8, 1. - residual / variance.clamp_min(1.e-8), 0.)
        self.save_best_natural = False
        if self.in_critic_warmup:
            return
        window = self.stage.selection()
        if window is None:
            return
        up, down, flat_error = map(float, window)
        if self.flat_baseline is None:
            self.flat_baseline = flat_error
        score = min(up, down)
        if score > self.best_min and flat_error <= self.flat_baseline + self.selection_flat_tolerance:
            self.best_min = score
            self.save_best_natural = True
        self._metrics.update({
            "Transition/selection/natural_min": score,
            "Transition/selection/best_min": self.best_min,
            "Transition/selection/flat_baseline": self.flat_baseline,
            "Transition/selection/flat_error": flat_error,
            "Transition/selection/improved": float(self.save_best_natural),
        })

    def compute_losses(self, minibatch):
        losses, intermediates, stats = super().compute_losses(minibatch)
        # Report each column's contribution to the full-batch mean. PPO itself
        # applies action_keep_coef once to the combined loss, as in ActionKeepPPO.
        for column, name, weight in (("early", "walk", 1.), ("late", "ref", self.action_keep_late_weight)):
            mse = stats.pop(f"action_keep_{column}_mse")
            fraction = stats.pop(f"action_keep_{column}_fraction")
            stats[f"Transition/keep/{name}_mse"] = mse
            stats[f"Transition/keep/{name}_fraction"] = fraction
            stats[f"Transition/keep/{name}_loss"] = mse * fraction * weight
        return losses, intermediates, stats

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        # Expose the actual optimization loss alongside EV, retaining the shared Loss/value_loss.
        self._metrics["Critic/value_loss"] = losses["value_loss"]
        self.stage.set_warmup(self.in_critic_warmup)
        for key in tuple(stats):
            if key.startswith("Transition/"):
                self._metrics[key] = stats.pop(key)
        return losses, stats

    def transition_metrics(self):
        """Leave episode summaries on CPU and copy device-side diagnostics as one batch."""
        result, device_values = {}, {}
        for tag, value in self._metrics.items():
            if isinstance(value, torch.Tensor) and value.is_cuda:
                device_values[tag] = value.reshape(())
            else:
                result[tag] = float(value)
        if device_values:
            values = torch.stack(list(device_values.values())).detach().cpu().tolist()
            result.update(zip(device_values, values, strict=True))
        return result

    def state_dict(self):
        state = super().state_dict()
        state[self.checkpoint_key] = 1
        return dict(state, student_obs_dim=STUDENT_DIM,
                    student_obs_schema=STUDENT_SCHEMA, transition_state=self.stage.state_dict(),
                    transition_selection=dict(best_min=self.best_min, flat_baseline=self.flat_baseline))

    def load_state_dict(self, state_dict):
        if (state_dict.get(self.checkpoint_key) != 1 or state_dict.get("student_obs_dim") != STUDENT_DIM
                or tuple(map(tuple, state_dict.get("student_obs_schema", ()))) != STUDENT_SCHEMA):
            raise ValueError(f"Resume needs a {self.checkpoint_name} PPO checkpoint. "
                             "Use --init_checkpoint for a Stage 2 student.")
        for field in ("action_keep_reference", "critic_warmup_state", "optimizer_state_dict",
                      "policy_normalizer_state_dict", "critic_normalizer_state_dict"):
            if field not in state_dict:
                raise ValueError(f"{self.checkpoint_name} resume is missing {field}.")
        keep_disabled = self.action_keep_coef == 0.
        super().load_state_dict(state_dict)
        if keep_disabled:
            self.action_keep_coef = 0.
        selection = state_dict["transition_selection"]
        self.best_min, self.flat_baseline = selection["best_min"], selection["flat_baseline"]
        self.stage.load_state_dict(state_dict["transition_state"])
        self.stage.set_warmup(self.in_critic_warmup)
        # Runner's initial episodes were sampled before the saved levels were loaded.
        self.env.reset()
