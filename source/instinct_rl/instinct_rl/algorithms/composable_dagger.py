"""Stage 2 action distillation. Two teacher routes, five independent loss groups."""

from collections import defaultdict
from typing import NamedTuple

import torch

from instinct_rl.composable_parkour.height_stage2 import GROUPS, GROUP_WEIGHTS, STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.utils.utils import get_subobs_size

from .heterogeneous_dagger import HeterogeneousMultiExpertDagger


def validate_student_checkpoint(state):
    """The observation order matters even for policies with identical layer sizes."""
    schema = tuple(map(tuple, state.get("student_obs_schema", ())))
    if (state.get("stage2_version") != 1 or state.get("student_obs_dim") != STUDENT_DIM
            or schema != STUDENT_SCHEMA):
        raise ValueError("Expected a Composable Stage 2 checkpoint with the 995D student schema.")
    for key in ("model_state_dict", "policy_normalizer_state_dict"):
        if key not in state:
            raise KeyError(f"Stage 2 checkpoint is missing {key}.")


class _Batch(NamedTuple):
    obs: torch.Tensor
    action_labels: torch.Tensor
    teacher_valid_mask: torch.Tensor
    sample_group: torch.Tensor


def grouped_mse(prediction, labels, valid, group, weights):
    """Average over joints, then valid rows in each group, then active group weights."""
    error = torch.where(valid[:, None], prediction - labels, 0.0)
    counts = torch.zeros_like(weights).scatter_add_(0, group, valid.to(weights.dtype))
    sums = torch.zeros_like(weights).scatter_add_(0, group, error.square().mean(-1))
    active = weights * (counts > 0)
    return (active * sums / counts.clamp_min(1)).sum() / active.sum().clamp_min(1e-8)


class GroupedHeightDagger(HeterogeneousMultiExpertDagger):
    """Share rollout shuffling, masked group means and Adam updates across height students."""

    save_completed_iterations = True

    def _batches(self):
        # Shuffle a common linear index for the four supervised fields only. tensor_split
        # retains the last rows when a short smoke rollout is not evenly divisible.
        rows = _Batch(self.storage.observations.flatten(0, 1), self.storage.action_labels.flatten(0, 1),
                      self.storage.teacher_valid_mask.flatten().bool(), self.sample_groups.flatten())
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(rows.obs.shape[0], device=self.device)
            for ids in indices.tensor_split(self.num_mini_batches):
                if ids.numel():
                    yield _Batch(*(field[ids] for field in rows))

    def compute_losses(self, minibatch):
        prediction = self.actor_critic.act_inference(minibatch.obs)
        loss = grouped_mse(prediction, minibatch.action_labels, minibatch.teacher_valid_mask,
                           minibatch.sample_group, self.group_weights)
        return {"distillation_loss": loss}, {}, {}

    def update(self, current_learning_iteration):
        stats = self._rollout_stats()
        total = self.group_weights.new_zeros(())
        gradients = defaultdict(float)
        updates = 0
        for batch in self._batches():
            # A zero gradient would still move parameters via Adam's accumulated momentum.
            if not batch.teacher_valid_mask.any():
                continue
            losses, _, _ = self.compute_losses(batch)
            loss = losses["distillation_loss"]
            self.gradient_step(loss, gradients)
            total += loss.detach()
            updates += 1
        self.storage.clear()
        self.current_learning_iteration = current_learning_iteration + 1
        mean = total / max(updates, 1)
        stats["Distill/optimizer_steps"] = total.new_tensor(updates)
        stats["grad_norm"] = gradients["grad_norm"] / updates if updates else total
        return {"distillation_loss": mean, "total_loss": mean}, stats


class ComposableHeightDagger(GroupedHeightDagger):
    """Reuse native teacher normalization, label collection and deterministic roll-in."""

    def __init__(self, actor_critic, *, student_obs_dim=STUDENT_DIM, student_obs_schema=STUDENT_SCHEMA,
                 rollout_mode="teacher_rollin", teacher_rollin_decay_iterations=2000, **kwargs):
        if student_obs_dim != STUDENT_DIM or tuple(map(tuple, student_obs_schema)) != STUDENT_SCHEMA:
            raise ValueError("Stage 2 requires the shared 995D student observation schema.")
        if kwargs.get("student_init_checkpoint") or kwargs.get("loss_weight_obs_group"):
            raise ValueError("Stage 2 starts from scratch and uses only fixed group weights.")
        super().__init__(actor_critic, student_obs_dim=student_obs_dim, student_obs_schema=student_obs_schema,
                         rollout_mode=rollout_mode, teacher_rollin_decay_iterations=teacher_rollin_decay_iterations,
                         **kwargs)
        if self.buffer_dilation_ratio != 1:
            raise ValueError("Stage 2 stores only the current rollout.")
        if {(s.route_id, s.name, s.expected_obs_dim) for s in self.specs} != {(0, "loco", 368), (1, "mirror", 448)}:
            raise ValueError("Stage 2 requires the Fusion and Mirror teachers with their native observations.")
        self.group_weights = torch.tensor(GROUP_WEIGHTS, device=self.device)
        self.sampler = None

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        self.env = env
        self.buffer = env.unwrapped.scene["motion_reference"].motion_buffers["mirror"]
        self.sampler = self.buffer.sampler

    def configure_policy_normalizer(self, normalizer, obs_format):
        if normalizer is None or any(t.normalizer is None for t in self.teacher_adapters):
            raise ValueError("The student and both teachers require independent policy normalizers.")
        super().configure_policy_normalizer(normalizer, obs_format)

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if get_subobs_size(obs_format["sample_group"]) != 1:
            raise ValueError("sample_group must contain one group id per environment.")
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        # Same [time, env] indices as RoutedActionLabelRollout. No group or route enters the MLP.
        self.sample_groups = torch.empty((num_transitions_per_env, num_envs), device=self.device, dtype=torch.long)
        # Keep the original combined RSI metrics as well as all three sources.
        self.counts = torch.zeros((3 * len(GROUPS), 16), device=self.device)

    def _route_and_valid(self, obs_pack, batch_size):
        route, valid, group = (obs_pack[k].to(self.device).reshape(batch_size)
                               for k in (self.route_obs_group, self.valid_mask_obs_group, "sample_group"))
        legal = ((group == group.long()) & (group >= 0) & (group < len(GROUPS))
                 & (route == (group > 0)) & ((valid == 0) | (valid == 1)))
        if not legal.all():
            raise ValueError("Inconsistent sample_group, teacher_route or teacher_valid_mask.")
        self.sample_groups[self.storage.step].copy_(group)
        return route.long(), valid.bool()

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        # The environment snapshots the outgoing episode before automatic resets.
        row = infos["stage2"]
        ids = self.sample_groups[self.storage.step] + len(GROUPS) * row["start_source"]
        done = dones.reshape(-1).bool()
        tr = self.transition
        valid = tr.teacher_valid_mask.reshape(-1).bool()
        mse = (tr.action_mean - tr.action_labels).square().mean(-1)
        if self.sampler is not None:
            self.sampler.record(row, done, valid, tr.teacher_rollin, mse)
        values = torch.stack((
            torch.ones_like(done), valid, tr.teacher_rollin, torch.where(valid, mse, 0.0),
            done, done & row["fall"], done & row["completed"], done & row["correct_side"],
            done & (row["lead"] == 0), done & (row["lead"] == 1), done & (row["lead"] < 0),
            row["error_vx"], row["error_vy"], row["error_wz"],
            row["episode_step"] == 1, done & row["tracking_lost"],
        ), dim=1)
        self.counts.index_add_(0, ids, values)
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)

    def _rollout_stats(self):
        # Distill tags always describe training trajectories, including teacher interventions.
        # The independent student evaluator reports physical performance without interventions.
        stats = {"Distill/rollin_probability": self.counts.new_tensor(self._teacher_rollin_prob())}
        starts = self.counts.view(3, len(GROUPS), -1)
        totals = starts.sum(0)
        by_start = (starts[0], starts[1:].sum(0))
        for i, group in enumerate(GROUPS):
            prefix = f"Distill/{group}/"
            steps, valid, rollin, mse, n, falls = totals[i, :6]
            stats[prefix + "valid_samples"] = valid
            stats[prefix + "valid_ratio"] = valid / steps.clamp_min(1)
            stats[prefix + "action_mse"] = mse / valid.clamp_min(1)
            stats[prefix + "rollin_rate"] = rollin / steps.clamp_min(1)
            stats[prefix + "fall_rate"] = falls / n.clamp_min(1)
            if i == 0:
                for axis, error in zip(("vx", "vy", "wz"), totals[i, 11:14]):
                    stats[prefix + "error_" + axis] = error / steps.clamp_min(1)
                continue
            stats[prefix + "tracking_lost_rate"] = totals[i, 15] / n.clamp_min(1)
            # Count starts on first use, not at completion (which favors shorter RSI episodes).
            for j, source in enumerate(("full", "uniform_rsi", "adaptive_rsi")):
                stats[prefix + source + "_ratio"] = starts[j, i, 14] / totals[i, 14].clamp_min(1)
                if j:
                    episodes = starts[j, i, 4]
                    stats[prefix + source + "/episodes"] = episodes.clone()
                    stats[prefix + source + "/completion"] = starts[j, i, 6] / episodes.clamp_min(1)
            for j, start in enumerate(("full", "rsi")):
                n, falls, completed, correct, left, right, unknown = by_start[j][i, 4:11]
                base = prefix + start + "/"
                stats[base + "episodes"] = n.clone()
                for key, value in (("completion", completed), ("fall_rate", falls), ("correct_side", correct),
                                   ("lead_left", left), ("lead_right", right), ("lead_unknown", unknown)):
                    stats[base + key] = value / n.clamp_min(1)
        self.counts.zero_()
        return stats

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        if self.sampler is not None:
            self.sampler.finish_rollout(self.current_learning_iteration)
            stats.update(self.sampler.metrics())
            stats["Distill/adaptive_rsi_target"] = self.counts.new_tensor(self.sampler.target_ratio)
        return losses, stats

    def adaptive_rsi_bins(self):
        return None if self.sampler is None else self.sampler.diagnostics()

    def state_dict(self):
        sampling = None
        if self.sampler is not None:
            sampling = dict(self.sampler.state_dict(), reset_count=self.buffer._reset_count)
        return dict(super().state_dict(), stage2_version=1, student_obs_dim=STUDENT_DIM,
                    adaptive_rsi=sampling,
                    student_obs_schema=STUDENT_SCHEMA, iter=self.current_learning_iteration,
                    stage2_rollin=(self.rollout_mode, self.teacher_rollin_start_prob,
                                   self.teacher_rollin_end_prob, self.teacher_rollin_decay_iterations))

    def load_state_dict(self, state_dict):
        validate_student_checkpoint(state_dict)
        if "optimizer_state_dict" not in state_dict or "iter" not in state_dict:
            raise ValueError("Stage 2 resume requires the saved optimizer and completed iteration.")
        super().load_state_dict(state_dict)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        (self.rollout_mode, self.teacher_rollin_start_prob, self.teacher_rollin_end_prob,
         self.teacher_rollin_decay_iterations) = state_dict["stage2_rollin"]
        if self.sampler is not None:
            sampling = state_dict.get("adaptive_rsi")
            self.sampler.restore(sampling, self.current_learning_iteration)
            if sampling is not None:
                self.buffer._reset_count.copy_(sampling["reset_count"])
            # Runner initialization already sampled iteration zero. Discard that
            # unused scene so the first resumed action sees the restored curriculum.
            self.env.reset()
