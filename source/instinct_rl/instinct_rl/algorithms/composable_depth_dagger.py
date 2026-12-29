"""One C.2 teacher labels every state. Groups and phases are diagnostics only."""

import math

import torch
import torch.nn.functional as F

from instinct_rl.amp_fusion.metrics import RolloutLog
from instinct_rl.composable_parkour.depth_stage4a import (
    DEPTH_DIM, DEPTH_SCHEMA, DEPTH_SHAPE, PROPRIO_DIM, FrozenC2, deployment_metadata, student_metadata,
)
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from .heterogeneous_dagger import HeterogeneousMultiExpertDagger


class ComposableDepthDagger(HeterogeneousMultiExpertDagger):
    save_completed_iterations = True
    _make_teacher = FrozenC2

    def __init__(self, actor_critic, *, camera_metadata, **kwargs):
        super().__init__(actor_critic, **kwargs)
        if (self.student_obs_dim != DEPTH_DIM or tuple(map(tuple, self.student_obs_schema)) != DEPTH_SCHEMA
                or len(self.specs) != 1 or self.specs[0].obs_group != "teacher"
                or self.loss_weight_obs_group is not None or self.buffer_dilation_ratio != 1.):
            raise ValueError("Stage 4A expects the 6612D student and a single unweighted C.2 teacher.")
        self.metadata = deployment_metadata(camera_metadata)
        self.rollout_log = RolloutLog()
        self._checked_shared_inputs = False

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        offsets = env.unwrapped.action_manager.get_term("joint_pos")._offset
        self.metadata["default_joint_pos"] = offsets[0].detach().cpu().tolist()

    def prepare_observation_pack(self, obs_pack):
        # Compare once after an executed action, before either policy applies its own RMS.
        if not self._checked_shared_inputs and self.storage.step == 1:
            if not torch.equal(obs_pack["policy"][:, :PROPRIO_DIM], obs_pack["teacher"][:, -PROPRIO_DIM:]):
                raise RuntimeError("Stage 4A teacher/student command or proprioceptive history differs.")
            self._checked_shared_inputs = True
        return obs_pack

    def configure_policy_normalizer(self, normalizer, obs_format):
        super().configure_policy_normalizer(normalizer, obs_format)
        if normalizer is None or not torch.equal(
            normalizer._normalize_mask, torch.arange(DEPTH_DIM, device=self.device) < PROPRIO_DIM
        ):
            raise ValueError("Only the 468 command and proprioceptive inputs can be normalized.")

    def _validate_route_format(self, obs_format):
        # No scene-side routing inputs. The shared rollout storage uses one constant route.
        teacher = tuple((k, math.prod(shape)) for k, shape in obs_format["teacher"].items())
        if teacher != STUDENT_SCHEMA or tuple(obs_format["policy"]["depth_image"]) != DEPTH_SHAPE:
            raise ValueError("Expected native C.2 terms and a 4 x 32 x 48 student depth history.")

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        self.route = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.valid = torch.ones_like(self.route, dtype=torch.bool)
        self.totals = torch.zeros(3, 11, device=self.device)
        self.phases = torch.zeros(3 * 4, 2, device=self.device)

    def _label_actions(self, obs_pack, student_action):
        # Keep labeling even after the roll-in probability has reached zero.
        return self.teacher_adapters[0].act(obs_pack["teacher"].to(self.device)), self.route, self.valid

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        row = infos["stage4a"]
        tr = self.transition
        mse = (tr.action_mean - tr.action_labels).square().mean(-1)
        done = dones.reshape(-1).bool()
        cross = done & row["requires_cross"]
        step = torch.ones_like(mse)
        self.totals.index_add_(0, row["group"], torch.stack((
            step, mse, tr.teacher_rollin, done, done & row["fall"], cross, cross & row["recovered"],
            cross & row["success"], row["age_ms"], row["distinct_frames"],
            (tr.observations[:, -1536:] >= 1.).float().mean(1),
        ), dim=1))
        self.phases.index_add_(0, row["group"] * 4 + row["phase"], torch.stack((step, mse), dim=1))
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)

    def compute_losses(self, minibatch):
        prediction = self.actor_critic.act_inference(minibatch.obs)
        return {"distillation_loss": F.mse_loss(prediction, minibatch.action_labels)}, {}, {}

    def update(self, current_learning_iteration):
        probability = self._teacher_rollin_prob()
        losses, stats = super().update(current_learning_iteration)
        total = self.totals.sum(0)
        stats.update({
            "Distill/rollin_probability": total.new_tensor(probability),
            "Distill/rollin_rate": total[2] / total[0],
            "Distill/depth_age_ms": total[8] / total[0],
            "Distill/distinct_frames": total[9] / total[0],
            "Distill/far_pixel_fraction": total[10] / total[0],
        })
        if total.is_cuda:
            stats["Distill/peak_allocated_GiB"] = total.new_tensor(torch.cuda.max_memory_allocated(self.device)/2**30)
        for i, group in enumerate(("loco", "up", "down")):
            prefix = f"Distill/{group}/"
            steps, error, take, done, fall, cross, recovered, success = self.totals[i, :8]
            stats[prefix + "action_mse"] = error / steps.clamp_min(1)
            stats[prefix + "rollin_rate"] = take / steps.clamp_min(1)
            stats[prefix + "fall_rate"] = fall / done.clamp_min(1)
            if i:
                stats[prefix + "training_cross_episodes"] = cross.clone()
                stats[prefix + "training_recovery_rate"] = recovered / cross.clamp_min(1)
                stats[prefix + "training_success_rate"] = success / cross.clamp_min(1)
                for j, phase in enumerate(("approach", "core", "post"), start=1):
                    count, error = self.phases[4 * i + j]
                    stats[prefix + phase + "_samples"] = count.clone()
                    stats[prefix + phase + "_mse"] = error / count.clamp_min(1)
        self.totals.zero_()
        self.phases.zero_()
        return losses, stats

    def state_dict(self):
        return dict(super().state_dict(), iter=self.current_learning_iteration, stage4a=self.metadata,
                    stage4a_teacher=self.teacher_adapters[0].source,
                    stage4a_rollin=(self.rollout_mode, self.teacher_rollin_start_prob,
                                    self.teacher_rollin_end_prob, self.teacher_rollin_decay_iterations))

    def load_state_dict(self, state_dict):
        saved = student_metadata(state_dict)
        if (saved["depth_taps"] != self.metadata["depth_taps"] or
                state_dict["stage4a_teacher"]["actor_rms_sha256"] != self.teacher_adapters[0].source["actor_rms_sha256"]):
            raise ValueError("Stage 4A resume needs the same depth taps and frozen C.2 Actor/RMS.")
        if "optimizer_state_dict" not in state_dict or "policy_normalizer_state_dict" not in state_dict:
            raise ValueError("Resume from a full Stage 4A training checkpoint.")
        super().load_state_dict(state_dict)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        (self.rollout_mode, self.teacher_rollin_start_prob, self.teacher_rollin_end_prob,
         self.teacher_rollin_decay_iterations) = state_dict["stage4a_rollin"]
