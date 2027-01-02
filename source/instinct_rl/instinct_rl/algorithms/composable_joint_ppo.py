"""Stage 3 joint PPO. Single student, two frozen labels and an independent Fusion prior."""

import math
from pathlib import Path

import torch

from instinct_rl.amp_features import AMP_POLICY_DIM, AMP_POLICY_TERMS, G1_JOINT_ORDER
from instinct_rl.amp_fusion.features import FEATURE_VERSION, build_window_features
from instinct_rl.amp_fusion.learner import STEP_DT, WINDOW_DIM, MotionPrior, mix_rewards
from instinct_rl.composable_parkour.joint_learner import (
    JOINT_STATE_WIDTH, SENSOR_HEIGHT, WalkingHistory, grouped_advantages, keep_losses, walking_input,
)
from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.normalizer import EmpiricalNormalization
from instinct_rl.utils.utils import get_subobs_size
from .composable_transition_ppo import ComposableTransitionPPO
from .omni_loco_amp_fusion import OmniLocoAmpFusionPPO
from .ppo import PPO


class ComposableJointPPO(ComposableTransitionPPO):
    checkpoint_key = "stage3_joint_version"
    checkpoint_name = "Stage 3 joint"
    task_weight, style_scale = .70, 4.
    switches = ("loco_amp_enabled", "walk_teacher", "walk_bc_coef", "skill_keep_coef", "group_adv_norm",
                "selection_flat_tolerance")

    def __init__(self, actor_critic, *, loco_amp_enabled=True, walk_teacher="fusion", walk_bc_coef=1.,
                 skill_keep_coef=.25, group_adv_norm=True, fusion_checkpoint=None, fusion_manifest=None, **kwargs):
        super().__init__(actor_critic, **kwargs)
        if walk_teacher not in ("fusion", "stage2", "off"):
            raise ValueError("walk_teacher must be fusion, stage2 or off.")
        if any(not math.isfinite(w) or w < 0 for w in (walk_bc_coef, skill_keep_coef)):
            raise ValueError("Joint action supervision requires nonnegative finite weights.")
        self.loco_amp_enabled, self.group_adv_norm = loco_amp_enabled, group_adv_norm
        self.walk_teacher, self.walk_bc_coef, self.skill_keep_coef = walk_teacher, walk_bc_coef, skill_keep_coef
        self.fusion_checkpoint, self.fusion_manifest = fusion_checkpoint, fusion_manifest
        self.fusion_actor = self.fusion_rms = self.prior = self.contract = None
        self.best_balanced, self.save_best_balanced = 0., False

    def _warmup_clock(self):
        self.stage.warmup_remaining(self.critic_warmup_iterations - self.critic_warmup_completed)

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        self._warmup_clock()
        if not math.isclose(env.unwrapped.step_dt, STEP_DT):
            raise ValueError("Joint training expects 50 Hz control.")

    def _task_groups(self):
        return self.stage.group.to(self.device), 3

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if num_rewards != 1 or num_actions != 29 or get_subobs_size(obs_format["joint_state"]) != JOINT_STATE_WIDTH:
            raise ValueError("Expected a scalar reward, 29 actions and the Stage 3 joint_state group.")
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        # The same fixed assignments drive GAE normalization, skill BC and replay.
        self.groups, count = self._task_groups()
        self.rows = tuple((self.groups == i).nonzero(as_tuple=True)[0] for i in range(count))
        self.totals = torch.zeros(4, device=self.device)
        if self.fusion_checkpoint:
            state = torch.load(Path(self.fusion_checkpoint).expanduser(), map_location="cpu", weights_only=True)
            if state.get("fusion_method") != OmniLocoAmpFusionPPO.METHOD:
                raise ValueError("Use a Stage 1A Fusion checkpoint for the walking prior.")
            self._load_fusion(state, resume=False)

    def _load_fusion(self, state, *, resume):
        """Only load the walking actor/RMS and independent discriminator. Never load Fusion's PPO."""
        self.contract = contract = state.get("fusion_contract")
        self.fusion_actor = self.fusion_rms = self.prior = None
        need_actor = self.walk_teacher == "fusion" and self.walk_bc_coef > 0
        if not self.loco_amp_enabled and not need_actor:
            return
        if (not contract or contract["features"] != FEATURE_VERSION or contract["dt"] != STEP_DT
                or contract["actions"] != 29 or contract["action"] != "default+1.0*action"
                or contract["joints"] != list(G1_JOINT_ORDER) or contract["policy"] != AMP_POLICY_TERMS):
            raise ValueError("Fusion and joint training have incompatible features, actions or observations.")
        if need_actor:
            network = contract["network"]
            if (network["actor_hidden_dims"] != [256, 128, 128] or network["activation"] != "elu"
                    or network["mu_activation"] is not None):
                raise ValueError("Expected the Fusion ELU actor with a linear action head.")
            if resume:
                actor = state["fusion_teacher"]["actor"]
                rms = state["fusion_teacher"]["normalizer"]
            else:
                actor = {k.removeprefix("actor."): v for k, v in state["model_state_dict"].items()
                         if k.startswith("actor.")}
                rms = state["policy_normalizer_state_dict"]
            self.fusion_actor = MlpModel(AMP_POLICY_DIM, network["actor_hidden_dims"], 29, torch.nn.ELU).model
            self.fusion_rms = EmpiricalNormalization(AMP_POLICY_DIM)
            for model, weights in ((self.fusion_actor, actor), (self.fusion_rms, rms)):
                model.load_state_dict(weights)
                model.to(self.device).eval().requires_grad_(False)
        if not self.loco_amp_enabled:
            return
        from instinct_rl.amp_fusion.data import FusionLibrary

        if contract["sampling"]["expert_sampling"] != "stratified":
            raise ValueError("Joint AMP expects stratified WalkandRun + MotionDecode sampling.")
        library = FusionLibrary(self.fusion_manifest, self.device, **contract["sampling"])
        if library.fingerprint != contract["fingerprint"]:
            raise ValueError("Fusion manifest differs from the saved discriminator's motion library.")
        self.prior = MotionPrior(library, self.device, **contract["discriminator"])
        self.prior.model.load_state_dict(state["fusion_discriminator"])
        self.prior.ready = self.prior.model.count.item() > 0
        if self.in_critic_warmup:
            self.prior.model.eval().requires_grad_(False)
        if resume or state.get("fusion_disc_optimizer") is not None:
            self.prior.optimizer.load_state_dict(state["fusion_disc_optimizer"])
        self.history = WalkingHistory(self.storage.num_envs, self.device)
        shape = self.storage.num_transitions_per_env, self.storage.num_envs
        self.raw = torch.empty(*shape, WINDOW_DIM, device=self.device)
        self.valid = torch.zeros(shape, dtype=torch.bool, device=self.device)

    def prepare_observation_pack(self, pack):
        # Runner replaces policy with a separately normalized tensor. Retain the exact
        # decision input across the warmup boundary, independent of v1 action_keep_coef.
        return dict(pack, action_keep_raw_policy=pack["policy"].to(self.device).detach())

    def _stage2_input(self, raw, ids, obs_pack):
        return raw.index_select(0, ids)

    @property
    def _skill_enabled(self):
        return bool(self.skill_keep_coef)

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        index = self.storage.step
        if self.loco_amp_enabled:
            if self.prior is None:
                raise RuntimeError("Load a Fusion prior with STAGE3A_FUSION_CHECKPOINT or resume joint PPO.")
            self.decision = obs_pack["joint_state"].to(self.device).clone()
        labels = self.storage.keep_actions[index].zero_()
        weights = self.storage.keep_weights[index].zero_()
        if not self.in_critic_warmup:
            weights.copy_(obs_pack["action_keep"])
            if self.walk_teacher == "off" or not self.walk_bc_coef:
                weights[:, 0].zero_()
            if not self._skill_enabled:
                weights[:, 1].zero_()
            raw = obs_pack["action_keep_raw_policy"]
            walk, ref = weights.bool().unbind(1)
            if self.walk_teacher == "fusion" and self.walk_bc_coef:
                ids = walk.nonzero(as_tuple=True)[0]
                height = obs_pack["joint_state"].to(self.device)[:, SENSOR_HEIGHT]
                teacher_input = walking_input(raw.index_select(0, ids), height.index_select(0, ids))
                labels.index_copy_(0, ids, self.fusion_actor(self.fusion_rms(teacher_input)))
            if self.walk_teacher == "stage2":
                ref = ref | walk
            if self._skill_enabled or self.walk_teacher == "stage2":
                ids = ref.nonzero(as_tuple=True)[0]
                inputs = self.reference_normalizer(self._stage2_input(raw, ids, obs_pack))
                labels.index_copy_(0, ids, self.reference_policy.act_inference(inputs))
        return self.act(obs, critic_obs)

    def compute_losses(self, minibatch):
        # Replace v1's full-batch action_keep. PPO.update applies each *_coef exactly once.
        losses, intermediates, stats = PPO.compute_losses(self, minibatch)
        weights = minibatch.keep_weights
        mse = keep_losses(self.actor_critic.action_mean, minibatch.keep_actions, weights)
        losses["walk_bc"], losses["skill_keep"] = mse.unbind()
        for i, (name, coef) in enumerate((("walk", self.walk_bc_coef), ("ref", self.skill_keep_coef))):
            prefix = "Transition/keep/" + name
            stats[prefix + "_mse"] = mse[i].detach()
            stats[prefix + "_fraction"] = weights[:, i].mean()
            stats[prefix + "_loss"] = mse[i].detach() * coef
        return losses, intermediates, stats

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        ended = dones.reshape(-1).bool()
        if "time_outs" in infos:
            infos["time_outs"] = infos["time_outs"].reshape(-1).bool().to(self.device)
            ended = ended | infos["time_outs"]
        task = rewards.reshape(-1, 1)
        mixed = task
        if self.loco_amp_enabled:
            following = infos["observations"]["joint_state"].to(self.device)
            frames, valid, gate = self.history.step(self.decision, following, ended)
            features = build_window_features(frames)
            valid &= torch.isfinite(features).all(1)
            features.masked_fill_(~valid[:, None], 0.)
            self.valid[self.storage.step].copy_(valid)
            self.raw[self.storage.step].copy_(features)
            if self.prior.ready:
                score = self.prior.model(features)
                # Fusion's task weight was already applied to the walking terms in the env.
                _, raw, style = mix_rewards(task, score, valid, task_weight=self.task_weight,
                                            style_scale=self.style_scale)
                style = style * gate[:, None]
                mixed = task + style
                self.totals[1].add_(raw.sum())
                self.totals[2].add_(style.sum())
        self.totals[0].add_(task.sum())
        self.totals[3].add_(mixed.sum())
        # Exactly one timeout bootstrap, after the style addition.
        super().process_env_step(mixed, ended.to(dones.dtype), infos, next_obs, next_critic_obs)

    def compute_returns(self, last_critic_obs):
        super().compute_returns(last_critic_obs)
        self._metrics.update(grouped_advantages(self.storage, self.rows, self.group_adv_norm))
        self.save_best_balanced = False
        key = "Transition/selection/"
        if key + "natural_min" in self._metrics:
            score = self._metrics[key + "natural_min"]
            gait_ok = self.stage.balanced()
            flat_ok = self._metrics[key + "flat_error"] <= self.flat_baseline + self.selection_flat_tolerance
            if gait_ok and flat_ok and score > self.best_balanced:
                self.best_balanced = score
                self.save_best_balanced = True
            self._metrics.update({key + "gait_ok": float(gait_ok), key + "best_balanced": self.best_balanced,
                                  key + "balanced_improved": float(self.save_best_balanced)})

    def update(self, current_learning_iteration):
        # The parent switches phase at the end of the last warmup update.
        warmup = self.in_critic_warmup
        n = self.storage.step
        losses, stats = super().update(current_learning_iteration)
        self._warmup_clock()
        means = self.totals / (n * self.storage.num_envs)
        self.totals.zero_()
        for name, value in zip(("task_joint", "style_raw", "amp", "final"), means.unbind(), strict=True):
            self._metrics["Transition/reward/" + name] = value
        if self.loco_amp_enabled:
            valid = self.valid[:n]
            updates = 0
            if warmup and not self.in_critic_warmup:
                # The next rollout will train D. This last warmup batch stays score-only.
                self.prior.model.train().requires_grad_(True)
            elif not warmup:
                self.prior.replay.insert(self.raw[:n][valid])
                disc_losses, disc_stats = self.prior.update()
                losses.update(disc_losses)
                self._metrics.update(disc_stats)
                if disc_losses:
                    updates = self.prior.updates
                    samples = self.prior.library.sampling_stats()
                    self._metrics.update({k: v for k, v in samples.items() if k.startswith("Fusion/source_fraction/")})
            self._metrics.update({"Fusion/disc_updates": updates, "Fusion/replay_size": self.prior.replay.size,
                                  "Fusion/rms_samples": self.prior.model.count.float(),
                                  "Fusion/valid_fraction": valid.float().mean()})
        return losses, stats

    def state_dict(self):
        state = super().state_dict()
        options = {name: getattr(self, name) for name in self.switches}
        state.update(joint_config={"env": self.stage.joint_config, "algorithm": options},
                     fusion_contract=self.contract, best_balanced=self.best_balanced)
        if self.fusion_actor is not None:
            state["fusion_teacher"] = dict(actor=self.fusion_actor.state_dict(), normalizer=self.fusion_rms.state_dict())
        if self.prior is not None:
            state["fusion_discriminator"] = self.prior.model.state_dict()
            state["fusion_disc_optimizer"] = self.prior.optimizer.state_dict()
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for name in self.switches:
            setattr(self, name, state_dict["joint_config"]["algorithm"][name])
        self.best_balanced = state_dict["best_balanced"]
        self.save_best_balanced = self.save_best_natural = False
        self._load_fusion(state_dict, resume=True)
        self.storage.clear()
        self.totals.zero_()
        self._warmup_clock()
