"""G1 Fusion. PPO owns the actor and critic, a separate Adam owns the motion prior."""

import math

import torch

from instinct_rl.amp_features import AMP_POLICY_TERMS, G1_JOINT_ORDER
from instinct_rl.amp_fusion.learner import STEP_DT, WINDOW_DIM, MotionPrior, WindowHistory, mix_rewards
from instinct_rl.amp_fusion.metrics import DirectionMetrics, RolloutLog
from .ppo import PPO


class OmniLocoAmpFusionPPO(PPO):
    METHOD = "g1_amp_fusion_v1"
    save_completed_iterations = True
    RETURN_COMPONENTS = ("task", "style_raw", "style_weighted", "mixed")

    @staticmethod
    def compact_log_stats(stats):
        """Match the original AMP command report and summarize Fusion-specific diagnostics."""
        keep = {
            "grad_norm", "Fusion/D_expert", "Fusion/D_policy", "Fusion/D_grad_norm",
            "Fusion/disc_updates", "Fusion/replay_size", "Fusion/warmup_rollout",
            "RSI/reset_count", "RSI/requested", "RSI/hits", "RSI/hit_fraction",
            "RSI/hits/backward", "RSI/hits/side_left", "RSI/hits/side_right",
            "Sequence/starts", "Sequence/complete", "Sequence/step_fraction", "Sequence/interrupted_fraction",
        }
        prefixes = ("Commands/", "Fusion/return_", "Fusion/source_fraction/", "StepTune/")
        return {key: value for key, value in stats.items() if key in keep or key.startswith(prefixes)}

    def __init__(self, *args, fusion_manifest, expert_sampling, beta, bucket_probs, task_weight, style_scale,
                 disc_hidden_dims, disc_learning_rate, disc_updates, disc_batch_size, disc_gp, disc_grad_clip,
                 replay_capacity, **kwargs):
        if not fusion_manifest:
            raise ValueError("Set G1_FUSION_MANIFEST to a prepared WR + MD manifest.json before training.")
        if not (0.0 <= task_weight <= 1.0 and math.isfinite(style_scale) and style_scale >= 0):
            raise ValueError("Invalid Fusion task weight or style scale.")
        super().__init__(*args, **kwargs)
        self.manifest = fusion_manifest
        self.sampling = dict(expert_sampling=expert_sampling, beta=beta, bucket_probs=list(bucket_probs))
        self.disc = dict(disc_hidden_dims=list(disc_hidden_dims), disc_learning_rate=disc_learning_rate,
                         disc_updates=disc_updates, disc_batch_size=disc_batch_size, disc_gp=disc_gp,
                         disc_grad_clip=disc_grad_clip, replay_capacity=replay_capacity)
        self.task_weight, self.style_scale = task_weight, style_scale

    def configure_action_contract(self, env):
        self.env = env.unwrapped
        if not math.isclose(self.env.step_dt, STEP_DT):
            raise ValueError("Fusion requires 50 Hz actions.")
        self.commands = self.env.command_manager.get_term("base_velocity")
        self.rsi = self.env.fusion_rsi
        self.metrics = DirectionMetrics(self.env, self.task_weight)
        self.rollout_log = RolloutLog()

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if torch.distributed.is_initialized():
            raise RuntimeError("Fusion expects one process and one GPU.")
        policy = tuple((k, math.prod(v)) for k, v in obs_format["policy"].items())
        critic = tuple((k, math.prod(v)) for k, v in obs_format["critic"].items())
        raw = tuple((k, math.prod(v)) for k, v in obs_format.get("fusion_amp", {}).items())
        if (policy != AMP_POLICY_TERMS or sum(v for _, v in critic) != 99 or num_actions != 29
                or num_rewards != 1 or raw != (("state", 35), ("command", 3))):
            raise ValueError("Expected Fusion 368/99/29 with a clean 35+3 group and scalar reward.")
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        # Play uses plain PPO. Never open the manifest at module or config import.
        from instinct_rl.amp_fusion.data import FusionLibrary
        from instinct_rl.amp_fusion.features import FEATURE_VERSION, build_window_features

        self.build_features = build_window_features
        self.library = FusionLibrary(self.manifest, self.device, **self.sampling)
        self.rsi.motions = self.library
        self.prior = MotionPrior(self.library, self.device, **self.disc)
        self.history = WindowHistory(num_envs, self.device)
        shape = (num_transitions_per_env, num_envs)
        self.raw = torch.empty(*shape, WINDOW_DIM, device=self.device)
        self.valid = torch.zeros(shape, device=self.device, dtype=torch.bool)
        self._returns = self.raw.new_zeros(num_envs, len(self.RETURN_COMPONENTS))
        self._completed = self.raw.new_zeros(len(self.RETURN_COMPONENTS) + 1)
        self.contract = {
            "fingerprint": self.library.fingerprint, "features": FEATURE_VERSION,
            "joints": list(G1_JOINT_ORDER), "action": "default+1.0*action", "dt": STEP_DT,
            "policy": policy, "critic": critic, "actions": num_actions, "rollout": num_transitions_per_env,
            "network": {key: getattr(self.actor_critic, key) for key in
                        ("actor_hidden_dims", "critic_hidden_dims", "activation", "mu_activation")},
            "sampling": self.sampling, "discriminator": self.disc,
            "task_weight": self.task_weight, "style_scale": self.style_scale,
            "ppo": {key: getattr(self, key) for key in (
                "num_learning_epochs", "num_mini_batches", "gamma", "lam", "schedule", "desired_kl",
                "entropy_coef", "clip_param", "learning_rate", "max_grad_norm", "value_loss_coef",
                "use_clipped_value_loss")},
            "optimizer": type(self.optimizer).__name__,
            "min_std": torch.as_tensor(self.clip_min_std).tolist(),
            "advantage_weights": torch.as_tensor(self.advantage_mixing_weights).tolist(),
            "commands": self.commands.curriculum_state_dict()["fusion_commands"],
            "rsi_probability": self.env.cfg.rsi_probability,
            "rsi_speed_tolerances": tuple(self.env.cfg.rsi_speed_tolerances),
            "rsi_yaw_tolerances": tuple(self.env.cfg.rsi_yaw_tolerances),
            "rsi_mix_candidates": self.env.cfg.rsi_mix_candidates,
            "rewards": {
                name: {"weight": term.weight, "params": {
                    k: v for k, v in term.params.items() if isinstance(v, (str, int, float, bool, tuple, list))
                }}
                for name in self.env.reward_manager.active_terms
                for term in [getattr(self.env.cfg.rewards, name)]
            },
        }
        self.fusion_summary = {"contract": self.contract, "data": self.library.summary}
        mib = sum(t.nbytes for t in (self.raw, self.prior.replay.data, self.library.windows)) / 2**20
        print(f"[Fusion] WR + MD fingerprint={self.library.fingerprint}, expert={len(self.library.windows)}, "
              f"sampling={self.sampling['expert_sampling']}, three window buffers={mib:.1f} MiB. "
              "First rollout collects raw windows without style reward.")

    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        # The simulator reuses its observation and command buffers on step().
        self.decision = obs_pack["fusion_amp"].to(self.device).detach().clone()
        self.before = self.env.fusion_reset_generation.clone()
        self.group = self.commands.group.clone()
        self.age = self.commands.age_steps.clone()
        self.commands.record_sent(self.decision[:, 35:])
        return self.act(obs, critic_obs)

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        following = infos["observations"]["fusion_amp"][:, :35].to(self.device)
        done = dones.reshape(-1).bool()
        timeout = torch.zeros_like(done)
        if "time_outs" in infos:
            timeout = infos["time_outs"].reshape(-1).bool().to(self.device)
            infos["time_outs"] = timeout
        ended = done | timeout
        after = self.env.fusion_reset_generation
        # Discard partial returns if the scene reset between two decisions.
        self._returns.masked_fill_((self.history.generation != self.before)[:, None], 0.)
        frames, valid = self.history.step(self.decision[:, :35], following, ended, self.before, after)
        features = self.build_features(frames)
        valid &= torch.isfinite(features).all(1)
        features.masked_fill_(~valid[:, None], 0.)
        self.valid[self.storage.step].copy_(valid)
        self.raw[self.storage.step].copy_(features)
        scored = valid if self.prior.ready else torch.zeros_like(valid)
        score = self.prior.model(features) if self.prior.ready else rewards.new_zeros(len(ended), 1)
        mixed, raw, style = mix_rewards(rewards, score, scored, task_weight=self.task_weight,
                                        style_scale=self.style_scale)
        # Match WalkandRun's episode sums before PPO adds the timeout bootstrap.
        # Carry unfinished episodes across rollouts, including timed command changes.
        self._returns.add_(torch.cat((rewards.reshape(-1, 1), raw, style, mixed), dim=1))
        self._completed[:-1].add_(torch.where(ended[:, None], self._returns, 0.).sum(0))
        self._completed[-1].add_(ended.sum())
        self._returns.masked_fill_((ended | (self.before != after))[:, None], 0.)
        self.metrics.record(self.decision[:, 35:], self.group, self.age, valid, style[:, 0],
                            done & ~timeout, ended | (self.before != after))
        # The base PPO adds the timeout bootstrap once, after mixing. Runner's
        # unmodified environment return remains a task-only diagnostic.
        super().process_env_step(mixed, ended.to(dones.dtype), infos, next_obs, next_critic_obs)
        infos["step"] = dict(infos.get("step", {}))
        for name, tensor in (("task", rewards), ("task_weighted", self.task_weight * rewards),
                             ("style_raw", raw), ("style_weighted", style), ("mixed_reward", mixed),
                             ("valid_fraction", valid.float()), ("scored_fraction", scored.float())):
            infos["step"]["Fusion/" + name] = tensor.mean()

    def update(self, current_learning_iteration):
        n = self.storage.step
        valid = self.valid[:n]
        self.prior.replay.insert(self.raw[:n][valid])
        warmed = self.prior.ready
        losses, stats = super().update(current_learning_iteration)
        disc_losses, disc_stats = self.prior.update()
        losses.update(disc_losses)
        stats.update(disc_stats)
        stats.update(self.library.sampling_stats())
        stats.update(self.commands.rollout_stats())
        stats.update(self.rsi.rollout_stats())
        stats.update(self.metrics.summarize())
        if self._completed[-1].item():
            means = self._completed[:-1] / self._completed[-1]
            for name, value in zip(self.RETURN_COMPONENTS, means, strict=True):
                stats["Fusion/return_" + name] = value
            self._completed.zero_()
        stats["Fusion/valid_fraction"] = valid.float().mean()
        stats["Fusion/warmup_rollout"] = self.raw.new_tensor(float(not warmed))
        stats["Fusion/disc_updates"] = self.raw.new_tensor(self.prior.updates if disc_losses else 0)
        stats["Fusion/replay_size"] = self.raw.new_tensor(self.prior.replay.size)
        stats["Fusion/rms_samples"] = self.prior.model.count.float()
        return losses, stats

    def state_dict(self):
        state = super().state_dict()
        # PPO Play ignores these training-only keys, including both optimizers.
        state["fusion_ppo_optimizer"] = state.pop("optimizer_state_dict")
        state.update(fusion_method=self.METHOD, fusion_contract=self.contract,
                     fusion_discriminator=self.prior.model.state_dict(),
                     fusion_disc_optimizer=self.prior.optimizer.state_dict(),
                     command_curriculum=self.commands.curriculum_state_dict())
        return state

    def _report_reward_changes(self, previous):
        """Keep the live environment's rewards and record the diff in params/fusion.yaml."""
        self.fusion_summary.pop("resume_reward_changes", None)
        current = self.contract["rewards"]
        if not isinstance(previous, dict):
            print("[Fusion] No checkpoint reward table available. Using current environment rewards.")
            return
        changes = {}
        labels = []
        for name in sorted(previous.keys() | current.keys()):
            old, new = previous.get(name), current.get(name)
            if old == new:
                continue
            changes[name] = {"before": old, "after": new}
            if old is None:
                labels.append(f"+{name} ({new['weight']:g})")
            elif new is None:
                labels.append(f"-{name}")
            else:
                details = []
                if old["weight"] != new["weight"]:
                    details.append(f"{old['weight']:g} -> {new['weight']:g}")
                if old.get("params") != new.get("params"):
                    details.append("params changed")
                labels.append(f"{name} ({', '.join(details)})")
        if changes:
            self.fusion_summary["resume_reward_changes"] = changes
            print(f"[Fusion] Resuming with current environment rewards: {', '.join(labels)}")

    def load_state_dict(self, state_dict):
        if state_dict.get("fusion_method") != self.METHOD:
            raise ValueError("Fusion training requires a g1_amp_fusion_v1 checkpoint. Start fresh for other tasks.")
        required = {"fusion_ppo_optimizer", "fusion_discriminator", "fusion_disc_optimizer",
                    "fusion_contract", "command_curriculum", "model_state_dict"}
        if "iter" in state_dict:
            required.update(("policy_normalizer_state_dict", "critic_normalizer_state_dict"))
        if missing := required - state_dict.keys():
            raise ValueError(f"Incomplete Fusion training checkpoint: {sorted(missing)}")
        saved = state_dict["fusion_contract"]
        # RewardManager is already built from this run's config. Changing its
        # scalar reward does not alter PPO/D state shapes or the command clock.
        changed = [k for k in self.contract if k != "rewards" and saved.get(k) != self.contract[k]]
        if changed:
            raise ValueError(f"Fusion resume contract changed: {changed}. Start a new run.")
        if state_dict["command_curriculum"].get("fusion_commands") != self.contract["commands"]:
            raise ValueError("Fusion command curriculum does not match the saved sampling contract.")
        self.commands.load_curriculum_state_dict(state_dict["command_curriculum"])
        super().load_state_dict(dict(state_dict, optimizer_state_dict=state_dict["fusion_ppo_optimizer"]))
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        self.prior.model.load_state_dict(state_dict["fusion_discriminator"])
        self.prior.optimizer.load_state_dict(state_dict["fusion_disc_optimizer"])
        self.prior.ready = self.prior.model.count.item() > 0
        self.prior.replay.size = self.prior.replay.cursor = 0
        self.history.reset()
        self._returns.zero_()
        self._completed.zero_()
        self.storage.clear()
        self.metrics.pending.clear()
        self._report_reward_changes(saved.get("rewards"))
        print("[Fusion] Restored PPO, D, RMS and command clock. New scene, empty history and replay.")
