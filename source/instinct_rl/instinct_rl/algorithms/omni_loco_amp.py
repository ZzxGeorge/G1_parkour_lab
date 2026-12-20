"""Single-GPU AMP for OmniLoco, using Wasabi's discriminator and PPO's reward path."""

import math
import warnings

import torch
import torch.nn.functional as F

from instinct_rl.amp_features import DEFAULT_STYLE_COEF, FRAME_DIM, G1_JOINT_ORDER, training_motion_path
from instinct_rl.storage.amp_storage import AmpStorage

from .ppo import PPO
from .wasabi import WasabiPPO


class OmniLocoAmpPPO(WasabiPPO):
    """Use (s_t, s_{t+1}) from the same rollout and never imitate an auto-reset."""

    def __init__(self, *args, motion_dir, discriminator_batch_size=4096, discriminator_updates=4,
                 discriminator_reward_coef=DEFAULT_STYLE_COEF, **kwargs):
        super().__init__(*args, discriminator_reward_coef=discriminator_reward_coef, **kwargs)
        if self.discriminator_loss_func != "BCEWithLogitsLoss" or self.discriminator_reward_type != "log":
            raise ValueError("OmniLoco AMP uses BCEWithLogitsLoss with log style reward.")
        if not math.isfinite(discriminator_reward_coef) or discriminator_reward_coef < 0:
            raise ValueError("discriminator_reward_coef must be finite and non-negative.")
        if discriminator_batch_size < 1 or discriminator_updates < 1:
            raise ValueError("Discriminator batch size and update count must be positive.")
        self.motion_dir = motion_dir
        self.discriminator_batch_size = discriminator_batch_size
        self.discriminator_updates = discriminator_updates
        self._commands = None
        self._rsi = None

    def configure_action_contract(self, env):
        # Existing runner hook, called before the first training reset. Offline
        # vector fixtures without an Isaac scene can also supply fixed commands.
        if hasattr(env, "unwrapped"):
            self._commands = env.unwrapped.command_manager.get_term("base_velocity")
            self._rsi = getattr(env.unwrapped, "amp_rsi", None)

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if torch.distributed.is_initialized():
            raise RuntimeError("OmniLoco AMP currently requires single-process training.")
        self._rollout_steps = num_transitions_per_env
        if not self.discriminator_reward_coef:
            # Exact PPO ablation: no motion I/O, no D initialization or sampling RNG.
            return PPO.init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        segments = obs_format.get("amp", {})
        if [(key, tuple(dim)) for key, dim in segments.items()] != [("state", (FRAME_DIM,)), ("command", (3,))]:
            raise ValueError("Expected the unnormalized AMP group [state(67), command(3)].")
        if num_rewards != 1 or num_actions != 29:
            raise ValueError("OmniLoco AMP expects one task reward and 29 actions.")

        from instinct_rl.amp_motion import load_amp_motions

        # Hydra / a saved agent YAML can override the path after config creation.
        self.motion_dir = training_motion_path(self.motion_dir)
        self.motions = load_amp_motions(self.motion_dir, G1_JOINT_ORDER, device=self.device, walkandrun_only=True)
        print(f"[AMP] Motion library: {self.motion_dir} {self.motions.audit}")
        weights = self.motions.audit["command_weights"]
        if not any(value > 0 for name, value in weights.items() if name != "run"):
            raise ValueError("AMP data has no sustained coverage inside the OmniLoco command range.")
        if self._rsi is not None:
            self._rsi.motions = self.motions
            print(f"[AMP] RSI probability={self._rsi.probability}, style coefficient={self.discriminator_reward_coef}")
        # Wasabi stores complete pairs, not individual environment observations.
        pair = {"pair": (2 * FRAME_DIM,)}
        fmt = {**obs_format, self.actor_state_key: pair, self.reference_state_key: pair}
        super().init_storage(num_envs, num_transitions_per_env, fmt, num_actions, num_rewards)
        self.eligible = torch.zeros(num_transitions_per_env, num_envs, dtype=torch.bool, device=self.device)
        # Runner's episode reward uses the unmodified environment reward. Keep
        # separate return sums so termination and timeout bootstraps stay distinct.
        self._returns = torch.zeros(num_envs, 3, device=self.device)
        self._completed = torch.zeros(4, device=self.device)

        # Freeze one transform across both classes and both times. The floors
        # prevent nearly static joints from dominating early discriminator steps.
        std, mean = torch.std_mean(self.motions.pairs.reshape(-1, FRAME_DIM), dim=0, unbiased=False)
        minimum = std.new_tensor([0.2] * 3 + [0.5] * 3 + [0.1] * 3 + [0.15] * 29 + [1.0] * 29)
        self.discriminator.register_buffer("frame_mean", mean)
        self.discriminator.register_buffer("frame_scale", torch.maximum(std, minimum))

    def _normalize_pair(self, pair):
        frames = pair.reshape(-1, 2, FRAME_DIM)
        z = (frames - self.discriminator.frame_mean) / self.discriminator.frame_scale
        return z.clamp(-5.0, 5.0).flatten(1)

    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        if self._commands is not None:
            self._commands.record_sent(obs_pack["amp"][:, FRAME_DIM:])
        if self.discriminator_reward_coef:
            # Runner supplies this group unchanged on the first and every later
            # step. Snapshot before env.step mutates simulation/command buffers.
            current = obs_pack["amp"].detach().to(self.device).clone()
            self._frame = current[:, :FRAME_DIM]
            self._coverage = self.motions.command_weights(current[:, FRAME_DIM:])
        return self.act(obs, critic_obs)

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        if not self.discriminator_reward_coef:
            return PPO.process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs)

        pack = infos["observations"]
        following = pack["amp"][:, :FRAME_DIM].to(self.device)
        pair = torch.cat((self._frame, following), dim=1)
        reset = dones.reshape(-1).bool()
        if "time_outs" in infos:
            reset = reset | infos["time_outs"].to(self.device).reshape(-1).bool()
        valid = ~reset & torch.isfinite(pair).all(dim=1)
        self._weight = torch.where(valid, self._coverage, 0.0)
        self.eligible[self.amp_storage.step].copy_(self._weight > 0)
        # Prevent an invalid pair (including NaNs) even reaching D. Filtering
        # for the optimization itself is done once per rollout, not per step.
        policy = self._normalize_pair(torch.where(valid[:, None], pair, 0.0))
        reference = self._normalize_pair(self.motions.sample(pair.shape[0]))
        infos["observations"] = {**pack, self.actor_state_key: policy, self.reference_state_key: reference}
        # Isaac reuses extras. Keep distinct per-step values for the runner.
        infos["step"] = dict(infos.get("step", {}))
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)
        infos["observations"] = pack
        step = infos["step"]
        raw = torch.where(valid[:, None], self._style, 0.0)
        weighted = step["discriminator_reward"] * self.discriminator_reward_coef
        step["AMP/task_reward"] = rewards.mean()
        step["AMP/valid_fraction"] = valid.float().mean()
        step["AMP/eligible_fraction"] = (self._weight > 0).float().mean()
        step["AMP/coverage_weight"] = self._weight.mean()
        step["AMP/style_raw"] = raw.mean()
        step["AMP/style_weighted"] = weighted.mean()
        self._returns.add_(torch.cat((rewards, raw, weighted), dim=1))
        self._completed[:3].add_(torch.where(reset[:, None], self._returns, 0.0).sum(0))
        self._completed[3].add_(reset.sum())
        self._returns.masked_fill_(reset[:, None], 0.0)

    @torch.no_grad()
    def compute_auxiliary_reward(self, obs_pack):
        if not self.discriminator_reward_coef:
            return {}
        # -log(1 - sigmoid(logit)), without cancellation or a second dt.
        # PPO.process_env_step multiplies by discriminator_reward_coef exactly once.
        self._style = F.softplus(self.discriminator(obs_pack[self.actor_state_key]))
        return {"discriminator_reward": self._style * self._weight[:, None]}

    def update(self, current_learning_iteration):
        # Wasabi's generic feed-forward generator ignores dones. Select only
        # covered, same-episode pairs, with a fixed memory budget for the GP.
        losses, stats = PPO.update(self, current_learning_iteration)
        if self._commands is not None:
            stats.update(self._commands.rollout_stats())
        if not self.discriminator_reward_coef:
            return losses, stats
        if self._rsi is not None and self._rsi.probability:
            stats.update(self._rsi.rollout_stats())
        if self._completed[3].item():
            for name, value in zip(("task", "style_raw", "style_weighted"), self._completed[:3]):
                stats[f"AMP/return_{name}"] = value / self._completed[3]
            self._completed.zero_()
        storage = self.amp_storage
        ids = self.eligible[:storage.step].flatten().nonzero(as_tuple=True)[0]
        storage.clear()
        stats["amp_updates"] = torch.tensor(0.0, device=self.device)
        if not ids.numel():
            return losses, stats
        actor = storage.actor_states.flatten(0, 1)
        expert = storage.reference_states.flatten(0, 1)
        count = min(ids.numel(), self.discriminator_batch_size)
        for _ in range(self.discriminator_updates):
            idx = ids[torch.randint(ids.numel(), (count,), device=self.device)]
            batch = AmpStorage.MiniBatch(actor[idx], expert[idx], None, None)
            terms, _, scores = self.compute_amp_losses(batch)
            loss = sum(getattr(self, name + "_coef", 1.0) * value for name, value in terms.items())
            self.wasabi_gradient_step(loss, stats)
            for name, value in {**terms, "amp_total_loss": loss}.items():
                losses[name] += value.detach() / self.discriminator_updates
            for name, value in scores.items():
                stats[name] += value.detach() / self.discriminator_updates
            stats["amp_updates"] += 1
        return losses, stats

    def state_dict(self):
        state = super().state_dict() if self.discriminator_reward_coef else PPO.state_dict(self)
        if self._commands is not None:
            state["command_curriculum"] = self._commands.curriculum_state_dict()
        return state

    def load_state_dict(self, state_dict):
        if self.discriminator_reward_coef:
            if "discriminator" not in state_dict or "discriminator_optimizer" not in state_dict:
                raise ValueError("AMP resume requires the original discriminator and its optimizer.")
            if "optimizer_state_dict" not in state_dict:
                raise ValueError("AMP resume requires the PPO optimizer state.")
            if "iter" in state_dict and not {"policy_normalizer_state_dict", "critic_normalizer_state_dict"} <= state_dict.keys():
                raise ValueError("AMP runner checkpoint is missing policy or critic normalization statistics.")
            for key in ("frame_mean", "frame_scale"):
                saved = state_dict["discriminator"][key].to(self.device)
                if not torch.allclose(saved, getattr(self.discriminator, key), atol=1e-5):
                    raise ValueError("AMP motion statistics changed. Start a fresh WalkandRun run without --resume.")
            super().load_state_dict(state_dict)
        else:
            PPO.load_state_dict(self, state_dict)
        if self._commands is not None:
            schedule = state_dict.get("command_curriculum")
            if schedule is None:
                # Legacy v2 checkpoints did not record control steps. Only for
                # that explicit change of protocol, estimate from the run label.
                iteration = state_dict["iter"]
                warnings.warn(f"Switching legacy AMP run to v3 commands at iteration {iteration}. "
                              "Estimating progress from iteration and rollout length.")
                schedule = dict(self._commands.curriculum_state_dict(), steps=iteration * self._rollout_steps)
            self._commands.load_curriculum_state_dict(schedule)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
