"""Single-GPU G1 AMP. Match TienKung-Lab walk (e09a70b) on the project's PPO runner."""

import math
import warnings

import torch

from instinct_rl.amp_features import (
    DEFAULT_STYLE_COEF, DEFAULT_TASK_LERP, DISC_FRAME_DIM, G1_JOINT_ORDER, training_motion_path,
)
from instinct_rl.amp_lsgan import AmpDiscriminator, style_reward

from .ppo import PPO


class _PairReplay:
    """Store raw valid pairs across rollouts. Filter once per rollout to avoid per-step CUDA sync."""

    def __init__(self, capacity, width, device):
        self.data = torch.empty(capacity, width, device=device)
        self.size = self.cursor = 0

    def insert(self, pairs):
        capacity = len(self.data)
        pairs = pairs[-capacity:]
        count = len(pairs)
        first = min(capacity - self.cursor, count)
        self.data[self.cursor:self.cursor + first].copy_(pairs[:first])
        self.data[:count - first].copy_(pairs[first:])
        self.cursor = (self.cursor + count) % capacity
        self.size = min(self.size + count, capacity)

    def sample(self, count):
        ids = torch.randint(self.size, (count,), device=self.data.device)
        return self.data[ids]


class OmniLocoAmpPPO(PPO):
    """Joint PPO and least-squares AMP updates with a shared three-group Adam."""

    METHOD = "g1_tienkung_lsgan_v1"

    def __init__(self, *args, motion_dir, amp_dataset="mixed", discriminator_reward_coef=DEFAULT_STYLE_COEF,
                 amp_task_reward_lerp=DEFAULT_TASK_LERP, amp_discr_hidden_dims=(1024, 512, 256),
                 amp_replay_buffer_size=100_000, amp_num_preload_transitions=200_000,
                 discriminator_gradient_penalty_coef=10.0, optimizer_class_name="Adam", **kwargs):
        if not math.isfinite(discriminator_reward_coef) or discriminator_reward_coef < 0:
            raise ValueError("discriminator_reward_coef must be finite and non-negative.")
        if not 0 <= amp_task_reward_lerp <= 1:
            raise ValueError("amp_task_reward_lerp must be in [0, 1].")
        if not math.isfinite(discriminator_gradient_penalty_coef) or discriminator_gradient_penalty_coef < 0:
            raise ValueError("Invalid AMP gradient penalty coefficient.")
        if amp_replay_buffer_size < 1 or amp_num_preload_transitions < 1:
            raise ValueError("AMP replay and expert buffers must have positive capacity.")
        if discriminator_reward_coef and optimizer_class_name != "Adam":
            raise ValueError("G1 LSGAN requires a shared Adam optimizer. Use the new AMP training config.")
        super().__init__(*args, optimizer_class_name=optimizer_class_name, **kwargs)
        self.motion_dir = motion_dir
        self.amp_dataset = amp_dataset
        self.discriminator_reward_coef = discriminator_reward_coef
        self.amp_task_reward_lerp = amp_task_reward_lerp
        self.discriminator_gradient_penalty_coef = discriminator_gradient_penalty_coef
        self._hidden_dims = amp_discr_hidden_dims
        self._capacity = amp_replay_buffer_size
        self._preload = amp_num_preload_transitions
        self._commands = self._rsi = self._norm_batch = None

    def configure_action_contract(self, env):
        if hasattr(env, "unwrapped"):
            self._commands = env.unwrapped.command_manager.get_term("base_velocity")
            self._rsi = getattr(env.unwrapped, "amp_rsi", None)

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if torch.distributed.is_initialized():
            raise RuntimeError("OmniLoco AMP currently requires single-process training.")
        self._rollout_steps = num_transitions_per_env
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        if not self.discriminator_reward_coef:
            return  # PPO ablation: unscaled task reward, no motion I/O, RSI or discriminator.
        segments = obs_format.get("amp", {})
        if [(k, tuple(v)) for k, v in segments.items()] != [("state", (DISC_FRAME_DIM,)), ("command", (3,))]:
            raise ValueError("Expected the unnormalized AMP group [state(70), command(3)].")
        if num_rewards != 1 or num_actions != 29:
            raise ValueError("OmniLoco AMP expects one task reward and 29 actions.")

        from instinct_rl.amp_motion import load_amp_motions

        self.motion_dir = training_motion_path(self.motion_dir)
        self.motions = load_amp_motions(self.motion_dir, G1_JOINT_ORDER, device=self.device,
                                        training=True, amp_dataset=self.amp_dataset)
        if self._rsi is not None:
            self._rsi.motions = self.motions
        summary = {k: v for k, v in self.motions.audit.items() if k not in ("probabilities", "command_weights")}
        print(f"[AMP] Motion library: {self.motion_dir} {summary}")
        print(f"[AMP] LSGAN RSI={getattr(self._rsi, 'probability', 0)}, "
              f"style coefficient={self.discriminator_reward_coef}, task lerp={self.amp_task_reward_lerp}")
        # Data compatibility is independent of the evolving online normalizer.
        frames = self.motions.disc_pairs.reshape(-1, DISC_FRAME_DIM)
        self._motion_stats = torch.stack(torch.std_mean(frames, dim=0, unbiased=False))
        self.expert_pairs = self.motions.preload_expert(self._preload)
        self.discriminator = AmpDiscriminator(DISC_FRAME_DIM, self._hidden_dims).to(self.device)
        self.optimizer.param_groups[0]["name"] = "policy"
        self.optimizer.add_param_group(dict(params=self.discriminator.trunk.parameters(), name="amp_trunk",
                                            weight_decay=1e-3))
        self.optimizer.add_param_group(dict(params=self.discriminator.amp_linear.parameters(), name="amp_head",
                                            weight_decay=1e-1))
        self.replay = _PairReplay(self._capacity, 2 * DISC_FRAME_DIM, self.device)
        self._pairs = torch.empty(num_transitions_per_env, num_envs, 2 * DISC_FRAME_DIM, device=self.device)
        self.eligible = torch.zeros(num_transitions_per_env, num_envs, dtype=torch.bool, device=self.device)
        self._returns = torch.zeros(num_envs, 3, device=self.device)
        self._completed = torch.zeros(4, device=self.device)

    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        if self._commands is not None:
            self._commands.record_sent(obs_pack["amp"][:, DISC_FRAME_DIM:])
        if self.discriminator_reward_coef:
            # Isaac reuses its observation buffers after step.
            self._frame = obs_pack["amp"][:, :DISC_FRAME_DIM].detach().to(self.device).clone()
        return self.act(obs, critic_obs)

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        if not self.discriminator_reward_coef:
            return super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)

        following = infos["observations"]["amp"][:, :DISC_FRAME_DIM].to(self.device)
        pair = torch.cat((self._frame, following), dim=1)
        reset = dones.reshape(-1).bool()
        if "time_outs" in infos:
            reset = reset | infos["time_outs"].reshape(-1).bool().to(self.device)
        # Auto-reset has replaced terminal observations. Never score or replay
        # a cross-episode transition. Command coverage no longer gates valid pairs.
        valid = ~reset & torch.isfinite(pair).all(dim=1)
        pair = torch.where(valid[:, None], pair, 0.)
        self.eligible[self.storage.step].copy_(valid)
        self._pairs[self.storage.step].copy_(pair)
        score = self.discriminator(self.discriminator.normalize(pair))
        raw = torch.where(valid[:, None], style_reward(score), 0.)
        task = self.amp_task_reward_lerp * rewards
        weighted = (1. - self.amp_task_reward_lerp) * (self.discriminator_reward_coef * raw)
        mixed = task + weighted
        # Mix before bootstrapping. PPO's default auxiliary reward is empty.
        super().process_env_step(mixed, dones, infos, next_obs, next_critic_obs)
        infos["step"] = dict(infos.get("step", {}))
        step = infos["step"]
        step["AMP/task_reward"] = rewards.mean()
        step["AMP/task_weighted"] = task.mean()
        step["AMP/valid_fraction"] = valid.float().mean()
        step["AMP/style_raw"] = raw.mean()
        step["AMP/style_weighted"] = weighted.mean()
        step["AMP/mixed_reward"] = mixed.mean()
        self._returns.add_(torch.cat((rewards, raw, weighted), dim=1))
        self._completed[:3].add_(torch.where(reset[:, None], self._returns, 0.).sum(0))
        self._completed[3].add_(reset.sum())
        self._returns.masked_fill_(reset[:, None], 0.)

    def compute_losses(self, minibatch):
        losses, variables, stats = super().compute_losses(minibatch)
        if not self.discriminator_reward_coef or not self.replay.size:
            return losses, variables, stats
        count = len(minibatch.obs)
        policy = self.replay.sample(count)
        expert = self.expert_pairs[torch.randint(len(self.expert_pairs), (count,), device=self.device)]
        mse, gp, policy_d, expert_d, policy_norm, expert_norm = self.discriminator.losses(policy, expert)
        # PPO.update multiplies each term by its *_coef exactly once.
        losses["discriminator_loss"] = mse
        losses["discriminator_gradient_penalty"] = gp
        stats["discriminator_actor"] = policy_d.detach().mean()
        stats["discriminator_reference"] = expert_d.detach().mean()
        self._norm_batch = (policy_norm, expert_norm)
        return losses, variables, stats

    def gradient_step(self, loss, average_stats):
        # Shared Adam follows PPO's adaptive LR. Only actor/critic gradients are clipped.
        super().gradient_step(loss, average_stats)
        if self._norm_batch is not None:
            self.discriminator.update_normalizer(*self._norm_batch)
            self._norm_batch = None

    def update(self, current_learning_iteration):
        if self.discriminator_reward_coef:
            n = self.storage.step
            self.replay.insert(self._pairs[:n][self.eligible[:n]])
        losses, stats = super().update(current_learning_iteration)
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
        stats["amp_updates"] = self._completed.new_tensor(
            self.num_learning_epochs * self.num_mini_batches if self.replay.size else 0
        )
        stats["AMP/replay_size"] = self._completed.new_tensor(self.replay.size)
        if self.replay.size:
            # Report combined D loss after the joint update, never add it twice.
            losses["amp_total_loss"] = (losses["discriminator_loss"]
                                        + self.discriminator_gradient_penalty_coef
                                        * losses["discriminator_gradient_penalty"])
        return losses, stats

    def state_dict(self):
        state = super().state_dict()
        if self.discriminator_reward_coef:
            # Plain PPO Play loads any optimizer_state_dict it sees. Keep the
            # three-group training state separate so inference can load the actor.
            state["amp_optimizer_state_dict"] = state.pop("optimizer_state_dict")
            state.update(amp_method=self.METHOD, discriminator=self.discriminator.state_dict(),
                         amp_motion_stats=self._motion_stats, amp_dataset=self.amp_dataset)
        if self._commands is not None:
            state["command_curriculum"] = self._commands.curriculum_state_dict()
        return state

    def load_state_dict(self, state_dict):
        if self.discriminator_reward_coef:
            if state_dict.get("amp_method") != self.METHOD or "discriminator" not in state_dict:
                raise ValueError("LSGAN resume requires a matching G1 AMP checkpoint. Start fresh for older BCE runs.")
            if "amp_optimizer_state_dict" not in state_dict:
                raise ValueError("AMP resume requires the joint Adam optimizer state.")
            if "iter" in state_dict and not {"policy_normalizer_state_dict", "critic_normalizer_state_dict"} <= state_dict.keys():
                raise ValueError("AMP runner checkpoint is missing policy or critic normalization statistics.")
            # Older checkpoints only identify their dataset through feature statistics.
            saved_dataset = state_dict.get("amp_dataset")
            if saved_dataset is not None and saved_dataset != self.amp_dataset:
                raise ValueError(f"AMP checkpoint uses --amp_dataset {saved_dataset}, got {self.amp_dataset}. "
                                 "Use the same dataset to resume or start a new run.")
            saved = state_dict.get("amp_motion_stats")
            if saved is None or not torch.allclose(saved.to(self.device), self._motion_stats, atol=1e-5):
                raise ValueError("AMP motion statistics changed. Check --amp_dataset or start fresh without --resume.")
            self.discriminator.load_state_dict(state_dict["discriminator"])
            state_dict = dict(state_dict, optimizer_state_dict=state_dict["amp_optimizer_state_dict"])
            self.replay.size = self.replay.cursor = 0
        super().load_state_dict(state_dict)
        if self._commands is not None:
            schedule = state_dict.get("command_curriculum")
            if schedule is None:
                # Legacy v2 checkpoints did not record control steps. Only for
                # that explicit change of protocol, estimate from the run label.
                iteration = state_dict["iter"]
                warnings.warn(f"Switching legacy AMP run to the current command curriculum at iteration {iteration}. "
                              "Estimating progress from iteration and rollout length.")
                schedule = dict(self._commands.curriculum_state_dict(), steps=iteration * self._rollout_steps)
            self._commands.load_curriculum_state_dict(schedule)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
