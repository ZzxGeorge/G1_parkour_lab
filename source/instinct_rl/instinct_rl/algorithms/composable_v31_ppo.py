"""Stage 3 V3.1. Online direction-specific BC and a frozen warmup demonstration pool."""

import torch

from instinct_rl.composable_parkour.joint_learner import keep_losses
from instinct_rl.composable_parkour.transition_sampling import UP, DOWN, REF
from instinct_rl.composable_parkour.v31_replay import SuccessfulMotionReplay
from .composable_joint_ppo import ComposableJointPPO
from .composable_v3_ppo import ComposableV3PPO


class ComposableV31PPO(ComposableV3PPO):
    checkpoint_key = "stage3_v31_version"
    checkpoint_name = "Stage 3 V3.1"
    switches = ComposableV3PPO.switches + (
        "split_skill_bc", "up_bc_coef", "down_bc_coef", "replay_enabled", "replay_capacity",
        "replay_batch_size", "replay_coef", "replay_collect_during_warmup",
    )

    def __init__(self, actor_critic, *, split_skill_bc=True, up_bc_coef=.5, down_bc_coef=.25,
                 replay_enabled=True, replay_capacity=16384, replay_batch_size=256, replay_coef=.25,
                 replay_collect_during_warmup=True, **kwargs):
        super().__init__(actor_critic, **kwargs)
        self.split_skill_bc = split_skill_bc
        self.up_bc_coef, self.down_bc_coef = up_bc_coef, down_bc_coef
        self.replay_enabled, self.replay_coef = replay_enabled, replay_coef
        self.replay_capacity, self.replay_batch_size = replay_capacity, replay_batch_size
        self.replay_collect_during_warmup = replay_collect_during_warmup
        self.replay = None

    @property
    def _skill_enabled(self):
        if self.split_skill_bc:
            return bool(self.up_bc_coef or self.down_bc_coef)
        return super()._skill_enabled

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        self.groups = self.stage.group.to(self.device)
        self.bc_info = self.storage.actions.new_empty((*self.core_source.shape, 4))
        if self.replay_enabled:
            self._make_replay()

    def _make_replay(self):
        ids = self.rows[UP]
        duration = self.stage.core_duration.to(self.device)
        steps = int(duration[ids].max()) if len(ids) else 1
        collect = self.in_critic_warmup and self.replay_collect_during_warmup
        self.replay = SuccessfulMotionReplay(self.replay_capacity, ids, steps, frozen=not collect)

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        stage = self.stage
        ticks = stage.core_ticks.to(self.device)
        # Snapshot before physics/reset. The trust flag is observable even in value-only warmup.
        row = self.bc_info[self.storage.step]
        row[:, 0].copy_(ticks)
        row[:, 1].copy_(stage.root_error)
        row[:, 2].copy_(stage.joint_rmse)
        row[:, 3].copy_(obs_pack["action_keep"][:, 1])
        if self.replay is not None and not self.replay.frozen:
            aux = obs_pack["v3_state"].to(self.device)
            collect = ((self.groups == UP) & (aux[:, 3] == REF) & aux[:, 4].bool()
                       & (ticks < stage.core_duration.to(self.device)))
            ids = collect.nonzero(as_tuple=True)[0]
            if len(ids):
                raw = obs_pack["action_keep_raw_policy"]
                # No online trust filter here. Only the teacher copy gets the entry command.
                inputs = self._stage2_input(raw, ids, {"v3_state": aux})
                labels = self.reference_policy.act_inference(self.reference_normalizer(inputs))
                self.replay.append(ids, raw.index_select(0, ids), labels, ticks[ids])
        return super().act_with_obs_pack(obs, critic_obs, obs_pack)

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        failed = self.stage.core_timeout.to(self.device)
        ended = dones.reshape(-1).bool() | failed
        if "time_outs" in infos:
            # A simultaneous simulator time limit must not bootstrap a real CORE failure.
            infos["time_outs"] = infos["time_outs"].reshape(-1).bool().to(self.device) & ~failed
            ended |= infos["time_outs"]
        if self.replay is not None and not self.replay.frozen:
            self.replay.finish(self.stage.just_recovered.to(self.device), ended)
        super().process_env_step(rewards, ended.to(dones.dtype), infos, next_obs, next_critic_obs)

    @torch.no_grad()
    def compute_returns(self, last_critic_obs):
        super().compute_returns(last_critic_obs)
        n = self.storage.step
        ticks, root, joints, trusted = self.bc_info[:n].unbind(-1)
        active = self.core_source[:n] >= 0
        before_end = ticks < self.stage.core_duration.to(self.device)
        for name, group in (("up", UP), ("down", DOWN)):
            prefix = "V31/bc/" + name + "/"
            core = active & (self.groups == group)
            valid = core & trusted.bool()
            count = valid.sum()
            self._metrics[prefix + "valid_samples"] = count
            self._metrics[prefix + "valid_fraction"] = count / core.sum().clamp_min(1)
            # Distances include untrusted states, but no targets past the reference.
            mask = core & before_end
            denom = mask.sum().clamp_min(1)
            self._metrics[prefix + "root_error"] = root.masked_fill(~mask, 0.).sum() / denom
            self._metrics[prefix + "joint_rmse"] = joints.masked_fill(~mask, 0.).sum() / denom
            if group == UP:
                for phase, window in (("early", ticks < 25), ("middle", (ticks >= 25) & (ticks < 75)),
                                      ("late", ticks >= 75)):
                    self._metrics[prefix + phase + "_valid_fraction"] = (
                        (valid & window).sum() / (core & window).sum().clamp_min(1)
                    )

    def _replay_batch(self):
        raw, labels, _ = self.replay.sample(self.replay_batch_size)
        return raw, labels

    def compute_losses(self, minibatch):
        # Start from Joint's PPO and walking loss. Replace the V3 gradient probe below.
        losses, parts, stats = ComposableJointPPO.compute_losses(self, minibatch)
        groups = self.groups[minibatch.env_ids]
        valid = minibatch.keep_weights[:, 1]
        mask = valid[:, None] * torch.stack((groups == UP, groups == DOWN), 1)
        mse = keep_losses(self.actor_critic.action_mean, minibatch.keep_actions, mask)
        if self.split_skill_bc:
            del losses["skill_keep"]
            # PPO.update multiplies each raw loss by its own *_coef exactly once.
            losses["up_bc"], losses["down_bc"] = mse.unbind()
            weighted = torch.stack((mse[0] * self.up_bc_coef, mse[1] * self.down_bc_coef))
        else:
            weighted = mse * self.skill_keep_coef * mask.sum(0) / valid.sum().clamp_min(1)
        stats["Transition/keep/ref_loss"] = weighted.detach().sum()
        for i, name in enumerate(("up", "down")):
            stats[f"V31/bc/{name}/mse"] = mse[i].detach()
            stats[f"V31/bc/{name}/weighted_loss"] = weighted[i].detach()

        if self.replay is not None and self.replay.size and self.replay_coef:
            raw, labels = self._replay_batch()
            # Frozen student RMS once. act_inference uses the actor MLP directly,
            # preserving gradients and the distribution of the current PPO batch.
            prediction = self.actor_critic.act_inference(self._normalizer_template(raw))
            losses["replay"] = (prediction - labels).square().mean()
        if self._probe:
            self._probe = False
            self._probe_gradients(parts, mask, weighted, losses.get("replay"))
        return losses, parts, stats

    def _probe_gradients(self, parts, mask, weighted, replay):
        # One minibatch every 50 updates. autograd.grad never populates parameter.grad.
        params = tuple(self.actor_critic.actor.parameters())
        clipped = torch.maximum(parts["surrogate"], parts["surrogate_clipped"])

        def gradient(loss):
            return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)])

        def compare(prefix, auxiliary, policy):
            bc, ppo = gradient(auxiliary), gradient(policy)
            self._metrics[prefix + "/grad_norm_ratio"] = bc.norm() / ppo.norm().clamp_min(1.e-8)
            self._metrics[prefix + "/grad_cosine"] = torch.cosine_similarity(bc, ppo, dim=0)

        for prefix, subset, loss in (("V3/bc", mask.sum(1), weighted.sum()),
                                     ("V31/bc/up", mask[:, 0], weighted[0]),
                                     ("V31/bc/down", mask[:, 1], weighted[1])):
            if subset.any():
                compare(prefix, loss, (clipped * subset).sum() / subset.sum())
        if replay is not None:
            # Replay has no matching on-policy transitions. Compare against full PPO.
            compare("V31/replay", self.replay_coef * replay, clipped.mean())

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        if self.replay is not None:
            if not self.in_critic_warmup and not self.replay.frozen:
                self.replay.freeze()
            self._metrics.update(self.replay.metrics())
            self._metrics["V31/replay/replay_mse"] = losses.get("replay", 0.)
            self._metrics["V31/replay/replay_weighted_loss"] = self.replay_coef * losses.get("replay", 0.)
        for key in tuple(stats):
            if key.startswith("V31/"):
                self._metrics[key] = stats.pop(key)
        if self.split_skill_bc and "Transition/keep/ref_mse" in self._metrics:
            self._metrics["Loss/skill_keep"] = self._metrics["Transition/keep/ref_mse"]
        return losses, stats

    def state_dict(self):
        state = super().state_dict()
        if self.replay is not None:
            state["successful_motion_replay"] = self.replay.state_dict()
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.replay_enabled:
            if self.replay is None or len(self.replay.data) != self.replay_capacity:
                self._make_replay()
            self.replay.load_state_dict(state_dict["successful_motion_replay"])
        else:
            self.replay = None
