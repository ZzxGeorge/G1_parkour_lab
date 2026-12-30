"""Stage 5A. Train the 4A visual policy with a privileged critic and C.2's walking prior."""

import math
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.depth_stage4a import (
    DEPTH_DIM, DEPTH_SCHEMA, DEPTH_SHAPE, PROPRIO_DIM, student_metadata,
)
from instinct_rl.composable_parkour.transition_sampling import LOCO, UP
from instinct_rl.composable_parkour.v32_walk import SCENES, WalkBCCfg, walk_scene
from instinct_rl.storage import RolloutStorage
from instinct_rl.utils.utils import get_subobs_size
from .composable_joint_ppo import ComposableJointPPO
from .critic_warmup_ppo import CriticWarmupPPO
from .ppo import PPO


SEGMENTS = ("loco", "fast_turn", "approach", "up_core", "down_core", "follow", "push")


def keep_segments(command, context, cfg=None, *, split_follow=False):
    """Classify the action about to be executed, including the entry and recovery actions."""
    group, core, follow, push = context.unbind(1)
    fast = walk_scene(command, group, cfg or WalkBCCfg()) == SCENES.index("fast_turn")
    follow_id = torch.where(group == UP, 5, 6) if split_follow else 5
    skill = torch.where(core.bool(), torch.where(group == UP, 3, 4), torch.where(follow.bool(), follow_id, 2))
    return torch.where(push.bool(), 7 if split_follow else 6, torch.where(group == LOCO, fast.long(), skill))


def depth_keep_loss(mean, reference, weight):
    error = (mean - reference.detach()).square().mean(-1)
    if weight.shape != error.shape:
        raise ValueError("Stage 5A requires one scalar keep weight per decision.")
    return (weight * error).mean(), error.detach()


class DepthKeepStorage(RolloutStorage):
    """Cache the frozen output and scalar supervision for each sampled action."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_actions = torch.zeros_like(self.actions)
        self.keep_weights = self.actions.new_zeros(self.actions.shape[:2])
        self.keep_segments = torch.zeros_like(self.keep_weights, dtype=torch.long)

    def get_minibatch_from_selection(self, T_select, B_select):
        batch = super().get_minibatch_from_selection(T_select, B_select)
        return SimpleNamespace(**batch._asdict(), keep_actions=self.keep_actions[T_select, B_select],
                               keep_weights=self.keep_weights[T_select, B_select],
                               keep_segments=self.keep_segments[T_select, B_select])


class ComposableDepthStage5APPO(ComposableJointPPO):
    """Reuse joint AMP, grouped GAE, logging and critic warmup. No skill replay or teacher BC."""

    checkpoint_key = "stage5a_version"
    checkpoint_name = "Stage 5A"
    storage_class = DepthKeepStorage
    segments = SEGMENTS
    split_follow = False
    resume_override_keys = ()
    common_switches = (
        "keep_enabled", "reference_obs_mode", "group_adv_norm", "selection_flat_tolerance",
        "critic_warmup_iterations", "critic_warmup_learning_rate", "num_learning_epochs", "num_mini_batches",
        "clip_param", "gamma", "lam", "value_loss_coef", "entropy_coef", "max_grad_norm",
        "use_clipped_value_loss", "clip_min_std", "schedule", "desired_kl",
    )
    switches = common_switches + tuple("keep_" + name for name in SEGMENTS[:-1])

    def __init__(self, actor_critic, *, keep_enabled=True, reference_obs_mode="stage4a",
                 keep_loco=.25, keep_fast_turn=.15, keep_approach=.25, keep_up_core=.50,
                 keep_down_core=.50, keep_follow=.25, critic_warmup_iterations=300, **kwargs):
        super().__init__(actor_critic, critic_warmup_iterations=critic_warmup_iterations,
                         loco_amp_enabled=True, fusion_checkpoint=None, walk_teacher="off",
                         walk_bc_coef=0., skill_keep_coef=0., action_keep_coef=0., **kwargs)
        self.keep_enabled, self.reference_obs_mode = keep_enabled, reference_obs_mode
        self.keep_loco, self.keep_fast_turn, self.keep_approach = keep_loco, keep_fast_turn, keep_approach
        self.keep_up_core, self.keep_down_core, self.keep_follow = keep_up_core, keep_down_core, keep_follow
        self._configure_keep()
        self.keep_totals = torch.zeros(3, len(self.segments), device=self.device)
        self.segment_ids = torch.arange(len(self.segments), device=self.device)

    def _configure_keep(self):
        if self.reference_obs_mode not in ("stage4a", "same_as_actor"):
            raise ValueError("Stage 5A reference_obs_mode must be stage4a or same_as_actor.")
        weights = [getattr(self, "keep_" + name) for name in self.segments[:-1]]
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Stage 5A keep weights must be finite and nonnegative.")
        self.keep_table = torch.tensor([*weights, 0.], device=self.device)

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        term = env.unwrapped.action_manager.get_term("joint_pos")
        if (tuple(term._joint_names) != G1_JOINT_ORDER or not term.cfg.use_default_offset
                or term.cfg.clip is not None or not torch.all(torch.as_tensor(term._scale) == 1.)):
            raise ValueError("Stage 5A requires G1 Rev10, default joint offsets and action scale 1.0.")
        self.default_joint_pos = term._offset[0].detach().cpu()
        self.walk_cfg = getattr(getattr(self.stage, "v3", None), "walk_bc", WalkBCCfg())

    def configure_policy_normalizer(self, normalizer, obs_format):
        # Stage 3's 995D schema and two-column action_keep do not apply to the visual student.
        schema = tuple((k, math.prod(shape)) for k, shape in obs_format["policy"].items())
        if (schema != DEPTH_SCHEMA or tuple(obs_format["policy"]["depth_image"]) != DEPTH_SHAPE
                or get_subobs_size(obs_format["reference"]) != DEPTH_DIM
                or get_subobs_size(obs_format["keep_context"]) != 4 or "critic" not in obs_format):
            raise ValueError("Stage 5A expects 6612D policy and reference views, keep_context and privileged critic.")
        if normalizer is None or not torch.equal(
                normalizer._normalize_mask.cpu(), torch.arange(DEPTH_DIM) < PROPRIO_DIM):
            raise ValueError("Only the 468 command and proprioceptive inputs can be normalized.")
        self.policy_normalizer = normalizer.eval().requires_grad_(False)
        self.policy_normalizer.emp_norm.until = 0

    def _load_reference(self, state, reference):
        self.metadata = student_metadata(state)
        if (self.metadata["rms_epsilon"] != self.policy_normalizer.emp_norm.eps
                or self.metadata["action_scale"] != 1. or self.metadata["action_offset"] != "default_joint_pos"):
            raise ValueError("Stage 4A RMS or action contract differs from Stage 5A.")
        if "default_joint_pos" in self.metadata and not torch.allclose(
                self.default_joint_pos, torch.tensor(self.metadata["default_joint_pos"])):
            raise ValueError("Stage 4A default joint positions differ from the training robot.")
        mask = self.policy_normalizer._normalize_mask.cpu()
        if (not torch.equal(reference["normalizer._normalize_mask"].cpu(), mask)
                or not torch.equal(state["policy_normalizer_state_dict"]["_normalize_mask"].cpu(), mask)):
            raise ValueError("Stage 5A requires the original 468D RMS mask.")
        if not all(torch.isfinite(t).all() for t in reference.values()):
            raise ValueError("Stage 5A reference contains non-finite weights or statistics.")
        # A single raw -> mean graph. Exclude the critic and std even when the source has both.
        self.reference_policy = torch.nn.Sequential(OrderedDict(
            normalizer=deepcopy(self.policy_normalizer), encoders=deepcopy(self.actor_critic.encoders),
            actor=deepcopy(self.actor_critic.actor),
        )).eval().requires_grad_(False)
        self.reference_policy.load_state_dict(reference)

    def _load_fusion(self, state, *, resume):
        super()._load_fusion(state, resume=resume)
        if not self.prior.ready:
            raise ValueError("Stage 5A needs a trained Fusion discriminator with RMS statistics.")
        self.task_weight = self.contract.get("task_weight", .70)
        self.style_scale = self.contract.get("style_scale", 4.)
        if resume:
            replay = self.prior.replay
            data, cursor = state["fusion_replay"]["data"], state["fusion_replay"]["cursor"]
            capacity = len(replay.data)
            if (data.shape != replay.data[:len(data)].shape or not 0 <= cursor < capacity
                    or (len(data) < capacity and cursor != len(data))):
                raise ValueError("Invalid Stage 5A Fusion replay buffer or cursor.")
            replay.data[:len(data)].copy_(data)
            replay.size, replay.cursor = len(data), cursor

    def initialize_stage5a(self, path, amp_source_checkpoint):
        """Import only the 4A visual policy/RMS and the C.2 discriminator after storage is ready."""
        init_path = Path(path).expanduser().resolve()
        amp_path = Path(amp_source_checkpoint).expanduser().resolve()
        source = torch.load(init_path, map_location="cpu", weights_only=True, mmap=True)
        amp = torch.load(amp_path, map_location="cpu", weights_only=True, mmap=True)
        if ("stage5a_version" in source or "stage5a1_version" in source or amp.get("stage3_v33c2_version") != 1):
            raise ValueError(f"{self.checkpoint_name} needs --init_checkpoint from 4A and --amp_source_checkpoint from C.2.")
        reference = {k: v for k, v in source["model_state_dict"].items() if k.startswith(("actor.", "encoders."))}
        reference.update({"normalizer." + k: v for k, v in source["policy_normalizer_state_dict"].items()})
        self._load_reference(source, reference)
        self._load_fusion(amp, resume=False)
        self.actor_critic.actor.load_state_dict(self.reference_policy.actor.state_dict())
        self.actor_critic.encoders.load_state_dict(self.reference_policy.encoders.state_dict())
        self.policy_normalizer.load_state_dict(self.reference_policy.normalizer.state_dict())
        self.sources = dict(init_checkpoint=str(init_path), amp_source_checkpoint=str(amp_path))
        print(f"[{self.checkpoint_name}] 4A visual policy and reference from {init_path}, C.2 AMP from {amp_path}.")
        return str(init_path)

    def prepare_observation_pack(self, pack):
        # Called before the runner replaces policy with a normalized tensor.
        return dict(pack, reference=pack["policy"] if self.reference_obs_mode == "same_as_actor" else pack["reference"])

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        if self.prior is None:
            raise RuntimeError("Initialize Stage 5A from 4A and C.2 or resume a Stage 5A checkpoint.")
        self.decision = obs_pack["joint_state"].to(self.device).clone()
        if self.keep_enabled:
            raw = obs_pack["reference"].to(self.device)
            context = obs_pack["keep_context"].to(self.device)
            segment = keep_segments(raw[:, :3], context, self.walk_cfg, split_follow=self.split_follow)
            s, index = self.storage, self.storage.step
            s.keep_actions[index].copy_(self.reference_policy(raw))
            s.keep_segments[index].copy_(segment)
            s.keep_weights[index].copy_(self.keep_table[segment])
        return self.act(obs, critic_obs)

    @torch.no_grad()
    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        # A C.2 CORE failure wins over a simultaneous time limit, even after auto-reset.
        failed = self.stage.core_timeout.to(self.device)
        if "time_outs" in infos:
            infos["time_outs"] = infos["time_outs"].reshape(-1).bool().to(self.device) & ~failed
        ended = dones.reshape(-1).bool() | failed
        super().process_env_step(rewards, ended.to(dones.dtype), infos, next_obs, next_critic_obs)

    def compute_losses(self, minibatch):
        losses, parts, stats = PPO.compute_losses(self, minibatch)
        if self.keep_enabled:
            losses["keep"], error = depth_keep_loss(
                self.actor_critic.action_mean, minibatch.keep_actions, minibatch.keep_weights)
            masks = minibatch.keep_segments[:, None] == self.segment_ids
            errors = masks * error[:, None]
            self.keep_totals[0].add_(masks.sum(0))
            self.keep_totals[1].add_(errors.sum(0))
            self.keep_totals[2].add_((errors * minibatch.keep_weights[:, None]).mean(0))
        return losses, parts, stats

    def update(self, current_learning_iteration):
        warmup = self.in_critic_warmup
        losses, stats = super().update(current_learning_iteration)
        if self.keep_enabled:
            counts, sums, contributions = self.keep_totals
            if warmup:
                # The value-only update never evaluates a policy loss. Report rollout errors for diagnosis.
                masks = self.storage.keep_segments[..., None] == self.segment_ids
                error = (self.storage.mu - self.storage.keep_actions).square().mean(-1)
                counts = masks.sum((0, 1))
                sums = (masks * error[..., None]).sum((0, 1))
            self._keep_metrics(counts, sums, contributions, warmup)
            self.keep_totals.zero_()
        return losses, stats

    def _keep_metrics(self, counts, sums, contributions, warmup):
        samples = counts / (1 if warmup else self.num_learning_epochs)
        mse = sums / counts.clamp_min(1.)
        weighted = contributions / (self.num_learning_epochs * self.num_mini_batches)
        for i, name in enumerate(self.segments):
            prefix = f"Stage5A/keep/{name}/"
            self._metrics[prefix + "samples"] = samples[i]
            self._metrics[prefix + "mse"] = mse[i]
            self._metrics[prefix + "weighted_loss"] = weighted[i]

    def state_dict(self):
        # The runner adds both online normalizers and the completed iteration counter.
        options = {name: getattr(self, name) for name in self.switches}
        options["learning_rate"] = self._ppo_learning_rate
        replay = self.prior.replay
        # Keep only occupied windows. A view would serialize the whole backing storage.
        windows = replay.data[:replay.size].to("cpu", copy=True)
        return dict(CriticWarmupPPO.state_dict(self), **{self.checkpoint_key: 1}, stage4a=self.metadata,
                    stage5a_config=dict(env=self.stage.joint_config, algorithm=options),
                    stage5a_sources=self.sources, stage5a_reference=self.reference_policy.state_dict(),
                    transition_state=self.stage.state_dict(),
                    transition_selection=dict(best_min=self.best_min, flat_baseline=self.flat_baseline),
                    best_balanced=self.best_balanced, fusion_contract=self.contract,
                    fusion_replay=dict(data=windows, cursor=replay.cursor),
                    fusion_discriminator=self.prior.model.state_dict(),
                    fusion_disc_optimizer=self.prior.optimizer.state_dict())

    def load_state_dict(self, state_dict):
        if state_dict.get(self.checkpoint_key) != 1:
            raise ValueError(f"Resume requires a {self.checkpoint_name} checkpoint. Use --init_checkpoint for 4A.")
        for name in ("stage5a_reference", "critic_warmup_state", "optimizer_state_dict", "fusion_disc_optimizer",
                     "policy_normalizer_state_dict", "critic_normalizer_state_dict"):
            if name not in state_dict:
                raise ValueError(f"Stage 5A resume is missing {name}.")
        self._load_reference(state_dict, state_dict["stage5a_reference"])
        for name in self.switches:
            if name not in self.resume_override_keys:
                setattr(self, name, state_dict["stage5a_config"]["algorithm"][name])
        self._configure_keep()
        CriticWarmupPPO.load_state_dict(self, state_dict)
        self.policy_normalizer.load_state_dict(state_dict["policy_normalizer_state_dict"])
        self.sources = state_dict["stage5a_sources"]
        self._load_fusion(state_dict, resume=True)
        self.stage.load_state_dict(state_dict["transition_state"])
        self.stage.set_warmup(self.in_critic_warmup)
        self._warmup_clock()
        selection = state_dict["transition_selection"]
        self.best_min, self.flat_baseline = selection["best_min"], selection["flat_baseline"]
        self.best_balanced = state_dict["best_balanced"]
        self.save_best_balanced = self.save_best_natural = False
        self.storage.clear()
        self.keep_totals.zero_()
        self.totals.zero_()
        self.env.reset()
