"""Stage 3M.1. One student, five PPO groups and the original C.2 auxiliaries."""

from pathlib import Path

import torch
from torch import nn

from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM
from instinct_rl.composable_parkour.joint_learner import GATE
from instinct_rl.composable_parkour.transition_sampling import DOWN, UP
from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.normalizer import EmpiricalNormalization
from instinct_rl.utils.utils import get_subobs_size
from .composable_v33c2_ppo import ComposableV33C2PPO


def validate_play_student(state):
    from instinct_rl.composable_parkour.stage3m1_config import validate_student

    validate_student(state, "stage3m1" if state.get("stage3m1_version") == 1 else "stage2m1")


class _FrozenHeightActor(nn.Module):
    """The old reference critic can have a different input width. Only restore the actor."""

    def __init__(self):
        super().__init__()
        self.actor = MlpModel(STUDENT_DIM, [256, 128, 128], 29, nn.ELU).model
        self.eval().requires_grad_(False)

    def load_actor(self, state):
        self.load_state_dict({key: tensor for key, tensor in state.items() if key.startswith("actor.")})

    def act_inference(self, obs):
        return self.actor(obs)


class ComposableStage3M1PPO(ComposableV33C2PPO):
    checkpoint_key = "stage3m1_version"
    checkpoint_name = "Stage 3M.1"
    group_names = "LOCO/58UP/58DOWN/35UP/35DOWN"
    source_fields = ("stage3m1_sources",)
    ppo_options = ("num_learning_epochs", "num_mini_batches", "clip_param", "gamma", "lam",
                   "max_grad_norm", "value_loss_coef", "entropy_coef", "use_clipped_value_loss",
                   "schedule", "desired_kl", "clip_min_std", "critic_warmup_iterations",
                   "critic_warmup_learning_rate")

    def __init__(self, actor_critic, *, c2_checkpoint=None, training_settings=None, **kwargs):
        kwargs.update(fusion_checkpoint=None, replay_collect_during_warmup=False, group_adv_norm=True)
        super().__init__(actor_critic, **kwargs)
        if self.walk_teacher != "fusion" or not self.replay_enabled or not self.split_skill_bc:
            raise ValueError("Stage 3M.1 requires Fusion walking labels, split Climb58 BC and frozen UP replay.")
        self.c2_checkpoint = c2_checkpoint
        self.training_settings = training_settings or {}
        self._initial_student = None
        self.initial_action_delta = None

    @staticmethod
    def student_schema_validator(state):
        from instinct_rl.composable_parkour.stage3m1_config import validate_student

        validate_student(state, "stage2m1")

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        term = env.unwrapped.action_manager.get_term("joint_pos")
        if (tuple(term._joint_names) != G1_JOINT_ORDER or not term.cfg.use_default_offset
                or term.cfg.clip is not None or not torch.all(torch.as_tensor(term._scale) == 1.)):
            raise ValueError("Stage 3M.1 requires the G1 joint order and default + 1.0 × action.")

    def configure_policy_normalizer(self, normalizer, obs_format):
        super().configure_policy_normalizer(normalizer, obs_format)
        normalizer.eval().requires_grad_(False)
        normalizer.until = 0
        if get_subobs_size(obs_format["walk_bc_scale"]) != 1:
            raise ValueError("Expected one decision-time Walk BC multiplier per row.")

    def _task_groups(self):
        groups = self.stage.task_group.to(self.device)
        if (groups.shape != (self.storage.num_envs,)
                or not ((groups == groups.long()) & (groups >= 0) & (groups < 5)).all()):
            raise ValueError("Expected fixed task_group IDs 0–4 for every Stage 3M.1 environment.")
        self.climb = (groups == UP) | (groups == DOWN)
        self.step35 = groups >= 3
        return groups.long(), 5

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        self.walk_scale = torch.ones_like(self.core_source, dtype=torch.float32)

    def initialize_action_reference(self):
        # Also called by ActionKeepPPO.load_state_dict. Never copy the student here.
        self.reference_policy = _FrozenHeightActor().to(self.device)
        self.reference_normalizer = EmpiricalNormalization(STUDENT_DIM).to(self.device).eval()

    @staticmethod
    def _check_replay(state):
        pool = state.get("successful_motion_replay") or {}
        ticks, data = pool.get("ticks"), pool.get("data")
        if (not pool.get("frozen") or ticks is None or not len(ticks) or data is None
                or data.shape != (len(ticks), STUDENT_DIM + 29) or pool.get("successful_episodes", 0) < 1
                or len(ticks) > state["joint_config"]["algorithm"]["replay_capacity"]):
            raise ValueError("Expected a nonempty frozen C.2 successful UP replay.")

    def initialize_stage3m1(self, source):
        """Runner has transferred only the 2M.1 actor and RMS. Keep an independent first-batch oracle."""
        from instinct_rl.composable_parkour.stage3m1_config import validate_student

        student = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        self.student_schema_validator(student)
        actor = _FrozenHeightActor()
        actor.load_actor(student["model_state_dict"])
        rms = EmpiricalNormalization(STUDENT_DIM)
        rms.load_state_dict(student["policy_normalizer_state_dict"])
        self._initial_student = nn.Sequential(rms, actor.actor).to(self.device).eval()

        path = self.c2_checkpoint or student.get("stage2m1_teachers", {}).get("c2")
        if not path:
            raise ValueError("Provide --stage3m1_c2_checkpoint or a Stage 2M.1 checkpoint with its C.2 source.")
        path = Path(path).expanduser().resolve()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        validate_student(state, "stage3_v33c2")
        self._check_replay(state)
        self.stage3m1_sources = dict(init=str(source), c2=str(path))
        ref = state["action_keep_reference"]
        self.initialize_action_reference()
        self.reference_policy.load_actor(ref["policy"])
        self.reference_normalizer.load_state_dict(ref["normalizer"])
        self.action_keep_coef, self.action_keep_late_weight = ref["coef"], ref["late_weight"]
        self.replay_capacity = state["joint_config"]["algorithm"]["replay_capacity"]
        if len(self.replay.data) != self.replay_capacity:
            self._make_replay()
        self.replay.load_state_dict(state["successful_motion_replay"])
        self._load_fusion(state, resume=True)
        self._log_setup()

    def _load_fusion(self, state, *, resume):
        super()._load_fusion(state, resume=resume)
        if self.prior is None:
            return
        if not self.prior.ready:
            raise ValueError("Expected trained Fusion discriminator RMS statistics.")
        for parameter, moments in self.prior.optimizer.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in moments or moments[key].shape != parameter.shape:
                    raise ValueError("Incompatible Fusion discriminator Adam moments.")

    def _log_setup(self):
        sources = self.stage3m1_sources
        remaining = self.critic_warmup_iterations - self.critic_warmup_completed
        print(f"[3M.1] INIT={sources['init']} C.2={sources['c2']} {self.group_names}={tuple(map(len, self.rows))}")
        print(f"[3M.1] PPO lr={self._ppo_learning_rate:g}, critic warmup remaining={remaining}, "
              f"Walk BC=walking rows in all groups (Step35 ALIGN tapered), "
              f"skill BC=Climb58 UP/DOWN only ({self.up_bc_coef:g}/{self.down_bc_coef:g}), "
              f"frozen UP replay={self.replay.size} ({self.replay_coef:g})")

    def prepare_observation_pack(self, pack):
        pack = super().prepare_observation_pack(pack)
        # Zero both sides of any window crossing the non-walking interval.
        blocked = self.step35 & pack["v3_state"][:, 4].to(self.device).bool()
        joint = pack["joint_state"].to(self.device).clone()
        joint[:, GATE].masked_fill_(blocked, 0.)
        pack["joint_state"] = joint
        return pack

    @torch.no_grad()
    def act_with_obs_pack(self, obs, critic_obs, obs_pack):
        # Strip Step35 from every legacy skill/source mask before V3 snapshots it.
        # Its actual walking eligibility is provided by the Step35 state machine.
        aux = obs_pack["v3_state"].to(self.device).clone()
        weights = obs_pack["action_keep"].to(self.device).clone()
        weights[:, 0].masked_fill_(self.step35 & aux[:, 4].bool(), 0.)
        weights[:, 1].masked_fill_(~self.climb, 0.)
        aux[:, 4].masked_fill_(~self.climb, 0.)
        scale = obs_pack["walk_bc_scale"].to(self.device).flatten()
        self.walk_scale[self.storage.step].copy_(torch.where(self.step35, scale, 1.))
        actions = super().act_with_obs_pack(obs, critic_obs, dict(obs_pack, action_keep=weights, v3_state=aux))
        if self._initial_student is not None:
            expected = self._initial_student(obs_pack["action_keep_raw_policy"])
            delta = (self.transition.action_mean - expected).abs().amax().item()
            print(f"[3M.1] first raw 995D batch vs 2M.1 max |action delta| = {delta:.8g}")
            if not delta <= 1.e-5:
                raise ValueError("Stage 3M.1 initial action mean differs from the Stage 2M.1 student.")
            self.initial_action_delta = delta
            self._initial_student = None
        return actions

    def _walk_bc_error(self, minibatch, error):
        # Leave the pre-taper valid count, including zero-scale ALIGN samples, in the denominator.
        return error * self.walk_scale[minibatch.time_ids, minibatch.env_ids]

    @torch.no_grad()
    def compute_returns(self, last_critic_obs):
        super().compute_returns(last_critic_obs)
        self.save_best_natural = self.save_best_balanced = False
        if self.initial_action_delta is not None:
            self._metrics["Stage3M1/init/max_action_delta"] = self.initial_action_delta
        n = self.storage.step
        for name, ids in zip(("up", "down"), self.rows[3:]):
            prefix = f"Stage3M1/Step35/{name}/"
            walk, skill = self.storage.keep_weights[:n, ids].unbind(-1)
            self._metrics[prefix + "skill_bc_samples"] = skill.sum()
            self._metrics[prefix + "walk_bc_samples"] = walk.sum()
            self._metrics[prefix + "walk_bc_scale"] = (walk * self.walk_scale[:n, ids]).sum() / walk.sum().clamp_min(1)
            if self.loco_amp_enabled:
                self._metrics[prefix + "amp_samples"] = self.valid[:n, ids].sum()

    def state_dict(self):
        state = super().state_dict()
        options = state["joint_config"]["algorithm"]
        options.update({key: getattr(self, key) for key in self.ppo_options})
        options["learning_rate"] = self._ppo_learning_rate
        state.update(stage3m1_settings=self.training_settings, stage3m1_init_max_delta=self.initial_action_delta)
        if self.prior is not None:
            # Preserve complete negative windows, never the history of unfinished episodes.
            pool = self.prior.replay
            state["fusion_replay"] = dict(data=pool.data[:pool.size].to("cpu", copy=True), cursor=pool.cursor)
        return state

    def load_state_dict(self, state_dict):
        from instinct_rl.composable_parkour.stage3m1_config import validate_student

        validate_student(state_dict, "stage3m1")
        self._check_replay(state_dict)
        self._initial_student = None
        self.initial_action_delta = state_dict["stage3m1_init_max_delta"]
        # configure_stage3m1 already resolved this run's switches and fractions before gym.make.
        # Direct runner loads (without launcher settings) take everything from the checkpoint.
        if self.training_settings:
            options = {key: getattr(self, key) for key in self.switches}
            warm = dict(state_dict["critic_warmup_state"], ppo_learning_rate=self._ppo_learning_rate)
            state_dict = dict(state_dict, joint_config=dict(state_dict["joint_config"], algorithm=options),
                              critic_warmup_state=warm)
        else:
            self.training_settings = state_dict["stage3m1_settings"]
            for key in self.ppo_options:
                setattr(self, key, state_dict["joint_config"]["algorithm"][key])
        super().load_state_dict(state_dict)
        self._apply_training_phase()
        if self.prior is not None:
            saved = state_dict["fusion_replay"]
            pool = self.prior.replay
            pool.size, pool.cursor = len(saved["data"]), saved["cursor"]
            if (not 0 <= pool.cursor < len(pool.data) or saved["data"].shape != pool.data[:pool.size].shape
                    or (pool.size < len(pool.data) and pool.cursor != pool.size)):
                raise ValueError("Stage 3M.1 AMP replay differs from the saved Fusion contract.")
            pool.data[:pool.size].copy_(saved["data"])
        self._log_setup()
