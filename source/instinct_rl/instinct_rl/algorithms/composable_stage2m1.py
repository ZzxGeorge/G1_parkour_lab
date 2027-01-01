"""Stage 2M.1. Retain C.2 locomotion and Climb58 while distilling Step35."""
import torch

from instinct_rl.composable_parkour.depth_stage4a import FrozenC2
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.composable_parkour.stage2m1_metrics import Stage2M1Metrics
from instinct_rl.utils.utils import get_subobs_size

from .composable_dagger import GroupedHeightDagger
from .heterogeneous_dagger import TeacherAdapter


class Stage2M1DAgger(GroupedHeightDagger):
    """One deterministic actor, five loss groups and three independently normalized experts."""

    def __init__(self, actor_critic, *, student_obs_dim=STUDENT_DIM, student_obs_schema=STUDENT_SCHEMA,
                 group_weights=(.40, .15, .15, .15, .15), training_settings=None, resume_training=False,
                 rollout_mode="teacher_rollin", teacher_rollin_decay_iterations=2000,
                 policy_normalizer_mode="c2_frozen", learning_rate=1e-4, **kwargs):
        if student_obs_dim != STUDENT_DIM or tuple(map(tuple, student_obs_schema)) != STUDENT_SCHEMA:
            raise ValueError("Stage 2M.1 requires the C.2 995D student schema.")
        if policy_normalizer_mode != "c2_frozen" or kwargs.get("student_init_checkpoint") or kwargs.get("loss_weight_obs_group"):
            raise ValueError("Stage 2M.1 initializes from its C.2 expert, freezes RMS and uses group loss weights.")
        super().__init__(actor_critic, student_obs_dim=student_obs_dim, student_obs_schema=student_obs_schema,
                         rollout_mode=rollout_mode, teacher_rollin_decay_iterations=teacher_rollin_decay_iterations,
                         learning_rate=learning_rate, **kwargs)
        expected = {(0, "c2", 995), (1, "step35", 448), (2, "fusion", 368)}
        if {(s.route_id, s.name, s.expected_obs_dim) for s in self.specs} != expected:
            raise ValueError("Expected C.2, Step35 and Fusion teachers with native observations.")
        self.c2 = next(t for t in self.teacher_adapters if isinstance(t, FrozenC2))
        self.resume_training = resume_training
        self.policy_normalizer_mode = policy_normalizer_mode
        self.training_settings = training_settings or {}
        self.group_weights = torch.tensor(group_weights, device=self.device, dtype=torch.float32)
        if self.group_weights.shape != (5,) or (self.group_weights < 0).any() or self.group_weights.sum() <= 0:
            raise ValueError("Expected five nonnegative task-group weights with positive total weight.")
        # The runner's ActorCritic envelope is retained for playback, but only its actor is optimized.
        self.actor_critic.requires_grad_(False)
        self.actor_critic.actor.requires_grad_(True)
        if not resume_training:
            self.actor_critic.actor.load_state_dict(self.c2.actor.state_dict())
        self._first_batch = True
        self._check_history = True
        self.sampler = None

    @staticmethod
    def _make_teacher(spec, device):
        return FrozenC2(spec, device) if spec.name == "c2" else TeacherAdapter(spec, device)

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        self.env = env
        self.sampler = env.unwrapped.step35.rsi

    def configure_policy_normalizer(self, normalizer, obs_format):
        self._validate_student_obs_format(obs_format)
        if normalizer is None or any(t.normalizer is None for t in self.teacher_adapters):
            raise ValueError("Stage 2M.1 requires separate policy RMS for each actor.")
        normalizer.eval().requires_grad_(False)
        normalizer.until = 0
        if not self.resume_training:
            normalizer.load_state_dict(self.c2.normalizer.state_dict())

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        if get_subobs_size(obs_format["task_group"]) != 1:
            raise ValueError("Expected one task group per environment.")
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        self.sample_groups = torch.empty((num_transitions_per_env, num_envs), device=self.device, dtype=torch.long)
        self.metrics = Stage2M1Metrics(self.device)

    @staticmethod
    def prepare_observation_pack(obs_pack):
        # Runner replaces the policy entry after this hook. Keep its raw tensor for C.2's native RMS.
        return dict(obs_pack, raw_policy=obs_pack["policy"])

    def _route_and_valid(self, obs_pack, batch_size):
        group, route, mask = (obs_pack[key].to(self.device).reshape(batch_size)
                              for key in ("task_group", self.route_obs_group, self.valid_mask_obs_group))
        legal = torch.where(group < 3, (route == 0) & (mask == 1), (route == 1) | (route == 2))
        if not (legal & (group == group.long()) & (group >= 0) & (group < 5) & ((mask == 0) | (mask == 1))).all():
            raise ValueError("Inconsistent Stage 2M.1 task group, expert route or label mask.")
        self.sample_groups[self.storage.step].copy_(group)
        return route.long(), mask.bool()

    def _label_actions(self, obs_pack, student_action):
        raw = obs_pack["raw_policy"].to(self.device)
        if self._first_batch:
            group = obs_pack["task_group"].long().flatten()
            print(f"[Stage2M1] task counts={group.bincount(minlength=5).tolist()} (LOCO,58UP,58DOWN,35UP,35DOWN)")
            if not self.resume_training:
                delta = (student_action - self.c2.act(raw)).abs().amax().item()
                print(f"[Stage2M1] student vs frozen C.2: max |action delta| = {delta:.3g}")
                if not delta <= 1e-5:
                    raise ValueError("Initial student action differs from C.2 on the same raw batch.")
            self._first_batch = False
        return super()._label_actions(dict(obs_pack, policy=raw), student_action)

    def _rollin_eligible(self, route, valid):
        # C.2 always labels student-driven trajectories. Only valid Step35 rows can roll in.
        return valid & (route != 0)

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        row = infos["stage2m1"]  # terminal snapshot, before any reset
        tr = self.transition
        done = dones.reshape(-1).bool()
        valid = tr.teacher_valid_mask.flatten().bool()
        if self._check_history:
            newest = infos["observations"]["raw_policy"][:, -29:].to(self.device)
            torch.testing.assert_close(newest, torch.where(done[:, None], 0., tr.actions))
            self._check_history = False
        self.metrics.record(row, done, valid, tr.teacher_rollin, tr.action_mean, tr.action_labels)
        self.sampler.record(row, done, valid, tr.teacher_rollin)
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)

    def _rollout_stats(self):
        return self.metrics.summary(self._teacher_rollin_prob())

    def transition_metrics(self):
        return self.metrics.details

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        stats.update(self.sampler.update())
        return losses, stats

    def state_dict(self):
        return dict(super().state_dict(), stage2m1_version=1, student_obs_dim=STUDENT_DIM,
                    student_obs_schema=STUDENT_SCHEMA, iter=self.current_learning_iteration,
                    stage2m1_config=self.training_settings, stage2m1_c2=self.c2.source,
                    stage2m1_teachers={s.name: str(s.checkpoint) for s in self.specs},
                    stage2m1_rsi=self.sampler.state_dict(), stage2m1_group_weights=self.group_weights,
                    stage2m1_rollin=(self.rollout_mode, self.teacher_rollin_start_prob,
                                     self.teacher_rollin_end_prob, self.teacher_rollin_decay_iterations))

    def load_state_dict(self, state_dict):
        if (state_dict.get("stage2m1_version") != 1 or state_dict.get("student_obs_dim") != STUDENT_DIM
                or tuple(map(tuple, state_dict.get("student_obs_schema", ()))) != STUDENT_SCHEMA
                or any(k not in state_dict for k in ("iter", "optimizer_state_dict", "policy_normalizer_state_dict"))):
            raise ValueError("Resume requires a complete Stage 2M.1 checkpoint.")
        if state_dict["stage2m1_c2"]["actor_rms_sha256"] != self.c2.source["actor_rms_sha256"]:
            raise ValueError("Resume requires the same frozen C.2 actor and RMS.")
        super().load_state_dict(state_dict)
        self.resume_training = True
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        self.group_weights.copy_(state_dict["stage2m1_group_weights"])
        (self.rollout_mode, self.teacher_rollin_start_prob, self.teacher_rollin_end_prob,
         self.teacher_rollin_decay_iterations) = state_dict["stage2m1_rollin"]
        self.sampler.load_state_dict(state_dict["stage2m1_rsi"])
        # Runner constructed an unused initial episode before restoring the sampling distribution.
        self.env.reset()
