"""Stage 4A.1 online DAgger. A clean C.2 teacher labels the randomized visual student's states."""

from pathlib import Path

import torch

from instinct_rl.composable_parkour.depth_stage4a import DEPTH_DIM, DEPTH_SCHEMA, PROPRIO_DIM
from instinct_rl.composable_parkour.depth_stage4a1 import visual_metadata
from instinct_rl.composable_parkour.stage4a1_metrics import Stage4A1Metrics
from .composable_depth_dagger import ComposableDepthDagger


class ComposableDepthStage4A1Dagger(ComposableDepthDagger):
    """Keep 4A's teacher, rollout and unweighted 29-joint MSE. Phase tags are logging only."""

    def __init__(self, actor_critic, *, teacher_takeover_probability=0., training_settings=None,
                 policy_normalizer_mode="stage4a_frozen", student_init_checkpoint=None, **kwargs):
        if student_init_checkpoint or policy_normalizer_mode != "stage4a_frozen":
            raise ValueError("Stage 4A.1 needs --init_checkpoint or --resume and the frozen Stage 4A RMS.")
        # Use one fixed probability for the whole run, including the first step.
        p = teacher_takeover_probability
        kwargs.update(rollout_mode="teacher_rollin" if p else "student", teacher_rollin_start_prob=p,
                      teacher_rollin_end_prob=p, teacher_rollin_decay_iterations=0)
        super().__init__(actor_critic, **kwargs)
        self.policy_normalizer_mode = policy_normalizer_mode
        self.training_settings = training_settings
        self.origin = None

    def configure_action_contract(self, env):
        super().configure_action_contract(env)
        stage = env.unwrapped.transition
        self.diagnostics = Stage4A1Metrics(self.device, stage.v3.walk_bc, stage.cfg.promotion_window)
        self.sensor_metrics = stage.sensor_metrics

    def configure_policy_normalizer(self, normalizer, obs_format):
        self._validate_student_obs_format(obs_format)
        if normalizer is None or not torch.equal(
            normalizer._normalize_mask, torch.arange(DEPTH_DIM, device=self.device) < PROPRIO_DIM
        ):
            raise ValueError("Stage 4A.1 requires the 468D normalization mask.")
        self.policy_rms = normalizer.eval().requires_grad_(False)
        self.policy_rms.emp_norm.until = 0

    def _check_visual_contract(self, state, *, resume):
        meta = visual_metadata(state, resume=resume)
        if (meta["rms_epsilon"] != self.policy_rms.emp_norm.eps
                or meta["action_scale"] != 1. or meta["action_offset"] != "default_joint_pos"
                or tuple(meta["depth_taps"]) != tuple(self.metadata["depth_taps"])
                or not torch.equal(state["policy_normalizer_state_dict"]["_normalize_mask"].cpu(),
                                   self.policy_rms._normalize_mask.cpu())):
            raise ValueError("Incompatible Stage 4A action, camera or RMS contract.")
        if "default_joint_pos" in meta and not torch.allclose(
            torch.tensor(meta["default_joint_pos"]), torch.tensor(self.metadata["default_joint_pos"])
        ):
            raise ValueError("The visual student's default joint angles differ from the environment.")

    def initialize_stage4a1(self, path):
        path = Path(path).expanduser().resolve()
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self._check_visual_contract(state, resume=False)
        # A 4A file also has unused critic and exploration parameters. Do not transfer them or Adam.
        self.actor_critic.load_state_dict({k: v for k, v in state["model_state_dict"].items()
                                           if k.startswith(("actor.", "encoders."))})
        self.policy_rms.load_state_dict(state["policy_normalizer_state_dict"])
        self.origin = dict(checkpoint=str(path), iter=int(state["iter"]))
        print(f"[Stage 4A.1] Imported CNN, actor and frozen RMS from {path}. Fresh Adam, iteration 0.")
        return str(path)

    def prepare_observation_pack(self, obs_pack):
        # The teacher's 527-ray scan and the student's depth stack are independent. Between the
        # command and the five executed actions, the student's four proprioceptive terms carry noise.
        if not self._checked_shared_inputs and self.storage.step == 1:
            student = obs_pack["policy"][:, :PROPRIO_DIM]
            teacher = obs_pack["teacher"][:, -PROPRIO_DIM:]
            history = dict(DEPTH_SCHEMA)["last_action"]
            if not (torch.equal(student[:, :3], teacher[:, :3])
                    and torch.equal(student[:, -history:], teacher[:, -history:])):
                raise RuntimeError("Stage 4A.1 command or executed-action histories differ.")
            self._checked_shared_inputs = True
        return obs_pack

    def _label_actions(self, obs_pack, student_action):
        # Capture the unnormalized command before env.step can publish the next one or auto-reset.
        self.command = obs_pack["teacher"][:, -PROPRIO_DIM:][:, :3].to(self.device).clone()
        return super()._label_actions(obs_pack, student_action)

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        error = (self.transition.action_mean - self.transition.action_labels).square().mean(-1)
        self.diagnostics.record(infos["stage4a"], dones, self.command, error)
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        stats.update(self.diagnostics.summary())
        for key, value in self.sensor_metrics().items():
            stats["Distill/depth_" + key.split("/")[-1]] = torch.as_tensor(value, device=self.device)
        return losses, stats

    def state_dict(self):
        return dict(super().state_dict(), stage4a1_version=1, stage4a1_origin=self.origin,
                    stage4a1_config=self.training_settings, stage4a1_metrics=self.diagnostics.state_dict())

    def load_state_dict(self, state_dict):
        self._check_visual_contract(state_dict, resume=True)
        # 4A checks the C.2 actor/RMS digest and restores Adam, the iteration and roll-in settings.
        super().load_state_dict(state_dict)
        self.origin = state_dict["stage4a1_origin"]
        self.diagnostics.load_state_dict(state_dict["stage4a1_metrics"])
