"""Stage 4A.1 deterministic student and pre-simulation checkpoint binding."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.parallel_layer import ParallelLayer
from .depth_stage4a import apply_camera_settings, student_metadata
from .joint_config import _restore, environment_options
from .v32_checkpoint import _bind_reference, sync_scene


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_STUDENT = ("logs/instinct_rl/g1_composable_stage4a_depth_dagger_6612d/"
                   "20261230_001403_Stage4A_6612D_d435i/model_7000.pt")


class DepthDaggerActor(nn.Module):
    """4A parameter names without a critic, action distribution or trainable standard deviation."""

    is_recurrent = False

    def __init__(self, obs_format, num_actions, encoder_configs, actor_hidden_dims, num_rewards=1):
        super().__init__()
        self.encoders = ParallelLayer(obs_format["policy"], encoder_configs)
        self.actor = MlpModel(self.encoders.numel_output, actor_hidden_dims, num_actions, nn.ELU).model
        # Generic rollout storage records sigma and the runner logs its mean.
        self.register_buffer("action_std", torch.zeros(num_actions), persistent=False)

    def act_inference(self, observations):
        return self.actor(self.encoders(observations))

    def act(self, observations):
        self.action_mean = self.act_inference(observations)
        return self.action_mean

    def reset(self, dones=None):
        pass  # All histories live in the environment.


def visual_metadata(state, *, resume):
    if resume:
        if state.get("stage4a1_version") != 1:
            raise ValueError("Stage 4A.1 resume requires its own checkpoint. Use --init_checkpoint for 4A.")
    elif ("stage4a_teacher" not in state or any(
        key in state for key in ("stage4a1_version", "stage5a_version", "stage5a1_version")
    )):
        raise ValueError("Stage 4A.1 --init_checkpoint requires the original Stage 4A DAgger student.")
    return student_metadata(state)


def configure_stage4a1(cfg, agent, *, resume=None, teacher_path=None, overrides=()):
    """Restore the sensor, task and optimizer settings before any camera or terrain is created."""
    algo = agent.algorithm
    path = (ROOT / Path(resume or agent.init_checkpoint).expanduser()).resolve()
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    apply_camera_settings(cfg, visual_metadata(state, resume=bool(resume)))
    teacher = algo.teachers[0]
    if resume:
        saved = state["stage4a1_config"]
        if any(arg.lstrip("+").startswith("env.v3.reference.ik_path=") for arg in overrides):
            saved["env"]["v3"]["reference"].pop("ik_path", None)  # Retain the bank digest.
        _restore(cfg, saved["env"])
        _restore(algo, saved["algorithm"])
        agent.num_steps_per_env = saved["num_steps_per_env"]
        agent.init_checkpoint = None
        teacher["checkpoint"] = teacher_path or state["stage4a_teacher"]["checkpoint"]
    else:
        agent.init_checkpoint = str(path)
        teacher["checkpoint"] = teacher_path or teacher["checkpoint"]
    teacher["checkpoint"] = str((ROOT / Path(teacher["checkpoint"]).expanduser()).resolve())
    cfg.stage5a_iteration = int(state["iter"]) if resume else 0
    cfg.v3.configure_entry()
    _bind_reference(cfg.v3.reference)
    sync_scene(cfg)
    # Expose the actual constant intervention probability in params/agent.yaml as well.
    prob = algo.teacher_takeover_probability
    algo.rollout_mode = "teacher_rollin" if prob else "student"
    algo.teacher_rollin_start_prob = algo.teacher_rollin_end_prob = prob
    algo.teacher_rollin_decay_iterations = 0
    algo.training_settings = dict(
        env=dict(environment_options(cfg), sensors=asdict(cfg.sensors), depth_dr=asdict(cfg.depth_dr),
                 push=asdict(cfg.push)),
        algorithm={name: getattr(algo, name) for name in (
            "teacher_takeover_probability", "learning_rate", "num_learning_epochs", "num_mini_batches",
            "max_grad_norm", "optimizer_class_name",
        )},
        num_steps_per_env=agent.num_steps_per_env,
    )
    print(f"[Stage 4A.1] {'resume' if resume else 'init'}={path}, completed={cfg.stage5a_iteration}, "
          f"teacher={teacher['checkpoint']}, takeover={prob:g}, alpha={cfg.sensors.alpha(cfg.stage5a_iteration):g}")
