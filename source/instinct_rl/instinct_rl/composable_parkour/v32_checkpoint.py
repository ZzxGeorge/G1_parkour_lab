"""Bind the V3.2 scene before gym.make and migrate only reusable V3.1 state."""

from pathlib import Path

import torch

from .height_stage2 import STUDENT_DIM
from .joint_config import _restore


def sync_scene(cfg):
    cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions = tuple(cfg.group_fractions)
    loco, up, down = cfg.transition.timeout_s
    cfg.episode_length_s = max(cfg.v3.ground_timeout_s, loco, max(up, down) + cfg.transition.turn_s)


def check_source(state):
    if state.get("stage3_v31_version") != 1:
        raise ValueError("--finetune_from_v31 requires a complete Stage 3 V3.1 checkpoint.")
    warm = state.get("critic_warmup_state", {})
    pool = state.get("successful_motion_replay") or {}
    ticks, data = pool.get("ticks"), pool.get("data")
    if (not warm or warm["completed"] != warm["iterations"] or not pool.get("frozen")
            or ticks is None or not len(ticks) or data is None or data.shape != (len(ticks), STUDENT_DIM + 29)
            or pool.get("successful_episodes", 0) < 1):
        raise ValueError("Select a complete post-warmup V3.1 checkpoint with nonempty frozen successful replay.")
    required = ("model_state_dict", "optimizer_state_dict", "policy_normalizer_state_dict",
                "critic_normalizer_state_dict", "action_keep_reference", "fusion_contract", "fusion_teacher",
                "fusion_discriminator", "fusion_disc_optimizer", "transition_state", "joint_config", "iter")
    missing = [name for name in required if state.get(name) is None]
    if missing:
        raise ValueError(f"Incomplete V3.1 checkpoint, missing {missing}")


def _skill_options(options, overrides):
    # Hydra has already applied explicit settings to cfg. Keep them even if
    # they equal a default, and never import V3.1's group split or LOCO settings.
    skip = {arg.split("=", 1)[0].lstrip("+") for arg in overrides}
    skip.update("env.transition." + key for key in (
        "loco_fractions", "timeout_s", "edge_start", "platform_hold_s", "platform_margin"))
    skip.update(("env.v3.ground_timeout_s", "env.v3.loco", "env.v3.walk_bc"))

    def selected(values, path):
        return {k: selected(v, path + k + ".") if isinstance(v, dict) else v
                for k, v in values.items() if path + k not in skip}

    return selected({k: options[k] for k in ("transition", "v3", "gait")}, "env.")


def configure_v32(cfg, agent, *, source=None, resume=None, overrides=()):
    """The source path is required only at migration. Resume is self-contained except for the manifest."""
    if bool(source) == bool(resume):
        raise ValueError("Choose --finetune_from_v31 for a new V3.2 run or --resume for a V3.2 checkpoint.")
    path = Path(source or resume).expanduser().resolve()
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    algo = agent.algorithm
    if source:
        check_source(state)
        saved = state["joint_config"]
        _restore(cfg, _skill_options(saved["env"], overrides))
        # The ring cursor and allocation belong to the source dataset.
        algo.replay_capacity = saved["algorithm"]["replay_capacity"]
    else:
        if state.get("stage3_v32_version") != 1:
            raise ValueError("V3.2 resume needs a V3.2 checkpoint. Use --finetune_from_v31 for V3.1.")
        saved = state["joint_config"]
        _restore(cfg, saved["env"])
        _restore(algo, saved["algorithm"])
    agent.init_checkpoint = algo.fusion_checkpoint = None
    algo.critic_warmup_iterations = 0
    algo.replay_collect_during_warmup = False
    cfg.fusion_rewards = state["fusion_contract"]["rewards"]
    cfg.v3.configure_entry()
    sync_scene(cfg)
    print(f"[V3.2] {'fine-tune' if source else 'resume'} {path} (iteration {state['iter']})")


def migrate_v31(state, path, alg):
    """Translate the header and run-local state without cloning large model or replay tensors."""
    check_source(state)
    # A fresh stage supplies empty windows, current window size and new row assignments.
    transition = alg.stage.state_dict()
    saved = state["transition_state"]
    transition["levels"] = saved["levels"]
    base = saved.get("gait", {}).get("baseline")
    if base is not None and torch.isfinite(base).all() and (base[1::2] > 0).all():
        transition["gait"]["baseline"] = base
    else:
        transition["baseline_remaining"] = alg.stage.gait.cfg.baseline_iterations

    # JointPPO restores every switch on load. Give it the *new* resolved settings,
    # not the older experiment's controls. Preserve Adam moments and apply the new lr
    # through CriticWarmupPPO._apply_training_phase to every optimizer param group.
    options = {name: getattr(alg, name) for name in alg.switches}
    options["replay_capacity"] = state["joint_config"]["algorithm"]["replay_capacity"]
    header = dict(state)
    del header["stage3_v31_version"]
    header.update(
        stage3_v32_version=1, iter=0,
        v31_source={"path": str(Path(path).expanduser().resolve()), "iteration": state["iter"]},
        joint_config={"env": alg.stage.joint_config, "algorithm": options},
        transition_state=transition, transition_selection={"best_min": 0., "flat_baseline": None},
        best_balanced=0.,
        critic_warmup_state=dict(state["critic_warmup_state"], iterations=0, completed=0,
                                 ppo_learning_rate=alg.learning_rate),
    )
    return header
