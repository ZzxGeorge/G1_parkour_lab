"""Bind the Stage 3 fine-tuning scene before gym.make, then migrate reusable state."""

import hashlib
from pathlib import Path

import torch

from .height_stage2 import STUDENT_DIM
from .joint_config import _restore


def sync_scene(cfg):
    cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions = tuple(cfg.group_fractions)
    loco, up, down = cfg.transition.timeout_s
    cfg.episode_length_s = max(cfg.v3.ground_timeout_s, loco, max(up, down) + cfg.transition.turn_s)


def check_source(state, version="v31"):
    name = {"v31": "V3.1", "v32": "V3.2", "v321": "V3.2.1", "v33a1": "V3.3-A.1", "v33b": "V3.3-B"}[version]
    if state.get(f"stage3_{version}_version") != 1:
        raise ValueError(f"--finetune_from_{version} requires a complete Stage 3 {name} checkpoint.")
    warm = state.get("critic_warmup_state", {})
    pool = state.get("successful_motion_replay") or {}
    ticks, data = pool.get("ticks"), pool.get("data")
    if (not warm or warm["completed"] != warm["iterations"] or not pool.get("frozen")
            or ticks is None or not len(ticks) or data is None or data.shape != (len(ticks), STUDENT_DIM + 29)
            or pool.get("successful_episodes", 0) < 1):
        raise ValueError(f"Select a complete post-warmup {name} checkpoint with nonempty frozen successful replay.")
    required = ("model_state_dict", "optimizer_state_dict", "policy_normalizer_state_dict",
                "critic_normalizer_state_dict", "action_keep_reference", "fusion_contract", "fusion_teacher",
                "fusion_discriminator", "fusion_disc_optimizer", "transition_state", "joint_config", "iter")
    missing = [name for name in required if state.get(name) is None]
    if missing:
        raise ValueError(f"Incomplete {name} checkpoint, missing {missing}")


def _inherit(cfg, algo, saved, overrides, previous):
    # Hydra has already applied explicit settings to cfg. Keep them even if
    # they equal a default. Each transfer replaces different settings.
    skip = {arg.split("=", 1)[0].lstrip("+") for arg in overrides}
    if previous == "v31":
        skip.update("env.transition." + key for key in (
            "loco_fractions", "timeout_s", "edge_start", "platform_hold_s", "platform_margin"))
        skip.update(("env.group_fractions", "env.v3.ground_timeout_s", "env.v3.loco", "env.v3.walk_bc"))
    elif previous == "v32":
        # The six-entry tuple and fixed pivot speed are obsolete in V3.2.1.
        skip.update(("env.v3.commands.core_probs", "env.v3.commands.yaw_rps"))
    elif previous in ("v321", "v33a1", "v33b"):
        # Keep the target learning rate even when restoring Adam moments.
        skip.update(("agent.algorithm.learning_rate", "env.group_fractions"))

    def selected(values, path):
        return {k: selected(v, path + k + ".") if isinstance(v, dict) else v
                for k, v in values.items() if path + k not in skip}

    env = selected(saved["env"], "env.")
    if previous in ("v321", "v33a1", "v33b"):
        # _restore assigns a dict as a unit. Retain explicitly overridden keys.
        commands = env.get("v3", {}).get("commands", {})
        if "core_probs" in commands:
            commands["core_probs"] = {**cfg.v3.commands.core_probs, **commands["core_probs"]}
    _restore(cfg, env)
    if previous in ("v32", "v321", "v33a1", "v33b"):
        _restore(algo, selected(saved["algorithm"], "agent.algorithm."))
    # The ring cursor and allocation belong to the source dataset.
    algo.replay_capacity = saved["algorithm"]["replay_capacity"]


def configure_v32(cfg, agent, *, source=None, resume=None, overrides=()):
    _configure(cfg, agent, source, resume, overrides, "v31", "v32", "V3.2")


def configure_v321(cfg, agent, *, source=None, resume=None, overrides=()):
    _configure(cfg, agent, source, resume, overrides, "v32", "v321", "V3.2.1")


def configure_v33a1(cfg, agent, *, source=None, resume=None, overrides=()):
    _configure(cfg, agent, source, resume, overrides, "v321", "v33a1", "V3.3-A.1")


def configure_v33b(cfg, agent, *, source=None, resume=None, overrides=()):
    _configure(cfg, agent, source, resume, overrides, "v33a1", "v33b", "V3.3-B")


def configure_v33c2(cfg, agent, *, source=None, resume=None, overrides=()):
    _configure(cfg, agent, source, resume, overrides, "v33b", "v33c2", "V3.3-C.2")


def _bind_reference(ref):
    """Pin the external IK table by content. Hydra may have changed the process directory."""
    if ref.up_mode not in ("support_ik", "support_linear") or ref.down_mode != "support_linear":
        raise ValueError("V3.3-B expects UP support_ik or support_linear and DOWN support_linear.")
    if ref.up_mode == "support_linear":
        ref.ik_sha256 = ""
        return
    path = (Path(__file__).resolve().parents[4] / Path(ref.ik_path).expanduser()).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing UP IK cache {path}. Run scripts/composable_parkour/build_v33b_up_ik.py.")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if ref.ik_sha256 and ref.ik_sha256 != digest.hexdigest():
        raise ValueError(f"UP IK cache differs from the saved V3.3-B checkpoint: {path}")
    ref.ik_path, ref.ik_sha256 = str(path), digest.hexdigest()


def _configure(cfg, agent, source, resume, overrides, previous, current, name):
    """The source path is required only at migration. Resume is self-contained except for the manifest."""
    if bool(source) == bool(resume):
        raise ValueError(f"Choose --finetune_from_{previous} for a new {name} run or --resume for a {name} checkpoint.")
    path = Path(source or resume).expanduser().resolve()
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    algo = agent.algorithm
    if source:
        check_source(state, previous)
    elif state.get(f"stage3_{current}_version") != 1:
        raise ValueError(f"{name} resume needs a {name} checkpoint. Use --finetune_from_{previous} to migrate.")
    saved = state["joint_config"]
    if (previous if source else current) == "v321":
        # V3.2.1 checkpoints before the probability change stored one sign's share.
        commands = saved["env"]["v3"]["commands"]
        if "yaw_atom_probability" in commands:
            commands["yaw_full_scale_probability"] = 2. * commands.pop("yaw_atom_probability")
        if any(arg.startswith("env.v3.commands.yaw_full_scale_probability=") for arg in overrides):
            commands.pop("yaw_full_scale_probability", None)
    if source:
        _inherit(cfg, algo, saved, overrides, previous)
    else:
        if current in ("v33b", "v33c2") and any(
            arg.lstrip("+").startswith("env.v3.reference.ik_path=") for arg in overrides
        ):
            # Relocation changes only the file path. Preserve the original digest and mode.
            saved["env"]["v3"]["reference"].pop("ik_path")
        _restore(cfg, saved["env"])
        _restore(algo, saved["algorithm"])
    if current in ("v33b", "v33c2"):
        # Some wrappers reset before runner.load() restores the rest of the counters.
        course = state["transition_state"]
        cfg.height_initial_levels = (0, 0) if source and current == "v33b" else tuple(course["height"]["levels"])
        if current == "v33c2":
            cfg.entry_initial_levels = tuple(map(int, course["levels"]))
            cfg.size_initial_levels = (0, 0) if source else tuple(course["size"]["levels"])
        _bind_reference(cfg.v3.reference)
    agent.init_checkpoint = algo.fusion_checkpoint = None
    algo.critic_warmup_iterations = 0
    algo.replay_collect_during_warmup = False
    cfg.fusion_rewards = state["fusion_contract"]["rewards"]
    cfg.v3.configure_entry()
    sync_scene(cfg)
    print(f"[{name}] {'fine-tune' if source else 'resume'} {path} (iteration {state['iter']})")


def migrate_v31(state, path, alg):
    return _migrate(state, path, alg, "v31", "v32")


def migrate_v32(state, path, alg):
    return _migrate(state, path, alg, "v32", "v321")


def migrate_v321(state, path, alg):
    return _migrate(state, path, alg, "v321", "v33a1")


def migrate_v33a1(state, path, alg):
    return _migrate(state, path, alg, "v33a1", "v33b")


def migrate_v33b(state, path, alg):
    return _migrate(state, path, alg, "v33b", "v33c2")


def _migrate(state, path, alg, previous, current):
    """Translate the header and run-local state without cloning large model or replay tensors."""
    check_source(state, previous)
    # A fresh stage supplies empty windows, current window size and new row assignments.
    # C.2 height levels already come from B via configure_v33c2, including fixed-level overrides.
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
    del header[f"stage3_{previous}_version"]
    header[f"stage3_{current}_version"] = 1
    header[f"{previous}_source"] = {"path": str(Path(path).expanduser().resolve()), "iteration": state["iter"]}
    header.update(
        iter=0,
        joint_config={"env": alg.stage.joint_config, "algorithm": options},
        transition_state=transition, transition_selection={"best_min": 0., "flat_baseline": None},
        best_balanced=0.,
        critic_warmup_state=dict(state["critic_warmup_state"], iterations=0, completed=0,
                                 ppo_learning_rate=alg.learning_rate),
    )
    return header
