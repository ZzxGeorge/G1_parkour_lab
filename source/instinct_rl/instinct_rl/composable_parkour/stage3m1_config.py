"""Resolve the two sources and the immutable five-way layout before gym.make."""

from dataclasses import asdict
from pathlib import Path

import torch

from .height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from .joint_config import _restore
from .stage2m1_config import ROOT, _bind_step, _read
from .stage2m1_scene import partition
from .step35_motion import reference_config
from .v32_checkpoint import _bind_reference, _inherit, sync_scene


FRACTIONS = (.30, .15, .15, .20, .20)
TASKS = ("LOCO", "Climb58_UP", "Climb58_DOWN", "Step35_UP", "Step35_DOWN")


def layout(n, fractions):
    counts = partition(torch.arange(n), fractions).bincount(minlength=5)
    ends = counts.cumsum(0)
    return dict(counts=tuple(counts.tolist()), starts=tuple((ends-counts).tolist()), stops=tuple(ends.tolist()))


def validate_student(state, version):
    if (state.get(version + "_version") != 1 or state.get("student_obs_dim") != STUDENT_DIM
            or tuple(map(tuple, state.get("student_obs_schema", ()))) != STUDENT_SCHEMA):
        raise ValueError(f"Expected {version} with the 995D height student schema.")


def _step(cfg, saved, resume=False):
    # Do not import DAgger's source proportions, waiting/rejection gates or teacher roll-in.
    _bind_step(cfg, {k: v for k, v in saved.items() if k != "step"}, 2)
    if resume:
        _restore(cfg.step, saved["step"])
    cfg.transition.fixed_levels = cfg.v3.height.fixed_levels = cfg.v3.size.fixed_levels = (2, 2)
    cfg.entry_initial_levels = cfg.height_initial_levels = cfg.size_initial_levels = (2, 2)


def configure_play(cfg, state):
    """Rebuild a common evaluation scene without loading C.2 or any frozen teacher."""
    current = state.get("stage3m1_version") == 1
    validate_student(state, "stage3m1" if current else "stage2m1")
    saved = state["stage3m1_settings" if current else "stage2m1_config"]
    _restore(cfg, state["joint_config"]["env"] if current else saved["c2"])
    _step(cfg, saved, current)
    cfg.step.evaluation = True
    cfg.transition.starts = ((1., 0., 0.),) * 3
    cfg.v3.reference.up_mode = "support_linear"  # no Climb58 REF reset or tracking in Play
    sync_scene(cfg)


def configure_stage3m1(cfg, agent, *, c2_path=None, resume=None, overrides=()):
    algo = agent.algorithm
    explicit = {arg.split("=", 1)[0].lstrip("+") for arg in overrides}
    if "env.group_fractions" in explicit:
        raise ValueError("Stage 3M.1 uses env.task_fractions=[LOCO,58U,58D,35U,35D].")
    if resume:
        state = _read(resume)
        validate_student(state, "stage3m1")
        saved = state["stage3m1_settings"]
        sources = state["stage3m1_sources"]
        if "env.task_fractions" not in explicit:
            cfg.task_fractions = tuple(saved["task_fractions"])
        agent.init_checkpoint = algo.c2_checkpoint = None
    else:
        agent.init_checkpoint = str((ROOT / Path(agent.init_checkpoint).expanduser()).resolve())
        init = _read(agent.init_checkpoint)
        validate_student(init, "stage2m1")
        saved = init["stage2m1_config"]
        path = c2_path or init["stage2m1_teachers"]["c2"]
        algo.c2_checkpoint = str((ROOT / Path(path).expanduser()).resolve())
        state = _read(algo.c2_checkpoint)
        if state.get("stage3_v33c2_version") != 1:
            raise ValueError("--stage3m1_c2_checkpoint requires a complete V3.3-C.2 checkpoint.")
        sources = dict(init=agent.init_checkpoint, c2=algo.c2_checkpoint)

    # Use the C.2 transfer helper for nested Hydra overrides, including command probabilities.
    # This branch keeps the fresh optimizer LR on import and restores the saved LR on resume.
    _inherit(cfg, algo, state["joint_config"], overrides, "v33b")
    if resume and "agent.algorithm.learning_rate" not in explicit:
        algo.learning_rate = state["joint_config"]["algorithm"]["learning_rate"]
    _step(cfg, saved, bool(resume))
    cfg.step.evaluation = False
    cfg.v3.configure_entry()
    cfg.v3.reference.up_mode, cfg.v3.reference.down_mode = "support_ik", "support_linear"
    _bind_reference(cfg.v3.reference)
    sync_scene(cfg)
    cfg.fusion_rewards = state["fusion_contract"]["rewards"]
    algo.fusion_checkpoint = None
    algo.replay_collect_during_warmup = False
    algo.group_adv_norm = True

    fractions = tuple(cfg.task_fractions)
    rows = layout(cfg.scene.num_envs, fractions)
    t = cfg.step35_teacher
    algo.training_settings = dict(
        task_fractions=fractions, layout=rows, step=asdict(cfg.step), step35_level=2,
        step35_config=reference_config(t), coordinate_frame=cfg.coordinate_frame,
        legacy_link_velocity=cfg.legacy_link_velocity,
    )
    warm = state["critic_warmup_state"]["completed"] if resume else 0
    print(f"[3M.1] sources={sources} resume={resume} lr={algo.learning_rate:g} "
          f"warmup_left={max(0, algo.critic_warmup_iterations-warm)}")
    for i, name in enumerate(TASKS):
        print(f"[3M.1] {name}: {fractions[i]:.2%}, {rows['counts'][i]} rows "
              f"[{rows['starts'][i]}, {rows['stops'][i]})")
    print(f"[3M.1] Level 2: Climb58 UP={cfg.v3.height.up_ranges[2]} DOWN={cfg.v3.height.down_ranges[2]}, "
          f"Step35 H35 ±{t.settings.height_ranges[2]}m, Full/RSI/Natural={cfg.step.source_fractions}. "
          "Fusion BC on reliable walking, skill BC + frozen UP replay on Climb58 only.")
