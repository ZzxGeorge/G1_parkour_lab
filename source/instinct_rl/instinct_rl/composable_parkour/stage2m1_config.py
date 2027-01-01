"""Stage 2M.1 contracts resolved before creating the simulator and the frozen policies."""

from dataclasses import asdict
from pathlib import Path

import torch

from .joint_config import _restore
from .mirror_frames import configure_frame
from .mirror_terrain import STAGES
from .step35_motion import WINDOWS, reference_config

ROOT = Path(__file__).resolve().parents[4]
DEFAULTS = {
    "c2": "logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/"
          "20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt",
    "step35": "logs/instinct_rl/g1_composable_step35_mirror/20270101_171858_Step35Mirror_edge/model_3000.pt",
    "fusion": "logs/instinct_rl/g1_unified_omni_loco_amp_fusion/"
              "20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt",
}


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _bind_step(cfg, saved, level):
    teacher = cfg.step35_teacher
    if saved:
        _restore(teacher, saved["step35_config"])
        configure_frame(cfg, None, saved)
        if "step" in saved:
            _restore(cfg.step, saved["step"])
    teacher.terrain = STAGES[level]
    teacher.height_delta = None
    cfg.step35_level = level


def configure_play(cfg, state, level=None):
    """A standalone student carries the Step35 clock/geometry contract. Never load teachers here."""
    saved = state.get("stage2m1_config", {})
    if saved:
        _restore(cfg, saved["c2"])
    _bind_step(cfg, saved, saved.get("step35_level", 2) if level is None else level)
    cfg.step.evaluation = True
    cfg.transition.starts = ((1., 0., 0.),) * 3
    cfg.v3.reference.up_mode = "support_linear"  # evaluation has no Climb58 REF resets


def configure_stage2m1(cfg, agent, args, resume=None):
    algo = agent.algorithm
    state = _read(resume) if resume else {}
    if resume and state.get("stage2m1_version") != 1:
        raise ValueError("--resume requires a Stage 2M.1 student. Use --stage2m1_c2_checkpoint to initialize.")
    saved = state.get("stage2m1_config", {})
    paths = state.get("stage2m1_teachers", DEFAULTS)
    sources = {}
    for spec in algo.teachers:
        name = spec["name"]
        chosen = getattr(args, f"stage2m1_{name}_checkpoint") or paths[name]
        path = (ROOT / Path(chosen).expanduser()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Stage 2M.1 {name} teacher: {path}")
        sources[name] = spec["checkpoint"] = str(path)
    teacher = _read(sources["step35"])
    if teacher.get("step35_version") != 1 or teacher.get("step35_windows") != WINDOWS:
        raise ValueError("Expected the Stage 1B.3 Step35 teacher and its original BIN windows.")
    course = teacher["step35_curriculum"]
    level = args.stage2m1_step35_level
    if level is None:
        level = saved.get("step35_level", int(course["level"]))
    if resume:
        _restore(cfg, saved["c2"])
        cfg.task_fractions = tuple(saved["task_fractions"])
        _restore(algo, saved["distillation"])
    else:
        c2 = _read(sources["c2"])
        if c2.get("stage3_v33c2_version") != 1:
            raise ValueError("Expected the V3.3-C.2 height policy for initialization.")
        # Recover C.2 command and terrain parameters only. Do not restore its PPO state.
        options = c2["joint_config"]["env"]
        _restore(cfg, {key: options[key] for key in ("transition", "v3")})
    _bind_step(cfg, saved or teacher, level)
    t = cfg.step35_teacher
    if t.settings.sizes != tuple(map(tuple, teacher["step35_slots"])) or (
        t.settings.sizes != type(t.settings)().sizes
    ):
        raise ValueError("Step35 teacher slot order differs from the scene.")
    if cfg.coordinate_frame != teacher["coordinate_frame"] or cfg.legacy_link_velocity != teacher["legacy_link_velocity"]:
        raise ValueError("The Step35 teacher's coordinate or velocity convention has changed.")
    cfg.transition.fixed_levels = cfg.v3.height.fixed_levels = cfg.v3.size.fixed_levels = (2, 2)
    ref = cfg.v3.reference
    ref.up_mode, ref.down_mode = "support_ik", "support_linear"
    path = args.stage2m1_ik_path or (ref.ik_path if resume else type(ref)().ik_path)
    ref.ik_path = str((ROOT / Path(path).expanduser()).resolve())
    if not Path(ref.ik_path).is_file():
        raise FileNotFoundError(f"Build the V3.3-B UP IK cache first: {ref.ik_path}")
    algo.resume_training = bool(resume)
    algo.training_settings = dict(
        task_fractions=tuple(cfg.task_fractions), step=asdict(cfg.step), step35_level=level,
        step35_config=reference_config(t), coordinate_frame=cfg.coordinate_frame,
        legacy_link_velocity=cfg.legacy_link_velocity,
        c2=dict(transition=asdict(cfg.transition), v3=asdict(cfg.v3)),
        distillation={key: getattr(algo, key) for key in (
            "group_weights", "rollout_mode", "teacher_rollin_start_prob", "teacher_rollin_end_prob",
            "teacher_rollin_decay_iterations", "learning_rate",
        )},
    )
    n = sum(map(len, (t.settings.early, t.settings.middle, t.settings.late)[:level+1]))
    dh = t.settings.height_ranges[level]
    print(f"[2M.1] teachers={sources} C.2=Level2, UP IK={ref.ik_path}")
    print(f"[2M.1] Step35 saved level={course['level']}, locked={level} ({t.terrain}), "
          f"rates={course['last_rates'].tolist()}, with lead={course['last_correct_rates'].tolist()}, "
          f"frame={cfg.coordinate_frame}, link_velocity={cfg.legacy_link_velocity}, "
          f"alpha={t.up_alpha}/{t.down_alpha}, h=H35 ± {dh} m, yaw=±{t.settings.yaw_deg}°, "
          f"offset=±{t.settings.offset_m} m, slots={t.settings.sizes[:n]}")
