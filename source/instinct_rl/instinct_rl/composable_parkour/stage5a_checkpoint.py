"""Resolve the Stage 5A camera, reward terms and curricula before Isaac constructs its managers."""

import os
from pathlib import Path

import torch

from .depth_stage4a import DEFAULT_TEACHER, apply_camera_settings, student_metadata
from .joint_config import _restore
from .v32_checkpoint import _bind_reference, sync_scene


EXPERIMENT = "g1_composable_stage5a_depth_ppo_6612d"
EXPERIMENT_5A1 = "g1_composable_stage5a1_depth_ppo_6612d"
ROOT = Path(__file__).resolve().parents[4]


def _amp_source(visual, explicit):
    recorded = visual.get("stage4a_teacher", {}).get("checkpoint")
    # An explicit choice must never silently train against a different discriminator.
    candidates = [explicit] if explicit else [recorded, DEFAULT_TEACHER]
    paths = [ROOT / Path(p).expanduser() for p in candidates if p]
    for path in paths:
        if path.is_file():
            return str(path.resolve())
    raise FileNotFoundError(f"Missing C.2 checkpoint at {', '.join(map(str, paths))}. "
                            "Pass --amp_source_checkpoint /path/to/model_3000.pt.")


def _retain_explicit_settings(saved, algo, keys):
    """Hydra already parsed the values. Avoid overwriting them in either restore pass."""
    for block in ("push", "sensors", "depth_dr"):
        options = saved["env"][block]
        for name in tuple(options):
            if f"env.{block}.{name}" in keys:
                del options[name]
    options = saved["algorithm"]
    algo.resume_override_keys = tuple(
        name for name in options if f"agent.algorithm.{name}" in keys
        and (name.startswith("keep_") or name in ("reference_obs_mode", "gradient_interval"))
    )
    for name in algo.resume_override_keys:
        del options[name]


def configure_stage5a(cfg, agent, *, amp_source=None, resume=None, overrides=()):
    """Only read metadata here. The runner restores the networks after init_storage."""
    algo = agent.algorithm
    phase_keep = getattr(algo, "class_name", None) == "ComposableDepthStage5A1PPO"
    version = "stage5a1_version" if phase_keep else "stage5a_version"
    stage = "Stage 5A.1" if phase_keep else "Stage 5A"
    if resume:
        state = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if state.get(version) != 1:
            raise ValueError(f"{stage} resume requires a {stage} PPO checkpoint.")
        saved = state["stage5a_config"]
        keys = {arg.partition("=")[0].lstrip("+") for arg in overrides}
        if phase_keep:
            _retain_explicit_settings(saved, algo, keys)
        if "env.v3.reference.ik_path" in keys:
            # Permit a relocated cache while retaining the checksum of its original contents.
            saved["env"]["v3"]["reference"].pop("ik_path", None)
        _restore(cfg, saved["env"])
        _restore(algo, saved["algorithm"])
        agent.init_checkpoint = agent.amp_source_checkpoint = None
        cfg.stage5a_iteration = int(state["iter"])
        visual = state
    else:
        path = Path(agent.init_checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing Stage 4A student at {path}. Pass --init_checkpoint /path/to/model_7000.pt.")
        agent.init_checkpoint = str(path)
        visual = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if "stage5a_version" in visual or "stage5a1_version" in visual:
            raise ValueError("Use --resume for same-version PPO. --init_checkpoint expects a 4A student.")
        agent.amp_source_checkpoint = _amp_source(visual, amp_source or agent.amp_source_checkpoint)
        state = torch.load(agent.amp_source_checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if state.get("stage3_v33c2_version") != 1:
            raise ValueError("--amp_source_checkpoint must be a Stage 3 V3.3-C.2 checkpoint.")
        cfg.stage5a_iteration = 0

    apply_camera_settings(cfg, student_metadata(visual))
    rewards = state.get("fusion_contract", {}).get("rewards")
    if not rewards or not state.get("fusion_discriminator"):
        raise ValueError("Missing Fusion rewards or discriminator in the Stage 5A AMP source.")
    cfg.fusion_loco_rewards_enabled = True
    cfg.fusion_rewards = rewards
    manifest = os.environ.get("G1_FUSION_MANIFEST") or algo.fusion_manifest
    algo.fusion_manifest = str((ROOT / Path(manifest).expanduser()).resolve())
    cfg.v3.configure_entry()
    _bind_reference(cfg.v3.reference)
    sync_scene(cfg)
    print(f"[{stage}] completed={cfg.stage5a_iteration}, groups={cfg.group_fractions}, "
          f"Fusion rewards={len(rewards)}, AMP={resume or agent.amp_source_checkpoint}, "
          f"manifest={algo.fusion_manifest}")
    if phase_keep:
        print(f"[{stage}] push={cfg.push.enabled}, curriculum={cfg.sensors.curriculum_enabled}, "
              f"alpha={cfg.sensors.alpha(cfg.stage5a_iteration)}, keep={algo.keep_reduction}, "
              f"coef={algo.keep_coef}, gradient_interval={algo.gradient_interval}")
