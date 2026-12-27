"""Bind checkpoint-dependent Stage 3 options before constructing Isaac managers."""

from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch


def environment_options(cfg):
    # Persist plain values only. No manager configs, devices, paths or simulator objects.
    if hasattr(cfg, "v3"):
        return dict(group_fractions=tuple(cfg.group_fractions), transition=asdict(cfg.transition),
                    v3=asdict(cfg.v3), gait=asdict(cfg.gait))
    return dict(group_fractions=tuple(cfg.group_fractions),
                fusion_loco_rewards_enabled=cfg.fusion_loco_rewards_enabled,
                entry_match_enabled=cfg.entry_match_enabled, entry_match=asdict(cfg.entry_match),
                transition=asdict(cfg.transition), erem=asdict(cfg.erem), gait=asdict(cfg.gait))


def _restore(cfg, options):
    for key, value in options.items():
        target = getattr(cfg, key)
        if is_dataclass(target):
            _restore(target, value)
        else:
            setattr(cfg, key, value)


def configure_joint(cfg, agent, resume_path=None):
    """The active reward terms and reset groups must be known before gym.make.

    Map tensor storage lazily. The runner loads actual model tensors only once.
    On resume, the joint file contains both anchors and the Fusion reward table.
    """
    algo = agent.algorithm
    v3 = hasattr(cfg, "v3")
    v31 = v3 and hasattr(cfg.v3, "up_early_entry")
    if v31:
        name, version = "Stage 3 V3.1", "stage3_v31_version"
    elif v3:
        name, version = "Stage 3 V3", "stage3_v3_version"
    else:
        name, version = "Stage 3 Joint", "stage3_joint_version"
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
        if state.get(version) != 1:
            raise ValueError(f"{name} resume requires a {name} checkpoint. Use --init_checkpoint for Stage 2.")
        opts = state["joint_config"]
        _restore(cfg, opts["env"])
        _restore(algo, opts["algorithm"])
        algo.fusion_checkpoint = None
        agent.init_checkpoint = None
    else:
        need_fusion = (cfg.fusion_loco_rewards_enabled or algo.loco_amp_enabled
                       or (algo.walk_teacher == "fusion" and algo.walk_bc_coef > 0))
        state = {}
        if need_fusion:
            path = Path(algo.fusion_checkpoint).expanduser().resolve()
            algo.fusion_checkpoint = str(path)
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        else:
            algo.fusion_checkpoint = None
    cfg.fusion_rewards = state["fusion_contract"]["rewards"] if cfg.fusion_loco_rewards_enabled else {}
    cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions = tuple(cfg.group_fractions)
    if v31:
        # Bind both entry parameters after Hydra and any saved settings have been applied.
        cfg.v3.configure_entry()
        cfg.run_name = "Stage3V31_995D"
    elif v3:
        cfg.run_name = "Stage3V3_995D"
    else:
        cfg.run_name = "Joint995D_EREM" if cfg.erem.enabled else "Joint995D_V2"
    print(f"[{name}] groups={cfg.group_fractions}, EREM={not v3 and cfg.erem.enabled}, "
          f"AMP={algo.loco_amp_enabled}, rewards={len(cfg.fusion_rewards)}, "
          f"walk_teacher={algo.walk_teacher}, group_adv_norm={algo.group_adv_norm}")
