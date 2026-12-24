"""Bind checkpoint-dependent Stage 3 options before constructing Isaac managers."""

from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch


def environment_options(cfg):
    # Persist plain values only. No manager configs, devices, paths or simulator objects.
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
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
        if state.get("stage3_joint_version") != 1:
            raise ValueError("Stage 3 Joint resume requires a joint checkpoint. Use --init_checkpoint for Stage 2.")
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
    cfg.run_name = "Joint995D_EREM" if cfg.erem.enabled else "Joint995D_V2"
    print(f"[Stage 3 Joint] groups={cfg.group_fractions}, EREM={cfg.erem.enabled}, "
          f"AMP={algo.loco_amp_enabled}, rewards={len(cfg.fusion_rewards)}, "
          f"walk_teacher={algo.walk_teacher}, group_adv_norm={algo.group_adv_norm}")
