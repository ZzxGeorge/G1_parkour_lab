"""Opt-in Fusion turn/side rewards. No class defaults or Gym registrations are changed."""

from copy import deepcopy

import torch
from isaaclab.managers import RewardTermCfg

from instinctlab.tasks.locomotion.mdp import fusion_rewards

from .omni_loco_amp_env_cfg import _feet


def step_terms(spin_weight=-.12):
    """Fresh selectors per term: robot and contact sensor body indices can differ."""
    turn, side = (.08, .35), (.08, .15, .20)

    def common():
        return dict(command_name="base_velocity", turn_gate=turn, sensor_cfg=_feet("contact_forces"))

    return {
        "loaded_foot_spin": RewardTermCfg(
            func=fusion_rewards.loaded_foot_spin, weight=spin_weight,
            params=dict(**common(), asset_cfg=_feet("robot"), side_gate=side, load_range=(10., 70.),
                        deadzone=.15, cap=1.6),
        ),
        "moving_swing_clearance": RewardTermCfg(
            func=fusion_rewards.moving_swing_clearance, weight=.20,
            params=dict(**common(), asset_cfg=_feet("robot"), side_gate=side, site_offset=(.04, 0., -.035),
                        support_force=30., swing_force=5., min_time=.04, lift_range=(.01, .045),
                        yaw_radius=.08, motion_scale=.25, air_window=(.30, .45),
                        progress_ratio=.5, progress_floor=.05),
        ),
        "turn_flight": RewardTermCfg(
            func=fusion_rewards.turn_flight, weight=-1., params=dict(**common(), minimum_air_time=.06),
        ),
    }


def _match_base(rewards, saved, extra, overrides):
    """Match the original run's scalar settings, keeping explicit Hydra overrides.

    The first Fusion checkpoints predate foot_clearance and used feet_slide=-.25.
    Do not silently introduce either change when measuring the three new terms.
    Never deserialize callables, selectors or other scene settings from a model.
    """
    if not isinstance(saved, dict) or not saved:
        raise ValueError("Step tuning needs fusion_contract.rewards to identify the source reward version.")
    base = vars(rewards)
    unknown = saved.keys() - base.keys() - extra.keys()
    if unknown:
        raise ValueError(f"Source Fusion rewards unavailable in this environment: {sorted(unknown)}")
    explicit = {arg.split("=", 1)[0].lstrip("+~") for arg in overrides}
    for name, term in base.items():
        prefix = "env.rewards." + name
        if term is None:
            continue  # An explicit ablation was already applied by Hydra.
        if name not in saved:
            if name != "foot_clearance":
                raise ValueError(f"Unexpected missing checkpoint reward: {name}")
            if prefix in explicit or any(key.startswith(prefix + ".") for key in explicit):
                print(f"[Fusion] {name} absent in checkpoint, retaining explicit Hydra settings.")
            else:
                print(f"[Fusion] {name} absent in checkpoint, omitting this later term.")
                setattr(rewards, name, None)
            continue
        old = saved[name]
        for param, value in [(None, old["weight"]), *old["params"].items()]:
            key = f"{prefix}.weight" if param is None else f"{prefix}.params.{param}"
            live = term.weight if param is None else term.params.get(param)
            if live == value:
                continue
            if key in explicit or prefix in explicit or (param is not None and prefix + ".params" in explicit):
                print(f"[Fusion] {key}: checkpoint {value!r}, retaining explicit override {live!r}.")
                continue
            if not any(isinstance(live, kind) and isinstance(value, kind)
                       for kind in ((int, float), str, (tuple, list))):
                raise ValueError(f"Incompatible reward field {key}: {live!r} vs {value!r}")
            print(f"[Fusion] {key}: current {live!r}, restoring checkpoint value {value!r}.")
            if param is None:
                term.weight = value
            else:
                term.params[param] = value


def enable_step_tune(env_cfg, *, checkpoint=None, overrides=(), spin_weight=-.12):
    """Run after Hydra and before gym.make. RewardManager enumerates instance attributes."""
    rewards = deepcopy(env_cfg.rewards)
    extra = step_terms(spin_weight)
    if any(hasattr(rewards, name) for name in extra):
        raise ValueError("Fusion step rewards already configured.")
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("fusion_method") != "g1_amp_fusion_v1":
            raise ValueError("Step tuning requires a Fusion checkpoint.")
        _match_base(rewards, state["fusion_contract"].get("rewards"), extra, overrides)
    if rewards.foot_clearance_reward is not None and rewards.foot_clearance_reward.weight:
        raise ValueError("Keep env.rewards.foot_clearance_reward.weight=0.0 for Fusion step tuning.")
    for name, term in extra.items():
        setattr(rewards, name, term)
    env_cfg.rewards = rewards
    print("[Fusion] Step tuning enabled:", {k: v.weight for k, v in extra.items()})
