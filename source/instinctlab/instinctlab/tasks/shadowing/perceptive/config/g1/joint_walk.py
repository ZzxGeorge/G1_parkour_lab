"""Stage 3 continuous walking rates. The transition task owns mixing, events and dt."""

from types import SimpleNamespace

import torch
from isaaclab.managers import SceneEntityCfg

from instinctlab.tasks.locomotion.config.g1.fusion_step_tune import step_terms
from instinctlab.tasks.locomotion.config.g1.omni_loco_amp_fusion_env_cfg import FusionRewardsCfg
from instinctlab.tasks.locomotion.mdp import fusion_rewards


_TRACKING = ("track_lin_vel_xy_exp", "track_ang_vel_z_exp")


class _SupportScene:
    """Local view for Fusion foot sites. Never move the real scene or its ray origins."""

    def __init__(self, scene):
        self._scene = scene
        self.sensors = scene.sensors
        self.env_origins = scene.env_origins.clone()

    def __getitem__(self, name):
        return self._scene[name]


def _restore_terms(scene, saved):
    """Only take weights and plain parameters from the run. Resolve entity IDs once."""
    terms = {**vars(FusionRewardsCfg()), **step_terms()}
    for name, spec in saved.items():
        if name not in terms:
            raise ValueError(f"Unknown Fusion reward in checkpoint: {name}")
        term = terms[name]
        term.weight = float(spec["weight"])
        for key, value in spec.get("params", {}).items():
            current = term.params.get(key)
            if current is None or isinstance(current, SceneEntityCfg):
                raise ValueError(f"Invalid Fusion reward parameter: {name}.{key}")
            term.params[key] = value

    # Height and low-speed diagnostics also run in reward ablations.
    active = {k for k in saved if terms[k].weight and k != "termination_penalty"}
    if "foot_clearance_reward" in active and "foot_clearance" in active:
        raise ValueError("Fusion cannot use both the legacy and site clearance rewards.")
    for name in active | {"foot_clearance", "flight_low_speed"}:
        for selector in terms[name].params.values():
            if isinstance(selector, SceneEntityCfg):
                selector.resolve(scene)
                # Torch converts Python index lists on every call. Cache multi-index
                # tensors on the simulation device, retaining scalar indices for torso.
                for key in ("body_ids", "joint_ids"):
                    ids = getattr(selector, key)
                    if isinstance(ids, list) and len(ids) > 1:
                        setattr(selector, key, torch.as_tensor(ids, device=scene.env_origins.device))
    return terms, {key: terms[key] for key in saved if key in active}


class JointWalk:
    """Evaluate the checkpoint's Fusion task terms without another reward manager."""

    def __init__(self, env, rewards_contract, enabled):
        scene = env.scene
        if not scene.sensors["contact_forces"].cfg.track_air_time:
            raise ValueError("Joint walking needs contact timers on contact_forces.")
        if enabled and not rewards_contract:
            raise ValueError("Joint walking needs fusion_contract.rewards from the Fusion checkpoint.")
        terms, active = _restore_terms(scene, rewards_contract or {})
        # Use Fusion's original functions, including the ankle rotation contribution
        # to site velocity. Only this private reward view sees the local support plane.
        self.view = SimpleNamespace(scene=_SupportScene(scene), action_manager=env.action_manager,
                                    command_manager=env.command_manager, step_dt=env.step_dt)
        self.terms = active if enabled else {}
        self.weights = {name: term.weight for name, term in self.terms.items()}
        self.site = terms["foot_clearance"].params
        self.flight = terms["flight_low_speed"].params
        self.torso = scene["robot"].body_names.index("torso_link")
        # The tuned Fusion terms expose quantities already computed this tick.
        swing = self.terms.get("moving_swing_clearance")
        if swing and tuple(swing.params["site_offset"]) == tuple(self.site["site_offset"]):
            self.view.fusion_step_diagnostics = {}
        if enabled:
            print("[Stage 3] Fusion continuous weights before dt and phase gating:", self.weights)

    @torch.no_grad()
    def __call__(self, support_z, first, progress, *, gate_bonuses=False, adjust=None):
        """Joint scales tracking by progress. V3 gates positive terms by gait validity only."""
        view = self.view
        view.amp_first_action = first
        view.scene.env_origins[:, 2].copy_(support_z)
        signals = getattr(view, "fusion_step_diagnostics", {})
        signals.clear()
        total = torch.zeros_like(support_z)
        for name, term in self.terms.items():
            rate = term.func(view, **term.params)
            if adjust is not None:
                rate = adjust(name, term.params, rate)
            if name in _TRACKING or (gate_bonuses and term.weight > 0.):
                rate = rate * progress
            total.add_(rate, alpha=term.weight)
        return total, self._diagnostics(signals)

    def _diagnostics(self, signals):
        """Physical units. Use the same samples even if the Fusion reward is disabled."""
        env = self.view
        data = env.scene["robot"].data
        sensor = env.scene.sensors["contact_forces"].data
        # Both selectors are ordered left/right, with separate sensor and link indices.
        feet = self.site["asset_cfg"]
        ids = self.flight["sensor_cfg"].body_ids
        loaded = sensor.net_forces_w[:, ids, 2] >= 30.
        count = loaded.sum(dim=1)
        slide = data.body_lin_vel_w[:, feet.body_ids, :2].norm(dim=-1)
        spin = signals.get("foot_omega_z")
        if spin is None:
            spin = data.body_link_vel_w[:, feet.body_ids, 5]
        heights = signals.get("site_z")
        if heights is None:
            heights, _ = fusion_rewards.foot_site_kinematics(env, feet, self.site["site_offset"])
        q = data.body_link_quat_w[:, self.torso]
        tilt = (1. - 2. * q[:, 1:3].square().sum(dim=1)).clamp(-1., 1.).acos().rad2deg()
        command = env.command_manager.get_command(self.flight["command_name"])
        speed = command[:, :2].norm(dim=1)
        lo, hi = self.flight["speed_range"]
        slow = (speed >= lo) & (speed <= hi) & (command[:, 2].abs() < self.flight["yaw_limit"])
        flight = (sensor.current_air_time[:, ids] > self.flight["minimum_air_time"]).all(dim=1)
        return dict(loaded=count > 0, slide=(slide * loaded).sum(1) / count.clamp_min(1),
                    spin=(spin.abs() * loaded).sum(1) / count.clamp_min(1), clearance=heights.amax(1),
                    tilt=tilt, low_speed=slow, low_flight=slow & flight)
