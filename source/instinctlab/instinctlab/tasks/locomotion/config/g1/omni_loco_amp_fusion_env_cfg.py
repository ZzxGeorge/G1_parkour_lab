"""G1 Fusion teacher. Keep the deployed interface, isolate the training task."""

import math

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from instinct_rl.amp_features import AMP_POLICY_TERMS, G1_JOINT_ORDER, validate_front_scan
from instinct_rl.amp_fusion.features import ENDPOINT_BODIES, STATE_DIM, policy_state
from instinctlab.assets.unitree_g1 import beyondmimic_g1_29dof_actuators
from instinctlab.envs import InstinctRlEnv
from instinctlab.tasks.locomotion.mdp import fusion_rewards
from instinctlab.tasks.locomotion.mdp.amp_commands import COMMAND_RANGES
from instinctlab.tasks.locomotion.mdp.fusion_commands import FusionVelocityCommand, FusionVelocityCommandCfg
from instinctlab.tasks.locomotion.mdp.fusion_rsi import FusionReferenceReset

from .omni_loco_amp_env_cfg import (
    AmpPlayObservationsCfg, AmpSceneCfg, G1OmniLocoAmpEnvCfg, G1OmniLocoAmpRewardsCfg, _feet,
)


@configclass
class FusionCommandsCfg:
    base_velocity = FusionVelocityCommandCfg(
        asset_name="robot", rel_standing_envs=.15, rel_heading_envs=0., heading_command=False,
        heading_control_stiffness=.5, debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_RANGES[0], lin_vel_y=COMMAND_RANGES[1], ang_vel_z=COMMAND_RANGES[2],
        ),
    )


def fusion_state(env, asset_cfg):
    return policy_state(env.scene[asset_cfg.name].data, asset_cfg.body_ids)


@configclass
class FusionStateCfg(ObsGroup):
    state = ObsTerm(func=fusion_state, params={"asset_cfg": SceneEntityCfg(
        "robot", body_names=list(ENDPOINT_BODIES), preserve_order=True,
    )})
    # Raw command is for attribution only. D gets only the state term.
    command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class FusionObservationsCfg(AmpPlayObservationsCfg):
    fusion_amp: FusionStateCfg = FusionStateCfg()


@configclass
class FusionRewardsCfg(G1OmniLocoAmpRewardsCfg):
    """Override only Fusion tracking and foot terms, leaving CmdV4 intact."""

    track_lin_vel_xy_exp = RewTerm(
        func=fusion_rewards.dual_speed_tracking, weight=1.5,
        params={"command_name": "base_velocity", "narrow_std": .35, "broad_std": .50},
    )
    feet_slide = G1OmniLocoAmpRewardsCfg().feet_slide.replace(weight=-.30)
    # The old positive single-support bonus stays off. The new negative term
    # uses the G1 left_foot/right_foot sites from unitree_rl_mjlab's g1.xml.
    foot_clearance_reward = G1OmniLocoAmpRewardsCfg().foot_clearance_reward.replace(weight=0.)
    foot_clearance = RewTerm(
        func=fusion_rewards.feet_clearance, weight=-1.,
        params={"asset_cfg": _feet("robot"), "command_name": "base_velocity",
                "target_height": .10, "command_threshold": .10, "site_offset": (.04, 0., -.035)},
    )
    flight_low_speed = RewTerm(
        func=fusion_rewards.flight_low_speed, weight=-1.,
        params={"command_name": "base_velocity", "sensor_cfg": _feet("contact_forces"),
                "speed_range": (.10, .75), "yaw_limit": .35, "minimum_air_time": .06},
    )


@configclass
class G1OmniLocoAmpFusionEnvCfg(G1OmniLocoAmpEnvCfg):
    commands: FusionCommandsCfg = FusionCommandsCfg()
    observations: FusionObservationsCfg = FusionObservationsCfg()
    rewards: FusionRewardsCfg = FusionRewardsCfg()
    rsi_probability: float = .5
    rsi_speed_tolerances: tuple[float, float] = (.10, .20)
    rsi_yaw_tolerances: tuple[float, float] = (.20, .35)
    rsi_mix_candidates: int = 64
    # The legacy monitor uses the next observation's command on a switch.
    # Fusion aggregates transitions against the consumed command in the learner.
    monitors: dict = {}

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "G1OmniLocoAMP_Fusion_v1"


@configclass
class G1OmniLocoAmpFusionPlayEnvCfg(G1OmniLocoAmpFusionEnvCfg):
    rsi_probability: float = 0.0
    scene: AmpSceneCfg = AmpSceneCfg(num_envs=1, env_spacing=2.5)
    observations: AmpPlayObservationsCfg = AmpPlayObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.sequence_fraction = 0.
        # Isaac Lab draws the target velocity in green and actual velocity in blue.
        self.commands.base_velocity.debug_vis = True
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.viewer.origin_type = "world"
        self.viewer.eye = (4., -6., 3.)
        self.viewer.lookat = (0., 0., 1.)


class G1OmniLocoAmpFusionEnv(InstinctRlEnv):
    """Use native manager reset ordering, without the two-frame AMP runtime."""

    def load_managers(self):
        super().load_managers()
        self._validate_fusion_contract()
        self._first_action_step = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.fusion_reset_generation = torch.zeros_like(self._first_action_step)
        self.fusion_rsi = FusionReferenceReset(self.cfg.rsi_probability, self.cfg.rsi_speed_tolerances,
                                               self.cfg.rsi_yaw_tolerances, self.cfg.rsi_mix_candidates)

    @property
    def amp_first_action(self):
        return self._first_action_step == self.common_step_counter

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.fusion_reset_generation[env_ids] += 1
        self._first_action_step[env_ids] = self.common_step_counter + 1
        if self.fusion_rsi.motions is not None:
            self.fusion_rsi.apply(self.scene, env_ids, self.command_manager.get_term("base_velocity"))

    def _validate_fusion_contract(self):
        obs = self.observation_manager

        def terms(group):
            dims = [math.prod(dim) for dim in obs.group_obs_term_dim[group]]
            return tuple(zip(obs.active_terms[group], dims, strict=True))

        if terms("policy") != AMP_POLICY_TERMS or terms("critic") != (
            ("base_lin_vel", 3), ("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3),
            ("joint_pos", 29), ("joint_vel", 29), ("actions", 29),
        ):
            raise RuntimeError("Fusion requires the ordered 368-D actor and 99-D critic interfaces")
        scanner = self.scene.sensors["height_scanner"]
        if (not scanner.cfg.prim_path.endswith("/Robot/torso_link") or scanner.cfg.ray_alignment != "yaw"
                or scanner.data.ray_hits_w.shape[1] != AMP_POLICY_TERMS[0][1]):
            raise RuntimeError("Fusion requires 272 forward rays in torso yaw")
        validate_front_scan(scanner.ray_starts[0])
        if self.cfg.sim.dt != .005 or self.cfg.decimation != 4 or not math.isclose(self.step_dt, .02):
            raise RuntimeError("Fusion requires 50 Hz control with four simulation substeps")
        term = self.command_manager.get_term("base_velocity")
        cmd = self.cfg.commands.base_velocity
        ranges = (cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z)
        if (not isinstance(term, FusionVelocityCommand) or tuple(map(tuple, ranges)) != COMMAND_RANGES
                or cmd.heading_command or cmd.rel_heading_envs or self.curriculum_manager.active_terms):
            raise RuntimeError("Fusion requires body-frame commands and a single command curriculum")
        if isinstance(self.cfg, G1OmniLocoAmpFusionPlayEnvCfg):
            if self.cfg.rsi_probability or cmd.sequence_fraction or "fusion_amp" in obs.active_terms:
                raise RuntimeError("Fusion Play cannot use RSI, sequences or discriminator observations")
        elif terms("fusion_amp") != (("state", STATE_DIM), ("command", 3)):
            raise RuntimeError("Fusion requires a clean, ordered state and command")
        else:
            features = self.cfg.observations.fusion_amp
            endpoints = features.state.params["asset_cfg"]
            if (features.enable_corruption or not endpoints.preserve_order
                    or tuple(endpoints.body_names) != ENDPOINT_BODIES):
                raise RuntimeError("Fusion requires ordered wrist and ankle origins without noise")
        if not self.cfg.scene.contact_forces.track_air_time:
            raise RuntimeError("Fusion requires per-foot contact timers")
        actuators = self.cfg.scene.robot.actuators
        if tuple(actuators) != tuple(beyondmimic_g1_29dof_actuators) or any(
            actuators[name].to_dict() != spec.to_dict() for name, spec in beyondmimic_g1_29dof_actuators.items()
        ):
            raise RuntimeError("Fusion requires the Rev10 BeyondMimic actuators")
        self._probe_actions()
        print("[Fusion PASS] G1 actor=368, critic=99, action=29, scale=1.0, front_rays=272, control=50 Hz")

    def _probe_actions(self):
        robot = self.scene["robot"]
        action = self.action_manager.get_term("joint_pos")
        if (self.action_manager.total_action_dim != len(G1_JOINT_ORDER) or tuple(action._joint_names) != G1_JOINT_ORDER
                or tuple(robot.joint_names) != G1_JOINT_ORDER):
            raise RuntimeError("Fusion expected canonical 29-DoF G1 joint order")
        offset = robot.data.default_joint_pos[:, action._joint_ids]
        if (not action.cfg.use_default_offset or action.cfg.clip is not None
                or not torch.all(torch.as_tensor(action._scale) == 1.) or not torch.allclose(action._offset, offset)):
            raise RuntimeError("Fusion expected unit scale, no action clipping and default joint offsets")
        # Test all 58 signed basis vectors, even in single-environment Play.
        probe = torch.zeros_like(action.raw_actions)
        basis = torch.eye(len(G1_JOINT_ORDER), device=probe.device, dtype=probe.dtype) * .1
        for rows in torch.cat((basis, -basis)).split(self.num_envs):
            probe.zero_()
            probe[:len(rows)] = rows
            action.process_actions(probe)
            if not torch.allclose(action.processed_actions, offset + probe, atol=1e-6, rtol=0.):
                raise RuntimeError("Fusion signed joint action probe failed")
        action.process_actions(probe.zero_())
        if not torch.allclose(action.processed_actions, offset, atol=1e-6, rtol=0.):
            raise RuntimeError("Fusion zero action must map to the default pose")
