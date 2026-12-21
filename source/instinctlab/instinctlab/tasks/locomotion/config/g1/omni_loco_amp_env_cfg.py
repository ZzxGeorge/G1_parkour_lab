"""Independent G1 AMP locomotion environment and its inference configuration."""

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg, mdp
from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import instinctlab.envs.mdp as instinct_mdp
import instinctlab.tasks.locomotion.mdp as locomotion_mdp
from instinct_rl.amp_features import AMP_POLICY_DIM, AMP_POLICY_TERMS as POLICY_TERMS
from instinct_rl.amp_features import ENDPOINT_BODIES, G1_JOINT_ORDER, disc_frame, validate_front_scan
from instinctlab.assets.unitree_g1 import G1_29DOF_REV10_PELVIS_CFG, beyondmimic_g1_29dof_actuators
from instinctlab.envs import InstinctRlEnv
from instinctlab.monitors import MonitorTermCfg
from instinctlab.tasks.locomotion.mdp import amp_rewards
from instinctlab.tasks.locomotion.mdp.amp_commands import (
    COMMAND_RANGES, GROUP_PROBABILITIES, AmpVelocityCommand, AmpVelocityCommandCfg,
)
from instinctlab.tasks.locomotion.mdp.amp_rsi import AmpReferenceReset


@configclass
class AmpSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1, debug_vis=False,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0,
        ),
    )
    robot = G1_29DOF_REV10_PELVIS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    # GridPattern is centred and includes both endpoints. Shift the 1.5 m
    # strip by half its length in torso yaw coordinates to keep x >= 0.
    height_scanner = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        update_period=0.02,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.75, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.5, 1.6), ordering="xy"),
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )


@configclass
class AmpActionsCfg:
    joint_pos = instinct_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True,
    )


@configclass
class AmpCommandsCfg:
    base_velocity = AmpVelocityCommandCfg(
        asset_name="robot",
        rel_standing_envs=0.15, rel_heading_envs=0.0, heading_command=False,
        heading_control_stiffness=0.5, debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_RANGES[0], lin_vel_y=COMMAND_RANGES[1],
            ang_vel_z=COMMAND_RANGES[2],
        ),
    )


@configclass
class AmpPolicyCfg(ObsGroup):
    height_scan = ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0),
    )
    velocity_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    projected_gravity = ObsTerm(func=instinct_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    base_ang_vel = ObsTerm(func=instinct_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action = ObsTerm(func=instinct_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = False


@configclass
class AmpCriticCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=instinct_mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=instinct_mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel)
    actions = ObsTerm(func=instinct_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


def amp_state(env, asset_cfg):
    return disc_frame(env.scene[asset_cfg.name].data, asset_cfg.body_ids)


@configclass
class AmpObservationsCfg(ObsGroup):
    # Keep the command for curriculum logging only. D sees two 70-D poses.
    state = ObsTerm(func=amp_state, params={"asset_cfg": SceneEntityCfg(
        "robot", body_names=list(ENDPOINT_BODIES), preserve_order=True,
    )})
    command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class AmpPlayObservationsCfg:
    policy: AmpPolicyCfg = AmpPolicyCfg()
    critic: AmpCriticCfg = AmpCriticCfg()


@configclass
class OmniLocoAmpObservationsCfg(AmpPlayObservationsCfg):
    amp: AmpObservationsCfg = AmpObservationsCfg()


def _feet(entity):
    # SceneEntityCfg is resolved in place. Always give each reward its own copy.
    return SceneEntityCfg(entity, body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)


def _joints(*names):
    # Only waist joints lack a left/right prefix on Rev10.
    patterns = [f"{name}_joint" if name.startswith("waist_") else f"(left|right)_{name}_joint" for name in names]
    return SceneEntityCfg("robot", joint_names=patterns)


def _idle(*names, pose_scale=1.0):
    return {"asset_cfg": _joints(*names), "command_name": "base_velocity",
            "threshold": 0.1, "pose_scale": pose_scale}


@configclass
class G1OmniLocoAmpRewardsCfg:
    """G1 adaptation of 24 non-periodic TienKung-Lab walking terms, plus foot clearance.

    See the Stage 1A report for the Rev10 geometry and WalkandRun statistics.
    """

    track_lin_vel_xy_exp = RewTerm(
        func=amp_rewards.track_lin_vel_xy_yaw_frame_exp, weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=amp_rewards.track_ang_vel_z_world_exp, weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=amp_rewards.joint_power, weight=-1.0e-3)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=amp_rewards.action_rate_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
            ".*_knee_link", ".*_shoulder_roll_link", ".*_elbow_link", "pelvis",
            "torso_link", ".*_wrist_.*_link",
        ]), "threshold": 1.0},
    )
    # The G1 waist has three DoFs. Stabilize torso and pelvis independently.
    body_orientation_l2 = RewTerm(
        func=amp_rewards.body_orientation_l2, weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    termination_penalty = RewTerm(func=amp_rewards.termination_penalty, weight=-200.0)
    feet_slide = RewTerm(
        func=amp_rewards.feet_slide, weight=-0.25,
        params={"asset_cfg": _feet("robot"), "sensor_cfg": _feet("contact_forces")},
    )
    feet_force = RewTerm(
        func=amp_rewards.excess_foot_load, weight=-0.003,
        params={"sensor_cfg": _feet("contact_forces"), "threshold": 500.0, "cap": 400.0},
    )
    feet_too_near = RewTerm(
        func=amp_rewards.feet_too_near, weight=-2.0,
        params={"asset_cfg": _feet("robot"), "threshold": 0.16},
    )
    feet_stumble = RewTerm(
        func=amp_rewards.feet_stumble, weight=-2.0, params={"sensor_cfg": _feet("contact_forces")},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)

    # Cover all 29 joints once at rest. Do not pull the knees back to the
    # bent 0.669 rad spawn pose. A scaled leg pose keeps the sole nearly flat.
    joint_deviation_hip = RewTerm(
        func=amp_rewards.idle_posture, weight=-0.15,
        params=_idle("hip_yaw", "hip_roll", "waist_yaw", "waist_roll", "waist_pitch"),
    )
    joint_deviation_arms = RewTerm(
        func=amp_rewards.idle_posture, weight=-0.10,
        params=_idle("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                     "wrist_roll", "wrist_pitch", "wrist_yaw"),
    )
    joint_deviation_legs = RewTerm(
        func=amp_rewards.idle_posture, weight=-0.05,
        params=_idle("hip_pitch", "knee", "ankle_pitch", "ankle_roll", pose_scale=0.42),
    )
    # Four 50 Nm ankle drives: -mean((torque / 50)**2).
    ankle_torque = RewTerm(
        func=mdp.joint_torques_l2, weight=-0.0001, params={"asset_cfg": _joints("ankle_pitch", "ankle_roll")},
    )
    ankle_action = RewTerm(
        func=amp_rewards.joint_action_l1, weight=-0.001, params={"asset_cfg": _joints("ankle_pitch", "ankle_roll")},
    )
    # Keep room for lateral balance and turning in the unit-scale G1 action space.
    hip_roll_action = RewTerm(
        func=amp_rewards.joint_action_l1, weight=-0.30, params={"asset_cfg": _joints("hip_roll")},
    )
    hip_yaw_action = RewTerm(
        func=amp_rewards.joint_action_l1, weight=-0.20, params={"asset_cfg": _joints("hip_yaw")},
    )
    # A neutral band covers forward walking and standing. Let the feet
    # reposition during lateral steps and turns without imposing a fixed width.
    feet_y_distance = RewTerm(
        func=amp_rewards.feet_y_distance, weight=-2.0,
        params={"asset_cfg": _feet("robot"), "command_name": "base_velocity",
                "minimum": 0.15, "maximum": 0.25, "lateral_threshold": 0.1, "yaw_threshold": 0.35},
    )
    # Relative ankle height during single support. Flight and double support
    # earn nothing; the speed factor also suppresses a stationary raised foot.
    foot_clearance_reward = RewTerm(
        func=locomotion_mdp.foot_clearance_reward, weight=0.5,
        params={"asset_cfg": _feet("robot"), "sensor_cfg": _feet("contact_forces"),
                "command_name": "base_velocity", "target_height": 0.08, "std": 0.05, "tanh_mult": 2.0},
    )


@configclass
class AmpTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
                "torso_link", ".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*", ".*_hip_.*", ".*_knee_.*",
            ]),
            "threshold": 1.0,
        },
    )


@configclass
class AmpEventsCfg:
    """Match existing evaluation initial states and training perturbations."""

    physics_material = Event(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.25, 0.8), "dynamic_friction_range": (0.2, 0.6),
                "restitution_range": (0.0, 0.8), "num_buckets": 64},
    )
    add_base_mass = Event(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-5.0, 5.0), "operation": "add"},
    )
    base_external_force_torque = Event(
        func=mdp.apply_external_force_torque, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "force_range": (0.0, 0.0), "torque_range": (0.0, 0.0)},
    )
    reset_base = Event(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.1, 0.1),
                "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = Event(
        func=mdp.reset_joints_by_scale, mode="reset",
        params={"position_range": (0.8, 1.2), "velocity_range": (-1.0, 1.0)},
    )
    push_robot = Event(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class AmpMonitorsCfg:
    tracking = MonitorTermCfg(func=locomotion_mdp.LocoTrackingMonitorTerm)


@configclass
class G1OmniLocoAmpEnvCfg(ManagerBasedRLEnvCfg):
    rsi_probability: float = 0.5
    scene: AmpSceneCfg = AmpSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: AmpActionsCfg = AmpActionsCfg()
    commands: AmpCommandsCfg = AmpCommandsCfg()
    observations: OmniLocoAmpObservationsCfg = OmniLocoAmpObservationsCfg()
    rewards: G1OmniLocoAmpRewardsCfg = G1OmniLocoAmpRewardsCfg()
    terminations: AmpTerminationsCfg = AmpTerminationsCfg()
    events: AmpEventsCfg = AmpEventsCfg()
    curriculum: dict = {}
    monitors: AmpMonitorsCfg = AmpMonitorsCfg()
    viewer: ViewerCfg = ViewerCfg(
        eye=(2.0, 2.0, 0.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_root", asset_name="robot",
    )

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.run_name = "G1OmniLocoAMP_TK24_Front_CmdV4_Clearance_RSI"


@configclass
class G1OmniLocoAmpPlayEnvCfg(G1OmniLocoAmpEnvCfg):
    """Same task rewards with no discriminator features or random pushes."""

    rsi_probability: float = 0.0
    scene: AmpSceneCfg = AmpSceneCfg(num_envs=1, env_spacing=2.5)
    observations: AmpPlayObservationsCfg = AmpPlayObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.viewer.origin_type = "world"
        self.viewer.eye = (4.0, -6.0, 3.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)


class G1OmniLocoAmpEnv(InstinctRlEnv):
    """Validate the forward-only AMP teacher independently of the baseline."""

    def load_managers(self):
        super().load_managers()
        self._validate_teacher_contract()
        self.amp_rsi = AmpReferenceReset(self.cfg.rsi_probability)
        # Initial episode lengths can be randomized. Track the first action by
        # global step so that only the environments just reset skip action rate.
        self._first_action_step = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def amp_first_action(self):
        return self._first_action_step == self.common_step_counter

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._first_action_step[env_ids] = self.common_step_counter + 1
        # Run after ordinary root/joint randomization and before observations.
        self.amp_rsi.apply(self.scene, env_ids, self.command_manager.get_command("base_velocity"))

    def _validate_teacher_contract(self):
        obs = self.observation_manager
        dims = tuple(math.prod(dim) for dim in obs.group_obs_term_dim["policy"])
        terms = tuple(zip(obs.active_terms["policy"], dims, strict=True))
        scanner = self.scene.sensors["height_scanner"]
        if terms != POLICY_TERMS or scanner.data.ray_hits_w.shape[1] != POLICY_TERMS[0][1]:
            raise RuntimeError(f"AMP teacher requires ordered observations {POLICY_TERMS}, got {terms}")
        if not scanner.cfg.prim_path.endswith("/Robot/torso_link") or scanner.cfg.ray_alignment != "yaw":
            raise RuntimeError("AMP height scan must follow the torso yaw.")
        validate_front_scan(scanner.ray_starts[0])
        if sum(math.prod(dim) for dim in obs.group_obs_term_dim["critic"]) != 99:
            raise RuntimeError("AMP teacher requires a 99-D critic.")
        if self.cfg.sim.dt != 0.005 or self.cfg.decimation != 4 or not math.isclose(self.step_dt, 0.02):
            raise RuntimeError("AMP state pairs require a 50 Hz control loop with decimation 4.")
        cmd = self.cfg.commands.base_velocity
        ranges = (cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z)
        if (not isinstance(self.command_manager.get_term("base_velocity"), AmpVelocityCommand)
                or tuple(map(tuple, ranges)) != COMMAND_RANGES
                or tuple(cmd.group_probabilities) != GROUP_PROBABILITIES
                or tuple(cmd.resampling_time_range) != (5.0, 10.0)
                or tuple(cmd.final_resampling_time_range) != (2.0, 5.0)
                or cmd.heading_command or cmd.rel_heading_envs != 0 or not math.isclose(cmd.rel_standing_envs, 0.15)
                or self.curriculum_manager.active_terms):
            raise RuntimeError("Unexpected AMP teacher command distribution or curriculum.")
        print(f"[AMP commands] groups={cmd.group_probabilities}, linear hold "
              f"{cmd.resampling_time_range} -> {cmd.final_resampling_time_range} s over {cmd.curriculum_steps} steps")
        actuators = self.cfg.scene.robot.actuators
        if tuple(actuators) != tuple(beyondmimic_g1_29dof_actuators) or any(
            actuators[name].to_dict() != expected.to_dict() for name, expected in beyondmimic_g1_29dof_actuators.items()
        ):
            raise RuntimeError("AMP teacher requires the G1 29-DoF BeyondMimic actuators.")

        robot = self.scene["robot"]
        action = self.action_manager.get_term("joint_pos")
        if (self.action_manager.total_action_dim != 29 or tuple(action._joint_names) != G1_JOINT_ORDER
                or tuple(robot.joint_names) != G1_JOINT_ORDER):
            raise RuntimeError("AMP joint state and action order must match the 29-DoF teacher contract.")
        offset = robot.data.default_joint_pos[:, action._joint_ids]
        scale = torch.as_tensor(action._scale)
        if (not action.cfg.use_default_offset or action.cfg.clip is not None
                or not torch.allclose(scale, torch.ones_like(scale))
                or not isinstance(action._offset, torch.Tensor) or not torch.allclose(action._offset, offset)):
            raise RuntimeError("AMP requires unclipped joint targets with unit scale and default posture offset.")

        # One-time functional probes also cover Play with fewer than 29 environments.
        probe = torch.zeros_like(action.raw_actions)
        basis = torch.eye(29, device=probe.device, dtype=probe.dtype) * 0.1
        for rows in basis.split(self.num_envs):
            probe.zero_()
            probe[:len(rows)] = rows
            for signed in (probe, -probe):
                action.process_actions(signed)
                if not torch.allclose(action.processed_actions, offset + signed, atol=1e-6, rtol=0.0):
                    raise RuntimeError("AMP teacher joint action probe failed.")
        action.process_actions(probe.zero_())
        if not torch.allclose(action.processed_actions, offset, atol=1e-6, rtol=0.0):
            raise RuntimeError("AMP zero action does not map to the default pose.")
        print(f"[A1 PASS] G1 AMP teacher policy={AMP_POLICY_DIM}, front_rays={POLICY_TERMS[0][1]}, "
              "critic=99, action=29, scale=1.0, control=50 Hz")
