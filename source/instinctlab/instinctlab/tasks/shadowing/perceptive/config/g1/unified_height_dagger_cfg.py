"""Stage II: route-balanced Loco/Climb58 DAgger with optional student history.

Both experts are trained on the pelvis-root Rev10 G1. The route and privileged
reference observations exist only in training observation groups.
"""

from __future__ import annotations

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.utils.math as math_utils
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns
from isaaclab.utils import configclass

import instinctlab.envs.mdp as instinct_mdp
from instinctlab.assets.unitree_g1 import G1_29DOF_REV10_PELVIS_CFG
from instinctlab.envs import InstinctRlEnv
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    LocoTeacherPolicyObsCfg,
    OMNI_LOCO_COMMAND_RANGES,
    OMNI_LOCO_OBSERVATION_DIMS,
    OMNI_LOCO_OBSERVATION_TERMS,
)
from instinctlab.tasks.shadowing.perceptive import perceptive_env_cfg as perceptual_cfg

from . import perceptive_parkour_cfg as climb_cfg
from . import perceptive_vault_cfg as vault_cfg
from .perceptive_vault_vae_distill_cfg import distillation_loss_mask


# 教师路由编号，LOCO 为 0，VAULT 为 1
LOCO_ROUTE = 0
VAULT_ROUTE = 1
UNIFIED_HEIGHT_SCAN_DIM = 527
CLIMB58_PLAY_APPROACH_EXTRA_DISTANCE_M = 0.5
CLIMB58_PLAY_APPROACH_BOX_LENGTH_M = 5.0
CLIMB58_FOCUS_FRACTION_RANGE = (0.74, 0.80)

# The right-leg-leading clip lasts 363 / 60 = 6.05 s. Each window receives
# one quarter of Climb58 resets; the realized frame mix can differ because
# later starts have shorter episodes and the student may terminate early.
CLIMB58_START_FRACTION_MIXTURE = [
    (0.12, 0.35, 0.25),  # approach
    (0.35, 0.55, 0.25),  # mount
    (0.55, 0.70, 0.25),  # stand on the box
    (0.70, 0.82, 0.25),  # prepare to descend
]


# 返回每个并行环境是否属于 Vault
def _vault_route(env) -> torch.Tensor:
    """Fixed 50/50 partition; every episode retains its assigned teacher."""
    return torch.arange(env.num_envs, device=env.device) >= env.num_envs // 2


def teacher_route(env) -> torch.Tensor:
    return _vault_route(env).to(torch.float32).unsqueeze(-1)


def teacher_valid_mask(env) -> torch.Tensor:
    # Keep the full Climb58 motion. Reject states too far from the tracking
    # teacher's reference; this mask never enters the actor input.
    vault_valid = distillation_loss_mask(env)
    return torch.where(_vault_route(env).unsqueeze(-1), vault_valid, torch.ones_like(vault_valid))


def teacher_loss_weight(env, focus_loss_weight: float = 1.0) -> torch.Tensor:
    """Optionally weight the pre-descent interval using training-only clip time."""
    weights = torch.ones(env.num_envs, 1, device=env.device)
    if focus_loss_weight == 1.0:
        return weights
    vault_ids = torch.arange(env.num_envs // 2, env.num_envs, device=env.device)
    motion_reference = env.scene["motion_reference"]
    motion_buffer = motion_reference.motion_buffers[climb_cfg.vault_motion.MOTION_NAME]
    assigned_ids = motion_buffer.env_ids_to_assigned_ids(vault_ids).to(motion_buffer.buffer_device)
    absolute_time_s = (
        motion_buffer._motion_buffer_start_time_s[assigned_ids]
        + motion_reference._timestamp[vault_ids].to(motion_buffer.buffer_device)
    )
    clip_fraction = absolute_time_s / motion_buffer.complete_motion_lengths[assigned_ids]
    focus = (
        (clip_fraction >= CLIMB58_FOCUS_FRACTION_RANGE[0])
        & (clip_fraction < CLIMB58_FOCUS_FRACTION_RANGE[1])
    )
    weights[vault_ids, 0] = (
        1.0 + focus.to(clip_fraction.dtype) * (focus_loss_weight - 1.0)
    ).to(env.device)
    return weights

# Loco uses its sampled command; Climb58 keeps [1, 0, 0] across the whole clip.
def unified_velocity_command(env) -> torch.Tensor:
    loco_command = mdp.generated_commands(env, "base_velocity")
    vault_command = torch.zeros_like(loco_command)
    vault_command[:, 0] = 1.0
    return torch.where(_vault_route(env).unsqueeze(-1), vault_command, loco_command)

# 重置机器人
# Loco 路由从默认姿态附近随机初始化位置、朝向和关节
# Vault 路由沿用基于 motion reference 的重置方式
def reset_stage2_robot(env, env_ids: torch.Tensor, vault_reset_params: dict):
    """Start flat episodes from the default pose and Vault episodes from the clip."""
    vault_ids = env_ids[env_ids >= env.num_envs // 2]
    loco_ids = env_ids[env_ids < env.num_envs // 2]
    if loco_ids.numel():
        mdp.reset_root_state_uniform(
            env,
            loco_ids,
            pose_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            velocity_range={"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.3, 0.3)},
            asset_cfg=SceneEntityCfg("robot"),
        )
        mdp.reset_joints_by_scale(
            env,
            loco_ids,
            position_range=(0.9, 1.1),
            velocity_range=(-0.2, 0.2),
            asset_cfg=SceneEntityCfg("robot"),
        )
    if vault_ids.numel():
        instinct_mdp.reset_robot_state_by_reference(env, vault_ids, **vault_reset_params)


def reset_stage2_box(env, env_ids: torch.Tensor, vault_box_params: dict):
    """Keep the collision box out of flat environments."""
    vault_ids = env_ids[env_ids >= env.num_envs // 2]
    loco_ids = env_ids[env_ids < env.num_envs // 2]
    if vault_ids.numel():
        climb_cfg.reset_parkour_box_by_motion(env, vault_ids, **vault_box_params)
    if loco_ids.numel():
        box = env.scene["vault_box"]
        root_state = box.data.default_root_state[loco_ids].clone()
        root_state[:, :3] = torch.tensor(
            (1000.0, 1000.0, -100.0), device=env.device, dtype=root_state.dtype
        ) + env.scene.env_origins[loco_ids]
        root_state[:, 7:] = 0.0
        box.write_root_pose_to_sim(root_state[:, :7], env_ids=loco_ids)
        box.write_root_velocity_to_sim(root_state[:, 7:], env_ids=loco_ids)

# DAgger 中 vault 任务专用终止函数
# 即对 _vault_route(env) 和原 vault 任务的四个终止条件去作与
# 防止 loco 任务被意外终止
def vault_only_base_far(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    distance_threshold: float = 0.5,
    check_at_keyframe_threshold: float = 0.01,
    print_reason: bool = False,
    height_only: bool = False,
) -> torch.Tensor:
    return instinct_mdp.pos_far_from_ref(
        env,
        asset_cfg=asset_cfg,
        reference_cfg=reference_cfg,
        distance_threshold=distance_threshold,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        print_reason=print_reason,
        height_only=height_only,
    ) & _vault_route(env)


def vault_only_gravity_far(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    projected_gravity_threshold: float = 0.5,
    check_at_keyframe_threshold: float = 0.01,
    z_only: bool = True,
    print_reason: bool = False,
) -> torch.Tensor:
    return instinct_mdp.projected_gravity_far_from_ref(
        env,
        asset_cfg=asset_cfg,
        reference_cfg=reference_cfg,
        projected_gravity_threshold=projected_gravity_threshold,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        z_only=z_only,
        print_reason=print_reason,
    ) & _vault_route(env)


def vault_only_link_far(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    distance_threshold: float = 0.5,
    in_base_frame: bool = False,
    check_at_keyframe_threshold: float = 0.01,
    height_only: bool = False,
    print_reason: bool = False,
) -> torch.Tensor:
    return instinct_mdp.link_pos_far_from_ref(
        env,
        asset_cfg=asset_cfg,
        reference_cfg=reference_cfg,
        distance_threshold=distance_threshold,
        in_base_frame=in_base_frame,
        check_at_keyframe_threshold=check_at_keyframe_threshold,
        height_only=height_only,
        print_reason=print_reason,
    ) & _vault_route(env)


def vault_only_dataset_exhausted(
    env,
    reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    reset_without_notice: bool = False,
    print_reason: bool = False,
) -> torch.Tensor:
    # Climb58 has no excluded tail: stop at the actual clip end.
    finished = instinct_mdp.dataset_exhausted(
        env,
        reference_cfg=reference_cfg,
        reset_without_notice=reset_without_notice,
        print_reason=print_reason,
    )
    return finished & _vault_route(env)


@configclass
class Stage2SceneCfg(perceptual_cfg.PerceptiveShadowingSceneCfg):
    unified_height_scanner = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        update_period=0.02,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(3.0, 1.6)),
        mesh_prim_paths=[
            "/World/ground",
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr=vault_cfg.VAULT_BOX_PRIM_EXPR,
                track_mesh_transforms=True,
            ),
        ],
        debug_vis=False,
    )


@configclass
class Stage2CommandsCfg(perceptual_cfg.CommandCfg):
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.15,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=OMNI_LOCO_COMMAND_RANGES[0],
            lin_vel_y=OMNI_LOCO_COMMAND_RANGES[1],
            ang_vel_z=OMNI_LOCO_COMMAND_RANGES[2],
            heading=(-3.14, 3.14),
        ),
    )
    base_lin_vel_ref_command = instinct_mdp.BaseLinVelRefCommandCfg(current_state_command=False)


# 学生策略观测使用 LocoTeacher 的 623D 观测
# 继承 Loco 的本体观测结构，把 height scan 改成新任务中给的 scanner（实际上一样的）
# 将 velocity_command 改为按照路由取值
@configclass
class Stage2PolicyObsCfg(LocoTeacherPolicyObsCfg):
    height_scan = ObservationTermCfg(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("unified_height_scanner")},
        clip=(-1.0, 1.0),
    )
    velocity_command = ObservationTermCfg(func=unified_velocity_command)


# 路由观测，根据路由 0 或者 1 选择 LocoTeacher 或者 VaultTeacher
@configclass
class Stage2RouteObsCfg(ObservationGroupCfg):
    route = ObservationTermCfg(func=teacher_route)


# valid_mask 观测
@configclass
class Stage2ValidMaskObsCfg(ObservationGroupCfg):
    mask = ObservationTermCfg(func=teacher_valid_mask)


@configclass
class Stage2LossWeightObsCfg(ObservationGroupCfg):
    weight = ObservationTermCfg(func=teacher_loss_weight, params={"focus_loss_weight": 1.0})


# 组装所有观测
@configclass
class Stage2ObservationsCfg:
    policy: Stage2PolicyObsCfg = Stage2PolicyObsCfg()
    critic: vault_cfg.PhpTeacherCriticObsCfg = vault_cfg.PhpTeacherCriticObsCfg()
    teacher_loco: Stage2PolicyObsCfg = Stage2PolicyObsCfg()
    teacher_vault: vault_cfg.PhpTeacherPolicyObsCfg = vault_cfg.PhpTeacherPolicyObsCfg()
    teacher_route: Stage2RouteObsCfg = Stage2RouteObsCfg()
    teacher_valid_mask: Stage2ValidMaskObsCfg = Stage2ValidMaskObsCfg()
    teacher_loss_weight: Stage2LossWeightObsCfg = Stage2LossWeightObsCfg()


STAGE2_STUDENT_HISTORY_FRAMES = 5


@configclass
class Stage2Hist5PolicyObsCfg(Stage2PolicyObsCfg):
    """Stack five consecutive frames of every student observation term."""

    def __post_init__(self):
        super().__post_init__()
        for name in OMNI_LOCO_OBSERVATION_TERMS:
            term = getattr(self, name)
            term.history_length = STAGE2_STUDENT_HISTORY_FRAMES
            term.flatten_history_dim = True


@configclass
class Stage2Hist5ObservationsCfg(Stage2ObservationsCfg):
    policy: Stage2Hist5PolicyObsCfg = Stage2Hist5PolicyObsCfg()


@configclass
class Stage2MonitorsCfg:
    pass


@configclass
class G1UnifiedHeightDaggerEnvCfg(climb_cfg.G1ParkourClimb58EnvCfg):
    scene: Stage2SceneCfg = Stage2SceneCfg(
        num_envs=512,
        env_spacing=vault_cfg.VAULT_ENV_SPACING,
        robot=G1_29DOF_REV10_PELVIS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=climb_cfg.CLIMB_REFERENCE,
    )
    commands: Stage2CommandsCfg = Stage2CommandsCfg()
    observations: Stage2ObservationsCfg = Stage2ObservationsCfg()
    monitors: Stage2MonitorsCfg = Stage2MonitorsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = 1.0
        self.actions.joint_pos.use_default_offset = True

        vault_reset_params = dict(self.events.reset_robot.params)
        self.events.reset_robot = EventTermCfg(
            func=reset_stage2_robot,
            mode="reset",
            params={"vault_reset_params": vault_reset_params},
        )
        vault_box_params = dict(self.events.reset_vault_box.params)
        self.events.reset_vault_box = EventTermCfg(
            func=reset_stage2_box,
            mode="reset",
            params={"vault_box_params": vault_box_params},
        )
        self.terminations.base_pos_too_far.func = vault_only_base_far
        self.terminations.base_pg_too_far.func = vault_only_gravity_far
        self.terminations.link_pos_too_far.func = vault_only_link_far
        self.terminations.dataset_exhausted.func = vault_only_dataset_exhausted
        self.curriculum.beyond_adaptive_sampling = None
        self.events.bin_fail_counter_smoothing = None
        motion_cfg = self.scene.motion_reference.motion_buffers[climb_cfg.vault_motion.MOTION_NAME]
        motion_cfg.motion_bin_length_s = None
        motion_cfg.env_starting_stub_sampling_strategy = "independent"
        motion_cfg.motion_start_from_middle_range = (0.0, 0.0)
        motion_cfg.motion_start_from_middle_weighted_ranges = list(CLIMB58_START_FRACTION_MIXTURE)
        self.run_name = "G1UnifiedHeightDagger_LocoClimb58Clip02_PhaseMix"


def reset_stage2_play_robot(
    env,
    env_ids: torch.Tensor,
    vault_reset_params: dict,
    approach_box_extra_distance_m: float | None = None,
):
    """Start flat playback at the default pose and Climb58 at its configured time."""
    split = env.num_envs // 2
    loco_ids = env_ids[env_ids < split]
    vault_ids = env_ids[env_ids >= split]
    if loco_ids.numel():
        mdp.reset_root_state_uniform(
            env,
            loco_ids,
            pose_range={},
            velocity_range={},
            asset_cfg=SceneEntityCfg("robot"),
        )
        mdp.reset_joints_by_scale(
            env,
            loco_ids,
            position_range=(1.0, 1.0),
            velocity_range=(0.0, 0.0),
            asset_cfg=SceneEntityCfg("robot"),
        )
    if vault_ids.numel():
        if approach_box_extra_distance_m is None:
            instinct_mdp.reset_robot_state_by_reference(env, vault_ids, **vault_reset_params)
        else:
            robot = env.scene["robot"]
            motion_ref = env.scene["motion_reference"]
            clip_start_xy = motion_ref.get_init_reference_state(vault_ids).base_pos_w[:, :2]
            box_pos, box_quat, _ = climb_cfg.CLIMB_BOXES[climb_cfg.CLIMB_FILE]
            box_xy = torch.tensor(
                box_pos[:2],
                device=env.device,
                dtype=clip_start_xy.dtype,
            ) + env.scene.env_origins[vault_ids, :2]
            box_quat_w = torch.tensor(box_quat, device=env.device, dtype=clip_start_xy.dtype)
            box_forward = math_utils.quat_apply(
                box_quat_w.expand(vault_ids.numel(), -1),
                box_quat_w.new_tensor([[0.0, 1.0, 0.0]]).expand(vault_ids.numel(), -1),
            )[:, :2]
            toward_box = box_xy - clip_start_xy
            # Select the face approached by the clip, then start on its centerline.
            face_normal = torch.where(
                (toward_box * box_forward).sum(dim=-1, keepdim=True) >= 0,
                box_forward,
                -box_forward,
            )
            distance_to_center = (toward_box * face_normal).sum(dim=-1, keepdim=True)

            # Keep the clip's approach distance, add 0.5 m, and face the box squarely.
            # Default standing joints and zero velocity avoid a reference-pose cue.
            root_pose = robot.data.default_root_state[vault_ids, :7].clone()
            root_pose[:, :3] += env.scene.env_origins[vault_ids]
            root_pose[:, :2] = box_xy - (distance_to_center + approach_box_extra_distance_m) * face_normal
            yaw = torch.atan2(face_normal[:, 1], face_normal[:, 0])
            root_pose[:, 3] = torch.cos(yaw / 2)
            root_pose[:, 4:6] = 0.0
            root_pose[:, 6] = torch.sin(yaw / 2)
            robot.write_root_pose_to_sim(root_pose, env_ids=vault_ids)
            robot.write_root_velocity_to_sim(
                torch.zeros((vault_ids.numel(), 6), device=env.device, dtype=root_pose.dtype), env_ids=vault_ids
            )
            joint_pos = robot.data.default_joint_pos[vault_ids]
            robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=vault_ids)


@configclass
class G1UnifiedHeightDaggerEnvCfg_PLAY(G1UnifiedHeightDaggerEnvCfg):
    # Environment 0: flat velocity tracking; environment 1: fixed Climb58 box.
    scene: Stage2SceneCfg = Stage2SceneCfg(
        num_envs=2,
        env_spacing=8.0,
        robot=G1_29DOF_REV10_PELVIS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=climb_cfg.CLIMB_REFERENCE,
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=[7.0, -17.0, 7.0],
        lookat=[0.0, 0.0, 0.8],
        origin_type="world",
    )

    def __post_init__(self):
        super().__post_init__()
        # Keep the real box collider, but do not add a reference rigid body.
        self.scene.vault_box = climb_cfg._box_cfg(climb_cfg.CLIMB_BOXES, debug_vis=True)
        self.observations.policy.enable_corruption = False
        motion_cfg = self.scene.motion_reference.motion_buffers[climb_cfg.vault_motion.MOTION_NAME]
        motion_cfg.motion_start_from_middle_weighted_ranges = None
        motion_cfg.motion_start_from_middle_range = (0.12, 0.12)

        vault_reset_params = dict(self.events.reset_robot.params["vault_reset_params"])
        vault_reset_params["randomize_pose_range"] = {}
        vault_reset_params["randomize_velocity_range"] = {}
        vault_reset_params["randomize_joint_pos_range"] = (0.0, 0.0)
        self.events.reset_robot = EventTermCfg(
            func=reset_stage2_play_robot,
            mode="reset",
            params={"vault_reset_params": vault_reset_params},
        )

        # Show failures through the full clip; only clip end and time limit reset.
        self.episode_length_s = 20.0
        self.terminations.base_pos_too_far = None
        self.terminations.base_pg_too_far = None
        self.terminations.link_pos_too_far = None
        self.terminations.illegal_reset_contact = None
        self.terminations.out_of_border = None

        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.physics_material = None
        self.events.randomize_actuator_gains = None
        self.events.randomize_rigid_body_mass = None
        self.events.push_robot = None
        self.run_name = "G1UnifiedHeightDagger_Play"

    def set_climb58_play_start_fraction(self, fraction: float):
        """Use one fixed reference start for a controlled Play comparison."""
        if not 0.0 <= fraction < 1.0:
            raise ValueError("Climb58 Play start fraction must be in [0, 1).")
        motion_cfg = self.scene.motion_reference.motion_buffers[climb_cfg.vault_motion.MOTION_NAME]
        motion_cfg.motion_start_from_middle_weighted_ranges = None
        motion_cfg.motion_start_from_middle_range = (fraction, fraction)

    def enable_approach_box_play(self):
        """Start the Climb route before the box with a full 20 s rollout."""
        # Local X spans the entrance face; widen only the real Play collider/mesh.
        box_size = self.scene.vault_box.spawn.size
        self.scene.vault_box.spawn.size = (
            CLIMB58_PLAY_APPROACH_BOX_LENGTH_M,
            box_size[1],
            box_size[2],
        )
        motion_cfg = self.scene.motion_reference.motion_buffers[climb_cfg.vault_motion.MOTION_NAME]
        motion_cfg.motion_start_from_middle_weighted_ranges = None
        motion_cfg.motion_start_from_middle_range = (0.0, 0.0)
        self.events.reset_robot.params["approach_box_extra_distance_m"] = CLIMB58_PLAY_APPROACH_EXTRA_DISTANCE_M
        self.terminations.dataset_exhausted = None
        # The clip is used only to locate the box and initial approach line.
        self.scene.motion_reference.debug_vis = False
        self.scene.motion_reference.reference_prim_path = None
        self.scene.robot_reference = None
        if hasattr(self.scene, "reference_box"):
            self.scene.reference_box = None
        self.run_name = "G1UnifiedHeightDagger_ApproachBoxPlay"


@configclass
class G1UnifiedHeightDaggerHist5EnvCfg(G1UnifiedHeightDaggerEnvCfg):
    observations: Stage2Hist5ObservationsCfg = Stage2Hist5ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "G1UnifiedHeightDagger_Hist5_LocoClimb58Clip02"


@configclass
class G1UnifiedHeightDaggerHist5EnvCfg_PLAY(G1UnifiedHeightDaggerEnvCfg_PLAY):
    observations: Stage2Hist5ObservationsCfg = Stage2Hist5ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "G1UnifiedHeightDagger_Hist5_Play"


class G1UnifiedHeightDaggerEnv(InstinctRlEnv):
    """Fail before training when the common student and teacher interfaces drift."""

    student_history_frames = 1

    def load_managers(self):
        super().load_managers()
        if self.num_envs < 2 or self.num_envs % 2:
            raise RuntimeError("Stage II requires an even number of environments, at least two.")
        expected_dims = {
            "policy": tuple(dim * self.student_history_frames for dim in OMNI_LOCO_OBSERVATION_DIMS),
            "teacher_loco": OMNI_LOCO_OBSERVATION_DIMS,
        }
        for group, dims in expected_dims.items():
            actual_terms = tuple(self.observation_manager.active_terms[group])
            actual_dims = tuple(
                int(torch.tensor(dim).prod().item())
                for dim in self.observation_manager.group_obs_term_dim[group]
            )
            if actual_terms != OMNI_LOCO_OBSERVATION_TERMS or actual_dims != dims:
                raise RuntimeError(f"Stage II {group} observation contract mismatch: {actual_terms}, {actual_dims}")
        if self.action_manager.total_action_dim != 29:
            raise RuntimeError("Stage II requires exactly 29 actions.")
        for name, expected in (("unified_height_scanner", UNIFIED_HEIGHT_SCAN_DIM), ("height_scanner", 279)):
            actual = self.scene.sensors[name].data.ray_hits_w.shape[1]
            if actual != expected:
                raise RuntimeError(f"Stage II {name} has {actual} rays; expected {expected}.")
        print(
            "[Stage II] 50% Loco / 50% Climb58 clip 02, "
            f"student={sum(expected_dims['policy'])}D ({self.student_history_frames} frame(s)), actions=29D"
        )


class G1UnifiedHeightDaggerHist5Env(G1UnifiedHeightDaggerEnv):
    student_history_frames = STAGE2_STUDENT_HISTORY_FRAMES
