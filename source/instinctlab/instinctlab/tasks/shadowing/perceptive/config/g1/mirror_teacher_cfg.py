"""Stage 1B.2. One tracking teacher, four independent local references."""

import torch
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.mirror_metrics import MirrorMetrics
from instinct_rl.composable_parkour.mirror_terrain import box_geometry
from instinctlab.motion_reference.motion_reference_manager import MotionReferenceManager
from .mirror_buffer import MirrorBufferCfg
from .perceptive_parkour_cfg import G1ParkourClimb58EnvCfg
from ...perceptive_env_cfg import TerminationsCfg


class CurrentReference(MotionReferenceManager):
    @property
    def reference_frame(self):
        # Only one current-time target. Reuse it for tracking and termination
        # rather than performing all GPU lookups and rotations a second time.
        return self.data


def _configure_platforms(scene, settings, *, template=None, thickness=None):
    from isaaclab.assets import RigidObjectCollectionCfg
    from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg

    objects = {}
    targets = ["/World/ground"]
    for i, (length, width) in enumerate(settings.sizes):
        name = f"MirrorPlatform{i}"
        box = (scene.vault_box if template is None else template).copy()
        box.prim_path = "{ENV_REGEX_NS}/" + name
        box.spawn.size = (width, length, box_geometry()[1] if thickness is None else thickness)
        box.init_state.pos = (0., 0., -2. - i)
        objects[name] = box
        targets.append(MultiMeshRayCasterCfg.RaycastTargetCfg(
            prim_expr=f"/World/envs/env_.*/{name}", is_shared=True, track_mesh_transforms=True,
        ))
    scene.vault_box = None
    scene.platforms = RigidObjectCollectionCfg(rigid_objects=objects)
    scene.height_scanner.mesh_prim_paths = targets


def _buffer(env):
    return env.scene["motion_reference"].motion_buffers["mirror"]


def relaxed_rotation(env, combine_method, in_base_frame, in_relative_world_frame, std):
    from instinctlab.envs.mdp.rewards.motion_reference import link_rot_imitation_gauss

    return link_rot_imitation_gauss(
        env, combine_method=combine_method, in_base_frame=in_base_frame,
        in_relative_world_frame=in_relative_world_frame, std=std * _buffer(env).angular_width,
    )


def relaxed_angular_velocity(env, combine_method, std):
    from instinctlab.envs.mdp.rewards.motion_reference import link_ang_vel_imitation_gauss

    return link_ang_vel_imitation_gauss(
        env, combine_method=combine_method, std=std * _buffer(env).angular_width,
    )


def _pelvis_frame(env, value, *, position):
    """Input is world-aligned, with positions already relative to the environment."""
    frame = env.cfg.coordinate_frame
    if frame == "global":
        return value
    terrain = _buffer(env).terrain
    if frame == "object":
        origin, basis = terrain.box_pose[:, :3], terrain.object_basis
    elif frame == "edge":
        origin, basis = terrain.edge_origin, terrain.edge_basis
    else:
        raise ValueError(f"Unknown Climb58 coordinate_frame: {frame!r}")
    if position:
        value = value - origin
    # Rows of world vectors times R are equivalent to R.T times column vectors.
    return torch.bmm(value[:, None], basis).squeeze(1)


def pelvis_position(env):
    pos = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    return _pelvis_frame(env, pos, position=True)


def pelvis_velocity(env):
    data = env.scene["robot"].data
    # Match the original Climb58 global teacher in all three ablations.
    vel = data.root_link_lin_vel_w if env.cfg.legacy_link_velocity else data.root_lin_vel_w
    return _pelvis_frame(env, vel, position=False)


def reset_teacher(env, env_ids, xy_noise, joint_noise):
    """Reset only. Cache velocities describe the pelvis link origin, not its COM."""
    ref = env.scene["motion_reference"]
    poses = _buffer(env).terrain.poses(env_ids, env.scene.env_origins)
    env.scene["platforms"].write_object_pose_to_sim(poses, env_ids=env_ids)
    state = ref.get_init_reference_state(env_ids)
    robot = env.scene["robot"]
    root = torch.cat((state.base_pos_w, state.base_quat_w, state.base_lin_vel_w, state.base_ang_vel_w), -1)
    q = state.joint_pos
    if xy_noise:
        root[:, :2] += torch.empty_like(root[:, :2]).uniform_(-xy_noise, xy_noise)
    if joint_noise:
        q = q + torch.empty_like(q).uniform_(-joint_noise, joint_noise)
    robot.write_root_link_state_to_sim(root, env_ids=env_ids)
    robot.write_joint_state_to_sim(q, state.joint_vel, env_ids=env_ids)


class SegmentEnd(ManagerTermBase):
    """Last termination term. Score the physical sample before automatic reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics = MirrorMetrics(env.num_envs, env.device)
        self.robot = env.scene["robot"]
        self.contact = env.scene.sensors["contact_forces"]
        self.feet = [self.robot.body_names.index(b) for b in BODIES[:2]]
        self.bodies = [self.contact.body_names.index(b) for b in BODIES]

    def reset(self, env_ids=None):
        # Link transforms are stale immediately after an Isaac auto-reset.
        # Measure the starting ankles on the first physical step of this segment.
        self.metrics.reset(slice(None) if env_ids is None else env_ids)

    def __call__(self, env):
        ref, buffer = env.scene["motion_reference"], _buffer(env)
        index = buffer.index_at(ref._timestamp)
        terrain = buffer.terrain
        # The termination manager runs immediately before the reward manager.
        buffer.angular_width = buffer.angular_precision(index).rsqrt()
        tm = env.termination_manager
        fallen = tm.get_term("fall")
        lost = tm.get_term("base_pos_too_far") | tm.get_term("link_pos_too_far") | tm.get_term("base_pg_too_far")
        other = tm.get_term("illegal_reset_contact")
        # A failure on the last tick takes precedence over timeout and bootstrap.
        end = (index >= buffer.end_index) & ~(fallen | lost | other)
        reason = torch.full_like(index, -1)
        reason[end] = 0
        reason[other] = 3
        reason[lost] = 2
        reason[fallen] = 1
        data = self.robot.data
        score = self.metrics.update(
            buffer.group, data.root_link_pos_w, data.root_link_lin_vel_w, ref.data.base_pos_w[:, 0],
            data.body_link_pos_w[:, self.feet], data.body_link_quat_w[:, self.feet],
            self.contact.data.net_forces_w[:, self.bodies], env.scene.env_origins + buffer.edge_origin,
            buffer.edge_basis, reason, depth=terrain.depth, span=terrain.span, top=terrain.top, offset=terrain.offset,
        )
        # The buffer's start index is overwritten by scene.reset before env.step returns.
        frame = buffer.cache.source_frame[buffer.group, index]
        score.update(terrain.snapshot())
        score.update(group=buffer.group, start_index=buffer.start_index.clone(), reason=reason,
                     cache_index=index, source_frame=frame, source_s=frame / buffer.cache.source_fps)
        env.mirror_step = env.extras["mirror"] = score
        return end


@configclass
class LocalTerminationsCfg(TerminationsCfg):
    # The source endpoint itself is the final valid target. Do not wait for invalid data.
    time_out = None
    dataset_exhausted = None
    out_of_border = None  # original plane has no border
    fall = TerminationTermCfg(
        func=mdp.illegal_contact,
        # Rev10's fixed pelvis_contour_link may be merged into pelvis by the importer.
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis.*", "torso_link"]),
                "threshold": 30.},
    )
    segment_end = TerminationTermCfg(func=SegmentEnd, time_out=True)


@configclass
class MirrorTeacherEnvCfg(G1ParkourClimb58EnvCfg):
    terminations: LocalTerminationsCfg = LocalTerminationsCfg()
    coordinate_frame: str = "edge"
    legacy_link_velocity: bool = False  # only restored for pre-ablation v2 checkpoints

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Climb58Mirror"
        self.events.reset_vault_box = None
        self.events.push_robot = None
        self.terminations.illegal_reset_contact.time_out = False
        self.events.bin_fail_counter_smoothing = None
        self.curriculum.beyond_adaptive_sampling = None
        # MonitorManager resolves every entry, including None. Omit the full-clip
        # dataset monitor while retaining the six tracking monitors.
        self.monitors = {name: term for name, term in vars(self.monitors).items() if name != "dataset"}
        # The parent scene removes this field when debug visualization is off.
        # Keep it explicitly disabled so Gym can format the config on errors.
        self.scene.robot_reference = None
        self.events.reset_robot = EventTermCfg(
            func=reset_teacher, mode="reset", params={"xy_noise": .15, "joint_noise": .10}
        )
        ref = self.scene.motion_reference
        ref.class_type = CurrentReference
        self._configure_mirror_platforms(ref)
        self.rewards.rewards.link_rot_imitation_gauss.func = relaxed_rotation
        self.rewards.rewards.link_ang_vel_imitation_gauss.func = relaxed_angular_velocity
        ref.mp_split_method = "None"
        ref.data_start_from = "current_time"
        ref.num_frames, ref.frame_interval_s, ref.update_period = 1, .02, .02
        ref.symmetric_augmentation_joint_mapping = None
        ref.symmetric_augmentation_link_mapping = None
        ref.symmetric_augmentation_joint_reverse_buf = None
        # Keep the old term positions and widths so the other 442 channels are unchanged.
        for group in (self.observations.policy, self.observations.critic):
            group.global_pelvis_pos.func = pelvis_position
            group.global_pelvis_vel.func = pelvis_velocity

    def _configure_mirror_platforms(self, ref):
        ref.motion_buffers = {"mirror": MirrorBufferCfg(terrain="curriculum")}
        _configure_platforms(self.scene, ref.motion_buffers["mirror"].settings)


@configclass
class MirrorTeacherPlayEnvCfg(MirrorTeacherEnvCfg):
    """Play and scoring retain all training failures, but always start at the true first frame."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        # Avoid reserving the 4096-env training contact stream in pinned host
        # memory for a single viewer or a small batch of evaluation replicas.
        self.sim.physx.gpu_max_rigid_contact_count = 2**20
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**26
        self.observations.policy.enable_corruption = False
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.physics_material = None
        self.configure(group=0)

    def configure(self, group=-1, exit_side="straight", perturb=False, terrain="square", height_delta=None):
        cfg = self.scene.motion_reference.motion_buffers["mirror"]
        cfg.group, cfg.exit_side, cfg.rsi = group, exit_side, False
        cfg.terrain, cfg.height_delta = terrain, height_delta
        self.events.reset_robot.params.update(xy_noise=.03 if perturb else 0., joint_noise=.03 if perturb else 0.)
