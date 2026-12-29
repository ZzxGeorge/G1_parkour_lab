"""Composable Stage 2. One height student, independent locomotion and local skill episodes."""

import math

import torch
from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg,
)
from isaaclab.sensors.ray_caster import patterns
from isaaclab.utils import configclass

import instinctlab.envs.mdp as instinct_mdp
from instinct_rl.amp_features import AMP_POLICY_TERMS, G1_JOINT_ORDER
from instinct_rl.composable_parkour.adaptive_rsi import FULL, AdaptiveRsi
from instinct_rl.composable_parkour.height_stage2 import (
    STUDENT_DIM, STUDENT_SCHEMA, STUDENT_TERMS, end_reason, loco_platforms, native_scan, sample_groups,
    supervision_end,
)
from instinct_rl.composable_parkour.mirror_terrain import box_geometry
from instinct_rl.composable_parkour.rsi_bins import full_start_indices
from instinctlab.envs import InstinctRlEnv
from instinctlab.managers import DummyRewardCfg
from instinctlab.tasks.locomotion.config.g1.omni_loco_amp_env_cfg import AmpPolicyCfg, AmpTerminationsCfg
from ...perceptive_env_cfg import CommandCfg
from .composable_velocity import ComposableVelocityCfg
from .mirror_buffer import MirrorBuffer, MirrorBufferCfg
from .mirror_teacher_cfg import MirrorTeacherEnvCfg, SegmentEnd, _buffer


class HeightBuffer(MirrorBuffer):
    def _reference_groups(self, ids):
        self.sample_group = sample_groups(ids, self.cfg.selection)
        self.loco = self.sample_group == 0
        self.platform_loco = torch.zeros_like(self.loco)
        # The batched reference sensor requires an index even for unused rows.
        return (self.sample_group - 1).clamp_min(0)

    def set_env_ids_assignments(self, env_ids):
        super().set_env_ids_assignments(env_ids)
        # Loco resets must not advance the up-original RSI counter.
        self._membership[self.loco] = False
        self.start_source = torch.full_like(self.group, FULL)
        self.sampler = AdaptiveRsi(self.cache, self.cfg, len(self.group)) if self.cfg.rsi else None
        if not self.cfg.rsi:
            starts = full_start_indices(self.cache, self.cfg)
            self._eval_starts = torch.where(self.loco, 0, starts[self.group])

    def _sample_starts(self, ids):
        member = self._membership[ids]
        ordinal = ((member.cumsum(0) + self._reset_count) * member).sum(1)
        self._reset_count += member.sum(0)
        self.start_index[ids], self.start_source[ids] = self.sampler.sample(self.group[ids], ordinal)

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        super().reset(env_ids, symmetric_augmentation_mask_buffer)
        ids = self.env_ids_to_assigned_ids(env_ids)
        if not self.cfg.rsi:
            # Mirror's no-RSI reset selects tick zero. Stage 2 uses its own Full
            # starts for the initial state, elapsed-time lookup and remaining duration.
            self.start_index[ids] = self._eval_starts[ids]
        probability = {"mixed": self.cfg.platform_fraction, "flat": 0., "platform": 1.}[self.cfg.loco_surface]
        self.platform_loco[ids] = self.loco[ids] & (torch.rand(len(ids), device=self.device) < probability)


@configclass
class HeightBufferCfg(MirrorBufferCfg):
    class_type: type = HeightBuffer
    terrain: str = "late"
    selection: str = "all"
    loco_surface: str = "mixed"
    platform_fraction: float = .2  # per new locomotion episode
    edge_margin: float = .55
    # All frame settings use the original 60 Hz NPZ, before resampling and padding.
    up_full_start_frame: int = 44
    down_full_start_frame: int = 250
    up_rsi_frames: tuple[int, int] = (44, 235)
    down_rsi_frames: tuple[int, int] = (250, 321)
    adaptive_rsi_enabled: bool = True
    full_start_fraction: float = .50
    adaptive_final_fraction: float = .25
    adaptive_start_iteration: int = 1000
    adaptive_end_iteration: int = 2000
    adaptive_bin_duration_s: float = .2
    adaptive_kernel_size: int = 3
    adaptive_kernel_decay: float = .8
    adaptive_ema_alpha: float = .05
    adaptive_min_visits: int = 8
    adaptive_student_window_s: float = .2
    adaptive_min_student_fraction: float = .5
    adaptive_full_only: bool = True
    adaptive_collapse_height_m: float = .35
    adaptive_bin_log_interval: int = 50


def _loco_top(terrain, ids=slice(None)):
    """The standalone 3 m box omits the skill terrain's randomized height delta."""
    return terrain.top[ids] - terrain.delta_h[ids]


def reset_height(env, env_ids, xy_noise, joint_noise, loco_xy=None):
    """One write per tensor. Mirror supplies corrected root/link velocities and the local RSI clock."""
    buffer = _buffer(env)
    terrain = buffer.terrain
    robot = env.scene["robot"]
    origins = env.scene.env_origins[env_ids]
    loco, platform = buffer.loco[env_ids], buffer.platform_loco[env_ids]
    top = _loco_top(terrain, env_ids)
    poses = terrain.poses(env_ids, env.scene.env_origins)
    loco_platforms(poses, origins, loco, platform, top, box_geometry()[1])
    env.scene["platforms"].write_object_pose_to_sim(poses, env_ids=env_ids)

    state = env.scene["motion_reference"].get_init_reference_state(env_ids)
    root = torch.cat((state.base_pos_w, state.base_quat_w, state.base_lin_vel_w, state.base_ang_vel_w), -1)
    standing = robot.data.default_root_state[env_ids].clone()
    standing[:, :3] += origins
    standing[:, 2] += platform * top
    if loco_xy is not None:  # Stratified starting positions in the standalone scan diagnostic only.
        standing[:, :2] += loco_xy
    if xy_noise:
        half_yaw = torch.empty_like(top).uniform_(-math.pi / 2, math.pi / 2)
        standing[:, 3], standing[:, 6] = half_yaw.cos(), half_yaw.sin()
    root = torch.where(loco[:, None], standing, root)
    q = torch.where(loco[:, None], robot.data.default_joint_pos[env_ids], state.joint_pos)
    qd = torch.where(loco[:, None], robot.data.default_joint_vel[env_ids], state.joint_vel)
    if xy_noise:
        root[:, :2] += torch.empty_like(root[:, :2]).uniform_(-xy_noise, xy_noise)
    if joint_noise:
        q += torch.empty_like(q).uniform_(-joint_noise, joint_noise)
    robot.write_root_link_state_to_sim(root, env_ids=env_ids)
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)


def teacher_scan(env, sensor_cfg, teacher, offset=0.5, mode=None):
    """Raw native rays. Only the paired diagnostic overrides the configured mode per call."""
    if teacher == "loco":
        mode = env.cfg.fusion_height_scan_mode if mode is None else mode
        if mode == "support_plane":
            buffer = _buffer(env)
            support_z = env.scene.env_origins[:, 2] + torch.where(
                buffer.platform_loco, _loco_top(buffer.terrain), 0.,
            )
            # Preserve torso motion and Isaac Lab's height_scan convention. The
            # observation manager clones and clips this view, never the shared hits.
            height = env.scene.sensors[sensor_cfg.name].data.pos_w[:, 2] - support_z - offset
            return height[:, None].expand(-1, AMP_POLICY_TERMS[0][1])
        if mode != "real":
            raise ValueError(f"Unknown fusion_height_scan_mode: {mode!r}")
    return native_scan(mdp.height_scan(env, sensor_cfg, offset=offset), teacher)


def teacher_policy(policy, name):
    """Keep the native term order and clipping for training and paired probes."""
    policy.enable_corruption = False
    policy.height_scan.func = teacher_scan
    policy.height_scan.params["teacher"] = name
    return policy


def group_id(env):
    return _buffer(env).sample_group[:, None].float()


def route_id(env):
    return (~_buffer(env).loco)[:, None].float()


def tracking_lost(env, links, base_distance, link_distance, gravity_threshold):
    """Same three tests as Mirror. The native limits are configured once below."""
    base = instinct_mdp.pos_far_from_ref(env, distance_threshold=base_distance, check_at_keyframe_threshold=-1)
    gravity = instinct_mdp.projected_gravity_far_from_ref(
        env, projected_gravity_threshold=gravity_threshold, z_only=False, check_at_keyframe_threshold=-1,
    )
    limb = instinct_mdp.link_pos_far_from_ref(
        env, reference_cfg=links, distance_threshold=link_distance, check_at_keyframe_threshold=-1,
    )
    # PhysX link poses can still describe the previous episode on reset.
    invalid = ~env.scene["motion_reference"].data.validity[:, 0].bool()
    return ~_buffer(env).loco & (invalid | base | gravity | (limb & (env.episode_length_buf > 0)))


def valid_mask(env, links, base_distance, link_distance, gravity_threshold):
    ref = env.scene["motion_reference"]
    buffer = _buffer(env)
    lost = tracking_lost(env, links, base_distance, link_distance, gravity_threshold)
    active = buffer.index_at(ref._timestamp) < buffer.end_index
    return (buffer.loco | (active & ~lost))[:, None].float()


@configclass
class HeightCommandsCfg(CommandCfg):
    base_velocity = ComposableVelocityCfg()


@configclass
class HeightPlayCommandsCfg:
    # The student only needs velocity. Isaac Lab writes debug_vis on the
    # command group after constructing its terms, so a plain dict is invalid.
    base_velocity: ComposableVelocityCfg = ComposableVelocityCfg()


@configclass
class HeightPolicyCfg(AmpPolicyCfg):
    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False
        # Isaac Lab updates each term's CircularBuffer once in env.step and
        # prefills reset rows with the first sample. ActionManager owns a[t-1].
        for name, _, frames in STUDENT_TERMS:
            term = getattr(self, name)
            term.history_length = frames if frames > 1 else 0
            term.flatten_history_dim = True


@configclass
class ScalarGroupCfg(ObservationGroupCfg):
    value = ObservationTermCfg(func=group_id)


@configclass
class HeightObservationsCfg:
    policy: HeightPolicyCfg = HeightPolicyCfg()
    teacher_loco: AmpPolicyCfg | None = None
    teacher_mirror: ObservationGroupCfg | None = None
    teacher_route: ScalarGroupCfg | None = None
    teacher_valid_mask: ScalarGroupCfg | None = None
    sample_group: ScalarGroupCfg | None = None


def fall(env, loco_sensor, loco_threshold, skill_sensor, skill_threshold):
    # Hands and knees are legitimate support points on Climb58 only.
    return torch.where(
        _buffer(env).loco,
        mdp.illegal_contact(env, loco_threshold, loco_sensor),
        mdp.illegal_contact(env, skill_threshold, skill_sensor),
    )


class SkillResetContact(instinct_mdp.illegal_reset_contact):
    def __call__(self, env, threshold, sensor_cfg, print_reason=False, episode_length_threshold=1):
        return ~_buffer(env).loco & super().__call__(
            env, threshold, sensor_cfg, print_reason, episode_length_threshold,
        )


class HeightSegmentEnd(SegmentEnd):
    """Score the outgoing physical state before auto-reset changes the support surface or reference."""

    def __call__(self, env):
        buffer, ref = _buffer(env), env.scene["motion_reference"]
        terrain, data, tm = buffer.terrain, self.robot.data, env.termination_manager
        fallen = tm.get_term("fall")
        lost = torch.zeros_like(fallen) if env.cfg.student_only else tm.get_term("tracking_lost")
        index = buffer.index_at(ref._timestamp)
        xy = data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        limit = .5 * min(terrain.cfg.sizes[0]) - buffer.cfg.edge_margin
        boundary = buffer.platform_loco & (xy.abs().amax(1) >= limit)
        illegal = tm.get_term("illegal_reset_contact")
        reason = end_reason(buffer.sample_group, index >= buffer.end_index, mdp.time_out(env),
                            boundary, fallen, lost, illegal)
        score = self.metrics.update(
            buffer.group, data.root_link_pos_w, data.root_link_lin_vel_w, ref.data.base_pos_w[:, 0],
            data.body_link_pos_w[:, self.feet], data.body_link_quat_w[:, self.feet],
            self.contact.data.net_forces_w[:, self.bodies], env.scene.env_origins + buffer.edge_origin,
            buffer.edge_basis, reason, depth=terrain.depth, span=terrain.span, top=terrain.top, offset=terrain.offset,
        )
        if not env.cfg.student_only:
            relative = data.root_link_pos_w - env.scene.env_origins - buffer.edge_origin
            lateral = (relative * buffer.edge_basis[:, :, 1]).sum(1) + terrain.offset
            # A descent RSI draw at source frame 250 still has the full support sequence.
            interior_rsi = (buffer.start_source != FULL) & (buffer.start_index > 0)
            reason, score["completed"], score["physical_failure"] = supervision_end(
                buffer.sample_group, interior_rsi, score, reason,
                lateral.abs() <= terrain.span * .5, illegal,
            )
            # Attribute a tracking termination to physical collapse only with
            # independent evidence. This diagnostic never terminates an episode.
            height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
            inverted = (height < buffer.cfg.adaptive_collapse_height_m) & (data.projected_gravity_b[:, 2] > 0.)
            score["physical_failure"] |= (reason == 2) & (inverted | (index >= buffer.end_index))
            score.update(cache_index=index, source_frame=buffer.cache.source_frame[buffer.group, index],
                         episode_step=env.episode_length_buf.clone(),
                         tracking_lost=lost & ~illegal)
        else:
            score["start_source_frame"] = buffer.cache.source_frame[buffer.group, buffer.start_index]
        velocity = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)
        vx, vy, wz = (velocity - env.command_manager.get_command("base_velocity")).abs().unbind(1)
        score.update(
            group=buffer.sample_group, start_index=buffer.start_index.clone(),
            start_source=buffer.start_source.clone(), reason=reason,
            fall=reason == 1, boundary=reason == 4, platform_loco=buffer.platform_loco.clone(),
            error_vx=vx, error_vy=vy, error_wz=wz, height_bin=terrain.height_bin.clone(),
            short_box=terrain.short_box.clone(), delta_h=terrain.delta_h.clone(),
        )
        env.stage2_step = env.extras["stage2"] = score
        return (reason == 0) | (reason == 4)


@configclass
class HeightTerminationsCfg:
    fall: TerminationTermCfg = None
    illegal_reset_contact: TerminationTermCfg = None
    tracking_lost: TerminationTermCfg | None = None
    segment_end = TerminationTermCfg(func=HeightSegmentEnd, time_out=True)


@configclass
class ComposableHeightEnvCfg(MirrorTeacherEnvCfg):
    commands: HeightCommandsCfg = HeightCommandsCfg()
    student_only: bool = False
    fusion_height_scan_mode: str = "support_plane"  # "real" restores the original forward rays.

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Height995D"
        self.scene.num_envs = 4096
        self.episode_length_s = 10.  # locomotion only
        # Share the nominal Rev10 joint targets and PD gains across both routes.
        self.events.add_joint_default_pos = None
        self.events.randomize_actuator_gains = None
        self.events.reset_robot = EventTermCfg(
            func=reset_height, mode="reset", params={"xy_noise": .15, "joint_noise": .10},
        )
        self.scene.motion_reference.motion_buffers = {"mirror": HeightBufferCfg()}
        # Keep all the moving mesh targets from Mirror, including the short box.
        scanner = self.scene.height_scanner
        scanner.pattern_cfg = patterns.GridPatternCfg(resolution=.1, size=(3., 1.6), ordering="xy")
        scanner.update_period = .02
        self.rewards = DummyRewardCfg()
        self.monitors = {}

        mirror_policy = self.observations.policy
        self.observations = HeightObservationsCfg()
        old = self.terminations
        loco_contact = AmpTerminationsCfg().base_contact.params
        self.terminations = HeightTerminationsCfg(
            fall=TerminationTermCfg(func=fall, params={
                "loco_sensor": loco_contact["sensor_cfg"], "loco_threshold": loco_contact["threshold"],
                "skill_sensor": old.fall.params["sensor_cfg"], "skill_threshold": old.fall.params["threshold"],
            }),
            illegal_reset_contact=old.illegal_reset_contact,
        )
        self.terminations.illegal_reset_contact.func = SkillResetContact
        if not self.student_only:
            tracking = dict(
                links=old.link_pos_too_far.params["reference_cfg"],
                base_distance=old.base_pos_too_far.params["distance_threshold"],
                link_distance=old.link_pos_too_far.params["distance_threshold"],
                gravity_threshold=old.base_pg_too_far.params["projected_gravity_threshold"],
            )
            self.terminations.tracking_lost = TerminationTermCfg(func=tracking_lost, params=tracking)
            obs = self.observations
            obs.teacher_loco = teacher_policy(AmpPolicyCfg(), "loco")
            obs.teacher_mirror = teacher_policy(mirror_policy, "mirror")
            obs.sample_group = ScalarGroupCfg()
            obs.teacher_route = ScalarGroupCfg(value=ObservationTermCfg(func=route_id))
            obs.teacher_valid_mask = ScalarGroupCfg(value=ObservationTermCfg(func=valid_mask, params=tracking))


@configclass
class ComposableHeightPlayEnvCfg(ComposableHeightEnvCfg):
    student_only: bool = True
    commands: HeightPlayCommandsCfg = HeightPlayCommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.sim.physx.gpu_max_rigid_contact_count = 2**20
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**26
        self.events.base_com = None
        self.events.physics_material = None
        self.events.randomize_rigid_body_mass = None
        self.events.reset_robot.params.update(xy_noise=0., joint_noise=0.)
        self.configure()

    def configure(self, group="all", direction="random", loco_surface="mixed", up_start_frame=None):
        buffer = self.scene.motion_reference.motion_buffers["mirror"]
        buffer.selection, buffer.rsi, buffer.loco_surface = group, False, loco_surface
        if up_start_frame is not None:
            buffer.up_full_start_frame = up_start_frame
        buffer.adaptive_rsi_enabled = False
        self.commands.base_velocity.direction = direction


class ComposableHeightEnv(InstinctRlEnv):
    def load_managers(self):
        super().load_managers()
        obs = self.observation_manager

        def schema(group):
            return tuple((key, math.prod(dim)) for key, dim in zip(
                obs.active_terms[group], obs.group_obs_term_dim[group], strict=True,
            ))

        self._validate_observations(schema)
        action = self.action_manager.get_term("joint_pos")
        if tuple(action._joint_names) != G1_JOINT_ORDER or self.action_manager.total_action_dim != 29:
            raise RuntimeError("Expected the G1 Rev10 joint order.")

    def _validate_observations(self, schema):
        if schema("policy") != STUDENT_SCHEMA:
            raise RuntimeError(f"Unexpected height student input: {schema('policy')}")
        if not self.cfg.student_only:
            if schema("teacher_loco") != AMP_POLICY_TERMS or sum(d for _, d in schema("teacher_mirror")) != 448:
                raise RuntimeError("Expected native Fusion (368) and Mirror (448) inputs.")
        print(f"[Height DAgger] policy={STUDENT_DIM}D, action=29, student_only={self.cfg.student_only}")
