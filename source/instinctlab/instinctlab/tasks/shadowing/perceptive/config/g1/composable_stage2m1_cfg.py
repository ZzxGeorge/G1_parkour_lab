"""Stage 2M.1. C.2 and Step35 share one physical scene, but never a reference clock."""

from dataclasses import field

import torch
from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

import instinctlab.envs.mdp as instinct_mdp
from instinctlab.managers import DummyRewardCfg
from instinct_rl.amp_features import AMP_POLICY_TERMS
from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinct_rl.composable_parkour.stage2m1_scene import (
    SharedTerrain, bind_platforms, fusion_scan, label_routes, merge_step, partition,
)
from instinct_rl.composable_parkour.stage2m1_step import Stage2M1Step, StepSettings
from instinct_rl.composable_parkour.step35_motion import Step35Cache
from .composable_depth_stage4a_cfg import DepthStage4AState
from .composable_height_cfg import (
    AmpPolicyCfg, HeightCommandsCfg, HeightPolicyCfg, ScalarGroupCfg, teacher_policy,
)
from .composable_transition_cfg import reset_transition, transition_measurement
from .composable_v33a1_velocity import V33A1Velocity
from .composable_v33c2_cfg import ComposableV33C2Env, ComposableV33C2EnvCfg, V33C2Buffer, V33C2BufferCfg
from .mirror_teacher_cfg import _buffer, _configure_platforms, pelvis_position, pelvis_velocity
from .perceptive_vault_cfg import PhpTeacherPolicyObsCfg, TEACHER_TRACKING_DISTANCE_THRESHOLD
from .step35_buffer import Step35BufferCfg


class Stage2M1Buffer(V33C2Buffer):
    step35 = None

    def _make_plan(self, ids):
        from instinct_rl.composable_parkour.stage2m1_eval import EvaluationPlan

        return EvaluationPlan(self.cfg.eval_cases, len(ids), self.cfg.eval_seed, ids.device)

    def _reference_groups(self, ids):
        super()._reference_groups(ids)  # C.2 Full indices for REF initialization
        self.plan = None
        if self.cfg.eval_cases:
            self.plan = self._make_plan(ids)
            self.task_group = self.plan.task_group
        else:
            self.task_group = partition(ids, self.cfg.task_fractions)
        self.offset = int((self.task_group < 3).sum())
        # C.2 state tensors retain their native batch shape. The Step35 suffix is
        # inert in the C.2 skill machine and receives its own reset/command/done.
        self.sample_group = torch.where(self.task_group < 3, self.task_group, 0)
        return 2 * (self.sample_group != 1).long()

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        symmetric_augmentation_mask_buffer[env_ids] = False
        old = env_ids[env_ids < self.offset]
        if len(old):
            super().reset(old, symmetric_augmentation_mask_buffer)
            t = self.terrain
            t.short_box[old] = t.slot[old] == 15
            if self.plan is not None:
                self.plan.c2_terrain(self, old)
                t.place(old)
        ids = env_ids[env_ids >= self.offset]
        if len(ids):
            local = ids - self.offset
            self.step35.reset(local)
            bind_platforms(self.terrain, self.step35.terrain, ids, local, self.slot_map)

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        # Only Step35 native commands consume this sensor. C.2 REF resets use
        # the inherited fill_init_reference_state, including the UP IK bank.
        ids = env_ids[env_ids >= self.offset]
        if self.step35 is None or not len(ids):
            return
        values = self.step35.sample(ids - self.offset, env_origins[ids])
        data_buffer.validity[ids] = True
        for name, value in values.items():
            getattr(data_buffer, name)[ids, 0] = value


@configclass
class Stage2M1BufferCfg(V33C2BufferCfg):
    class_type: type = Stage2M1Buffer
    settings: SharedTerrain = field(default_factory=SharedTerrain)
    task_fractions: tuple = (.40, .15, .15, .15, .15)
    eval_cases: tuple = ()
    eval_seed: int = 42


class Stage2M1State(DepthStage4AState):
    """Reuse C.2 physical events without a critic, rewards, AMP or a camera."""

    def draw(self, ids):
        if self.buffer.plan is None:
            return super().draw(ids)
        starts = self.sampler.sample(self.group[ids], self.stats.levels)
        return self.buffer.plan.c2_starts(self, ids, starts)

    def _step_info(self, e):
        cancelled = self.commands.cancelled & ~self.commands.requires_cross & ~self.started
        complete = e.completed | (self.loco & e.timeout) | (
            cancelled & self.done & ~e.failed & ~e.unintended & ~e.timeout)
        return dict(task_group=self.buffer.task_group, entered=self.started.clone(), crossed=self.crossed.clone(),
                    wrong_edge=e.wrong, recovered=self.recovered.clone(), completed=complete, fall=e.fall,
                    timeout=e.timeout, episode_step=self.tick.clone())


def reset_mixed(env, env_ids):
    buf, scene = _buffer(env), env.scene
    old = env_ids[env_ids < buf.offset]
    if len(old):
        reset_transition(env, old)
    ids = env_ids[env_ids >= buf.offset]
    if len(ids):
        scene["platforms"].write_object_pose_to_sim(buf.terrain.poses(ids, scene.env_origins), env_ids=ids)
        robot = scene["robot"]
        data = robot.data
        root, q, qd = env.step35.initial(ids - buf.offset, scene.env_origins[ids], data.default_root_state[ids],
                                         data.default_joint_pos[ids], data.default_joint_vel[ids])
        robot.write_root_link_state_to_sim(root, env_ids=ids)
        robot.write_joint_state_to_sim(q, qd, env_ids=ids)
        env.transition.tick[ids] = 0


class Stage2M1Velocity(V33A1Velocity):
    def _publish(self, ids):
        buf = self.stage.buffer
        rows = self._ids[ids]
        if buf.plan is None:
            super()._publish(ids)
        else:
            buf.plan.publish(self.stage, rows[rows < buf.offset], self.vel_command_b)
        if buf.step35 is not None:
            step = rows[buf.offset:] if isinstance(ids, slice) else rows[rows >= buf.offset]
            quat = self._env.scene["robot"].data.root_link_quat_w[step]
            self.vel_command_b[step] = buf.step35.command(step - buf.offset, quat)


def mixed_outcome(env):
    """One physical verdict per outgoing decision, before Isaac resets any row."""
    s, top, heading, measured, command, reg = transition_measurement(env)
    stage = env.transition
    done = stage.advance(s, top, heading, measured, command, reg).clone()
    row = stage.step_info
    row.update(command=command.clone(), measured=measured, heading=heading)
    if env.step35 is not None:
        offset = stage.buffer.offset
        k = slice(offset, None)
        data = env.scene["robot"].data
        contact = env.scene.sensors["contact_forces"].data
        done[k], score = env.step35.advance(
            env.scene.env_origins[k], data.root_link_pos_w[k], data.root_link_quat_w[k], data.root_link_lin_vel_w[k],
            data.body_link_pos_w[k, env.step_feet], data.body_link_quat_w[k, env.step_feet],
            data.body_link_lin_vel_w[k, env.step_feet], data.joint_pos[k],
            contact.net_forces_w[k, env.step_bodies], command[k], s.body_force[k] >= stage.cfg.body_contact_n,
        )
        # A sensor read during physics (e.g. visualization) precedes the match.
        # Make the next native reference command observe the new side and tick.
        env.scene["motion_reference"]._is_outdated[k] = True
        merge_step(row, score, offset)
    env.stage2m1_step = env.extras["stage2m1"] = row
    return done


def support_plane(env, sensor_cfg, teacher, offset=.5):
    buf = _buffer(env)
    return fusion_scan(env.scene.sensors[sensor_cfg.name].data.pos_w[:, 2], env.scene.env_origins[:, 2],
                       buf.terrain.top, buf.task_group, offset)


def step_pelvis_position(env):
    position = pelvis_position(env)
    # With object coordinates the teacher expects its native box centre, not
    # the centre of the deeper, partly buried collider used in this scene.
    if env.cfg.coordinate_frame == "object" and env.step35 is not None:
        buf = _buffer(env)
        position[buf.offset:, 2] -= (buf.terrain.thickness - env.step35.terrain.thickness) / 2
    return position


def task_group(env):
    return _buffer(env).task_group[:, None].float()


def teacher_route(env, links):
    """Use the native Step35 tracking envelope only to mask labels, never to reset."""
    buf = _buffer(env)
    k = slice(buf.offset, None)
    threshold = TEACHER_TRACKING_DISTANCE_THRESHOLD
    lost = instinct_mdp.pos_far_from_ref(env, distance_threshold=threshold, check_at_keyframe_threshold=-1)
    lost |= instinct_mdp.projected_gravity_far_from_ref(
        env, projected_gravity_threshold=.8, z_only=False, check_at_keyframe_threshold=-1)
    limb = instinct_mdp.link_pos_far_from_ref(
        env, reference_cfg=links, distance_threshold=threshold, check_at_keyframe_threshold=-1)
    fresh = env.episode_length_buf == 0
    trusted = ~lost & (fresh | ~limb)
    walking = fresh | env.transition.reliable
    hits = env.scene.sensors["height_scanner"].data.ray_hits_w
    route, env.valid_labels = label_routes(buf.task_group, env.step35, env.scene.env_origins[k],
                                           hits[k], trusted[k], walking[k])
    return route


def teacher_valid(env):
    # The route group immediately precedes this group in both schema probing and step().
    return env.valid_labels


@configclass
class MixedObservations:
    policy: HeightPolicyCfg = HeightPolicyCfg()
    teacher_step35: PhpTeacherPolicyObsCfg | None = None
    teacher_fusion: AmpPolicyCfg | None = None
    task_group: ScalarGroupCfg | None = None
    teacher_route: ScalarGroupCfg | None = None
    teacher_valid_mask: ScalarGroupCfg | None = None


@configclass
class ComposableStage2M1EnvCfg(ComposableV33C2EnvCfg):
    task_fractions: tuple = (.40, .15, .15, .15, .15)
    step: StepSettings = field(default_factory=StepSettings)
    step35_teacher: Step35BufferCfg = Step35BufferCfg(terrain="late")
    step35_level: int = 2
    entry_initial_levels: tuple = (2, 2)
    height_initial_levels: tuple = (2, 2)
    size_initial_levels: tuple = (2, 2)
    fusion_loco_rewards_enabled: bool = False
    evaluation: bool = False
    eval_cases: tuple = ()
    expose_step35_teacher: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage2M1_995D"
        self.scene.num_envs = 2048
        self.transition.fixed_levels = self.v3.height.fixed_levels = self.v3.size.fixed_levels = (2, 2)
        self.observations = MixedObservations()
        self.rewards = DummyRewardCfg()
        self.terminations.outcome = TerminationTermCfg(func=mixed_outcome)
        self.events.reset_robot = EventTermCfg(func=reset_mixed, mode="reset")
        buffer = Stage2M1BufferCfg()
        self.scene.motion_reference.motion_buffers = {"mirror": buffer}
        template = self.scene.platforms.rigid_objects["MirrorPlatform0"]
        _configure_platforms(self.scene, buffer.settings, template=template, thickness=buffer.platform_thickness)
        self.commands.base_velocity.class_type = Stage2M1Velocity
        if not self.evaluation:
            obs = self.observations
            obs.teacher_fusion = teacher_policy(AmpPolicyCfg(), "loco")
            obs.teacher_fusion.height_scan.func = support_plane
            obs.task_group = ScalarGroupCfg(value=ObservationTermCfg(func=task_group))
            links = SceneEntityCfg("motion_reference", body_names=[
                f"{side}_{link}_link" for link in ("ankle_roll", "wrist_yaw") for side in ("left", "right")])
            obs.teacher_route = ScalarGroupCfg(value=ObservationTermCfg(func=teacher_route, params={"links": links}))
            obs.teacher_valid_mask = ScalarGroupCfg(value=ObservationTermCfg(func=teacher_valid))


@configclass
class ComposableStage2M1EnvCfg_PLAY(ComposableStage2M1EnvCfg):
    evaluation: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.eval_cases = ("step35_up_natural",)
        self.step.evaluation = True
        self.v3.reference.up_mode = "support_linear"
        self.events.base_com = self.events.physics_material = self.events.randomize_rigid_body_mass = None
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye = (3., -3., 1.6)
        self.viewer.lookat = (0., 0., 0.)


class ComposableStage2M1Env(ComposableV33C2Env):
    state_type = Stage2M1State

    def __init__(self, cfg, *args, **kwargs):
        buffer = cfg.scene.motion_reference.motion_buffers["mirror"]
        buffer.task_fractions = cfg.task_fractions
        buffer.eval_cases, buffer.eval_seed = tuple(cfg.eval_cases), int(cfg.seed or 0)
        if not cfg.evaluation or cfg.expose_step35_teacher:
            # Reuse the four native command terms, including the body-relative
            # reference pose, and only replace the independent velocity command.
            cfg.commands = HeightCommandsCfg(base_velocity=cfg.commands.base_velocity)
            policy = teacher_policy(PhpTeacherPolicyObsCfg(), "mirror")
            policy.global_pelvis_pos.func = step_pelvis_position
            policy.global_pelvis_vel.func = pelvis_velocity
            cfg.observations.teacher_step35 = policy
        super().__init__(cfg, *args, **kwargs)

    def _make_transition(self, buf):
        self.plan = buf.plan
        self.step35 = None
        if buf.offset < self.num_envs:
            cache = Step35Cache(buf.isaac_joint_names, buf.link_of_interests, buf.device)
            self.step35 = buf.step35 = Stage2M1Step(buf.task_group[buf.offset:] == 4, cache,
                                                    self.cfg.step35_teacher, self.cfg.step, links=buf.link_of_interests)
            self.step35.eval_plan = self.plan
            slots = buf.cfg.settings.sizes
            buf.slot_map = buf.group.new_tensor([slots.index(s) for s in self.cfg.step35_teacher.settings.sizes])
            self.step_feet = [self.scene["robot"].body_names.index(name) for name in BODIES[:2]]
            bodies = self.scene.sensors["contact_forces"].body_names
            self.step_bodies = [bodies.index(name) for name in BODIES]
        return super()._make_transition(buf)

    def _validate_observations(self, schema):
        if schema("policy") != STUDENT_SCHEMA:
            raise RuntimeError(f"Unexpected 2M.1 height policy schema: {schema('policy')}")
        if self.cfg.observations.teacher_step35 and sum(n for _, n in schema("teacher_step35")) != 448:
            raise RuntimeError("Expected the native Step35 448D observation.")
        if not self.cfg.evaluation and schema("teacher_fusion") != AMP_POLICY_TERMS:
            raise RuntimeError("Expected the native Fusion 368D observation.")
        print(f"[2M.1] policy=995D, task rows={_buffer(self).task_group.bincount(minlength=5).tolist()}, "
              f"platform slots={len(_buffer(self).terrain.slots)}, evaluation={self.cfg.evaluation}")
