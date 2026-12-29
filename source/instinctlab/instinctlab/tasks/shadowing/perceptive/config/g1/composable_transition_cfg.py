"""Stage 3A. One continuous policy, isolated ascent/descent attempts, no teacher runtime."""

from dataclasses import field

import torch

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.rsi_bins import full_start_indices
from instinct_rl.composable_parkour.transition_match import EntryMatchCfg, EntryMatcher, TransitionGeometry
from instinct_rl.composable_parkour.transition_sampling import (
    EDGE, GROUND, REF, UP, TransitionSettings, fixed_groups, platform_command, platform_plan,
)
from instinct_rl.composable_parkour.transition_stage3 import TransitionState
from instinctlab.tasks.locomotion.mdp.amp_rewards import joint_power
from .composable_height_cfg import (
    AmpPolicyCfg, ComposableHeightEnv, ComposableHeightEnvCfg, HeightPolicyCfg, ScalarGroupCfg,
)
from .composable_velocity import ComposableVelocity, ComposableVelocityCfg
from .mirror_buffer import MirrorBuffer, MirrorBufferCfg
from .mirror_teacher_cfg import _buffer


class TransitionBuffer(MirrorBuffer):
    """The reference is a reset source and a training-side comparison, never a termination clock."""

    def _reference_groups(self, ids):
        self.sample_group = fixed_groups(ids, self.cfg.group_fractions)
        self.full = full_start_indices(self.cache, self.cfg)
        # Both retention platforms and descents occupy x in [-depth, 0] relative to the exit.
        return 2 * (self.sample_group != UP).long()

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        ids = self.env_ids_to_assigned_ids(env_ids)
        self.group[ids] = 2 * (self.sample_group[ids] != UP).long() + torch.randint(2, ids.shape, device=self.device)
        super().reset(env_ids, symmetric_augmentation_mask_buffer)
        self.start_index[ids] = self.full[self.group[ids]]


@configclass
class TransitionBufferCfg(MirrorBufferCfg):
    class_type: type = TransitionBuffer
    terrain: str = "square"
    rsi: bool = False
    group_fractions: tuple = (.20, .35, .45)
    up_full_start_frame: int = 44
    down_full_start_frame: int = 250


def reset_transition(env, env_ids):
    """Place the platform and write exactly one initial state per reset row."""
    ids, scene, task = env_ids, env.scene, env.transition
    buf, robot = _buffer(env), scene["robot"]
    starts = task.draw(ids)
    ref = starts.source == REF
    flat = task.loco[ids] & (starts.loco_type == GROUND)
    origins = scene.env_origins
    poses = buf.terrain.poses(ids, origins, hidden=flat)
    scene["platforms"].write_object_pose_to_sim(poses, env_ids=ids)

    edge = origins[ids] + buf.edge_origin[ids]
    basis = buf.edge_basis[ids]
    normal = torch.atan2(basis[:, 1, 0], basis[:, 0, 0])
    yaw = normal + starts.yaw
    root = robot.data.default_root_state[ids].clone()
    z = root[:, 2] - (flat | task.up[ids]) * buf.terrain.top[ids]
    local = torch.stack((-starts.distance, starts.lateral, z), dim=1)
    root[:, :3] = edge + torch.bmm(basis, local[..., None]).squeeze(2)
    root[:, 3:7] = 0.
    root[:, 3], root[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    root[:, 7:] = 0.
    q, qd = robot.data.default_joint_pos[ids], robot.data.default_joint_vel[ids]

    # No trajectory write takes place after reset. Only the ref subset uses sampled poses.
    reference = scene["motion_reference"].get_init_reference_state(ids[ref])
    initial = torch.cat((reference.base_pos_w, reference.base_quat_w,
                         reference.base_lin_vel_w, reference.base_ang_vel_w), 1)
    jitter = (2 * torch.rand_like(initial[:, :2]) - 1) * task.cfg.ref_xy_noise
    if hasattr(task, "fit_ref_noise"):
        jitter = task.fit_ref_noise(ids[ref], jitter)
    initial[:, :2] += jitter
    root[ref] = initial
    q[ref] = reference.joint_pos + (2 * torch.rand_like(reference.joint_pos) - 1) * task.cfg.ref_joint_noise
    qd[ref] = reference.joint_vel
    robot.write_root_link_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(q, qd, env_ids=ids)
    local = torch.bmm((root[:, :3] - edge)[:, None], basis).squeeze(1)
    w, x, y, z = root[:, 3:7].unbind(1)
    heading = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)) - normal
    task.reset(ids, starts, local, heading)


class TransitionVelocity(ComposableVelocity):
    """Keep Fusion's ordinary draws. Skill commands change only at physical milestones."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage = env.transition
        self.plan = torch.zeros_like(self.vel_command_b)

    def _resample(self, env_ids):
        ids = self._ids[env_ids]
        if not len(ids):
            return
        super()._resample(ids)
        stage = self.stage
        on_box = stage.loco[ids] & (stage.loco_type[ids] != GROUND)
        self.plan[ids] = platform_plan(self.vel_command_b[ids], stage.loco_type[ids] == EDGE, stage.heading[ids])
        # Platform retention plans need a shorter horizon than unbounded ground draws.
        hold = torch.empty_like(self.time_left[ids]).uniform_(*stage.cfg.platform_hold_s)
        if hasattr(stage, "fit_platform_plan"):
            self.plan[ids], hold = stage.fit_platform_plan(ids, self.plan[ids], hold, on_box)
        self.time_left[ids] = torch.where(on_box, hold, self.time_left[ids])
        self.segment[ids] = torch.where(on_box, -1, self.segment[ids])
        self.sequence[ids] = torch.where(on_box, -1, self.sequence[ids])

    def _publish(self, ids):
        stage = self.stage
        surface = stage.loco_type[ids]
        margin, geometry = stage.cfg.platform_margin, {}
        if hasattr(stage, "fit_platform_plan"):
            margin = stage.platform_margin[ids]
            geometry = dict(depth=stage.depth[ids], span=stage.span[ids])
        plan = platform_command(self.plan[ids], stage.xy[ids], stage.heading[ids], self.time_left[ids],
                                margin, surface == EDGE, self.tracking_ranges[0][1], **geometry)
        loco = torch.where((surface == GROUND)[:, None], self.vel_command_b[ids], plan)
        self.vel_command_b[ids] = torch.where(stage.loco[ids, None], loco, stage.skill_command()[ids])

    def reset(self, env_ids=None):
        logs = super().reset(env_ids)
        self._publish(slice(None) if env_ids is None else env_ids)
        return logs

    def compute(self, dt):
        super().compute(dt)
        # Isaac calls this after termination, reward and auto-reset. Thus the action
        # causing recovery was still conditioned and scored on the approach command.
        self._publish(slice(None))


@configclass
class TransitionCommandsCfg:
    base_velocity = ComposableVelocityCfg(class_type=TransitionVelocity)


def keep_weights(env):
    return env.transition.keep


def privileged(env):
    stage = env.transition
    data = env.scene["robot"].data
    phase = stage.phase_vectors[stage.phase]
    remaining = torch.where(stage.recovered, env.follow_steps[stage.post] - stage.post_ticks,
                            stage.deadline - stage.tick).float() * env.step_dt
    return torch.cat((data.root_lin_vel_b, stage.xy, stage.heading.cos()[:, None], stage.heading.sin()[:, None],
                      stage.loads / 300., phase, stage.group[:, None].float(), remaining[:, None]), dim=1)


@configclass
class TransitionCriticCfg(AmpPolicyCfg):
    training_state = ObservationTermCfg(func=privileged)

    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False


@configclass
class TransitionObservationsCfg:
    policy: HeightPolicyCfg = HeightPolicyCfg()
    critic: TransitionCriticCfg = TransitionCriticCfg()
    action_keep: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=keep_weights))


def transition_measurement(env):
    """Outgoing physical state before automatic resets, shared across Stage 3 tasks."""
    buf, stage = _buffer(env), env.transition
    robot = env.scene["robot"].data
    basis = buf.edge_basis
    contact = env.scene.sensors["contact_forces"].data
    state = env.geometry.measure(
        robot, contact.net_forces_w, ~stage.up,
        env.scene.env_origins + buf.edge_origin, basis, buf.terrain.top,
        flat=stage.loco & (stage.loco_type == GROUND),
        force_history=contact.net_forces_w_history,
        depth=stage.depth, span=stage.span,
    )
    # Use the same yaw-frame COM velocity and world yaw rate as Fusion's tracking kernels.
    yaw = robot.heading_w
    c, s = yaw.cos(), yaw.sin()
    vx, vy = robot.root_lin_vel_w[:, :2].unbind(1)
    measured = torch.stack((c * vx + s * vy, c * vy - s * vx, robot.root_ang_vel_w[:, 2]), 1)
    heading = yaw - torch.atan2(basis[:, 1, 0], basis[:, 0, 0])
    command = env.command_manager.get_command("base_velocity")
    regularizers = (mdp.action_rate_l2(env), mdp.joint_pos_limits(env), joint_power(env))
    return state, buf.terrain.top, heading, measured, command, regularizers


def transition_outcome(env):
    """Sole owner of the 50 Hz state advance. RewardManager reads its cached result next."""
    state, top, heading, measured, command, regularizers = transition_measurement(env)
    buf, stage, robot = _buffer(env), env.transition, env.scene["robot"].data
    match = env.matcher.score(state, stage.down) if env.matcher is not None else stage.vx.new_zeros(stage.vx.shape)
    # Only reference resets use a proximity gate for the frozen action anchor.
    # A reference ending or drifting away never stops the robot or the episode.
    tick = buf.start_index + stage.tick + 1
    bounded = torch.minimum(tick, buf.end_index)
    target = env.local_reference[buf.group, bounded]
    q = buf.cache.data["joint_pos"][buf.group, bounded]
    trusted = ((tick < buf.end_index) & ((state.root - target).norm(dim=1) < .35)
               & ((robot.joint_pos - q).square().mean(dim=1) < .45**2))
    return stage.advance(state, top, heading, measured, command, match, trusted, regularizers)


def transition_reward(env):
    # Isaac Lab multiplies additive rewards by dt. Convert the net per-step return back to a rate once.
    return env.transition.reward / env.step_dt


@configclass
class TransitionRewardsCfg:
    transition = RewardTermCfg(func=transition_reward, weight=1.)


@configclass
class TransitionTerminationsCfg:
    # Finite-horizon task including the recovery window. A failed deadline is a terminal outcome.
    outcome = TerminationTermCfg(func=transition_outcome)


@configclass
class ComposableTransitionEnvCfg(ComposableHeightEnvCfg):
    student_only: bool = True
    commands: TransitionCommandsCfg = TransitionCommandsCfg()
    transition: TransitionSettings = field(default_factory=TransitionSettings)
    entry_match_enabled: bool = True
    entry_match: EntryMatchCfg = field(default_factory=EntryMatchCfg)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Transition995D"
        self.scene.num_envs = 2048
        self.episode_length_s = max(self.transition.timeout_s) + self.transition.turn_s
        self.scene.motion_reference.motion_buffers = {"mirror": TransitionBufferCfg()}
        self.events.reset_robot = EventTermCfg(func=reset_transition, mode="reset")
        self.observations = TransitionObservationsCfg()
        self.rewards = TransitionRewardsCfg()
        self.terminations = TransitionTerminationsCfg()


class ComposableTransitionEnv(ComposableHeightEnv):
    def _make_transition(self, buf):
        return TransitionState(buf.sample_group, self.cfg.transition, self.step_dt, self.geometry.limits)

    def load_managers(self):
        # Sensors have initialized their physical views. ObservationManager probes
        # term sizes in its constructor, so the training state must already exist.
        buf = _buffer(self)
        cfg = self.cfg.transition
        self.geometry = TransitionGeometry(self.scene["robot"].body_names,
                                           self.scene.sensors["contact_forces"].body_names, self.device)
        self.transition = self._make_transition(buf)
        self.follow_steps = torch.tensor([cfg.follow_s, cfg.follow_s, cfg.turn_s, cfg.turn_s],
                                         device=self.device).div(self.step_dt).round().long()
        self.matcher = EntryMatcher(buf.cache, buf.link_of_interests, self.cfg.entry_match) if (
            self.cfg.entry_match_enabled) else None
        self.local_reference = torch.bmm(buf.cache.data["base_pos_w"] - buf.cache.edge_origin[:, None],
                                         buf.cache.edge_basis)
        super().load_managers()
