"""Stage 3 V3. Commands select the next action's mode before the observation is built."""

from dataclasses import field

import torch
from isaaclab.managers import ObservationTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinct_rl.amp_fusion.features import ENDPOINT_BODIES
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.joint_gait import GaitCfg
from instinct_rl.composable_parkour.v3_stage3 import V3Settings, V3State
from .composable_height_cfg import ScalarGroupCfg
from .composable_joint_cfg import ComposableJointEnv, JointObservationsCfg
from .composable_transition_cfg import (
    ComposableTransitionEnvCfg, TransitionBuffer, TransitionBufferCfg, TransitionCriticCfg,
    TransitionVelocity, transition_measurement,
)
from .composable_velocity import ComposableVelocityCfg
from .mirror_buffer import MirrorBuffer


class V3Buffer(TransitionBuffer):
    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        # _reference_groups already assigned originals 0 and 2. Skip Joint's random reflection.
        MirrorBuffer.reset(self, env_ids, symmetric_augmentation_mask_buffer)
        ids = self.env_ids_to_assigned_ids(env_ids)
        self.start_index[ids] = self.full[self.group[ids]]


class V3Velocity(TransitionVelocity):
    def _publish(self, ids):
        super()._publish(ids)
        # Both on reset and after step(), publish happens before policy/teacher observations.
        self.stage.begin_action(self.vel_command_b, ids)


@configclass
class V3CommandsCfg:
    base_velocity = ComposableVelocityCfg(class_type=V3Velocity)


def v3_state(env):
    stage = env.transition
    return torch.cat((stage.entry_command, stage.source[:, None], stage.core[:, None]), dim=1)


def v3_privileged(env):
    stage = env.transition
    # Retain the existing 16 privileged slots. Replace the old five phase bits
    # with commitment, the local clock and the command at entry.
    clock = (stage.core_ticks / stage.core_duration).clamp_max(1.)
    remaining = torch.where(stage.recovered, stage.post_length - stage.post_ticks,
                            stage.deadline - stage.tick).float() * env.step_dt
    return torch.cat((env.scene["robot"].data.root_lin_vel_b, stage.xy,
                      stage.heading.cos()[:, None], stage.heading.sin()[:, None], stage.loads / 300.,
                      stage.core[:, None], clock[:, None], stage.entry_command,
                      stage.group[:, None], remaining[:, None]), dim=1)


@configclass
class V3CriticCfg(TransitionCriticCfg):
    training_state = ObservationTermCfg(func=v3_privileged)


@configclass
class V3ObservationsCfg(JointObservationsCfg):
    critic: V3CriticCfg = V3CriticCfg()
    v3_state: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=v3_state))


def v3_outcome(env):
    return env.transition.advance(*transition_measurement(env))


@configclass
class ComposableV3EnvCfg(ComposableTransitionEnvCfg):
    commands: V3CommandsCfg = V3CommandsCfg()
    group_fractions: tuple = (.35, .30, .35)
    fusion_loco_rewards_enabled: bool = True
    fusion_rewards: dict = field(default_factory=dict)
    gait: GaitCfg = field(default_factory=GaitCfg)
    v3: V3Settings = field(default_factory=V3Settings)
    entry_match_enabled: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3V3_995D"
        self.scene.motion_reference.motion_buffers = {
            "mirror": TransitionBufferCfg(class_type=V3Buffer, group_fractions=self.group_fractions)
        }
        self.scene.contact_forces.track_air_time = True
        self.scene.contact_forces.force_threshold = 1.
        self.scene.contact_forces.update_period = self.sim.dt
        self.observations = V3ObservationsCfg()
        self.terminations.outcome = TerminationTermCfg(func=v3_outcome)


class ComposableV3Env(ComposableJointEnv):
    state_type = V3State

    def _make_transition(self, buf):
        robot = self.scene["robot"]
        self.amp_endpoints = torch.tensor([robot.body_names.index(name) for name in ENDPOINT_BODIES],
                                          device=self.device)
        return self.state_type(buf, self.cfg, self.step_dt, self.geometry.limits,
                               self.scene.env_origins[:, 2], robot.data, environment_options(self.cfg))
