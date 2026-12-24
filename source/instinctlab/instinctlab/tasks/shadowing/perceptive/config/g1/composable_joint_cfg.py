"""Stage 3 joint task. Only the training side gains a clean AMP and supervision channel."""

from dataclasses import field

import torch
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from instinct_rl.amp_fusion.features import ENDPOINT_BODIES, policy_state
from instinct_rl.composable_parkour.erem import Erem, EremCfg
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.joint_gait import GaitCfg
from instinct_rl.composable_parkour.joint_stage3 import JointTransitionState
from .composable_height_cfg import ScalarGroupCfg
from .composable_transition_cfg import ComposableTransitionEnv, ComposableTransitionEnvCfg, TransitionObservationsCfg
from .joint_walk import JointWalk


def joint_state(env):
    """One raw frame, relative sensor height, frame gate, reset ID and outgoing progress.

    The algorithm snapshots this on act(). A reset changes the generation and
    invalidates the transition even when a simulator wrapper omits a done flag.
    """
    stage = env.transition
    clean = policy_state(env.scene["robot"].data, env.amp_endpoints)
    height = env.scene.sensors["height_scanner"].data.pos_w[:, 2] - stage.support_z
    return torch.cat((clean, torch.stack((height, stage.amp_gate, stage.generation, stage.amp_progress), 1)), 1)


@configclass
class JointObservationsCfg(TransitionObservationsCfg):
    joint_state: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=joint_state))


@configclass
class ComposableJointEnvCfg(ComposableTransitionEnvCfg):
    group_fractions: tuple = (.35, .30, .35)
    fusion_loco_rewards_enabled: bool = True
    fusion_rewards: dict = field(default_factory=dict)  # Populated from the selected checkpoint.
    erem: EremCfg = field(default_factory=EremCfg)
    gait: GaitCfg = field(default_factory=GaitCfg)

    def __post_init__(self):
        super().__post_init__()
        self.scene.motion_reference.motion_buffers["mirror"].group_fractions = self.group_fractions
        self.observations = JointObservationsCfg()
        # Match Fusion's air/contact timers. The physical stage still classifies
        # support from raw forces with the original Climb58 thresholds.
        self.scene.contact_forces.track_air_time = True
        self.scene.contact_forces.force_threshold = 1.
        self.scene.contact_forces.update_period = self.sim.dt
        self.run_name = "Joint995D_EREM"


class ComposableJointEnv(ComposableTransitionEnv):
    def _make_transition(self, buf):
        robot = self.scene["robot"]
        self.amp_endpoints = torch.tensor([robot.body_names.index(name) for name in ENDPOINT_BODIES],
                                          device=self.device)
        stage = JointTransitionState(buf, self.cfg, self.step_dt, self.geometry.limits,
                                     self.scene.env_origins[:, 2], robot.data, environment_options(self.cfg))
        if self.cfg.erem.enabled:
            stage.erem = Erem(buf.cache, buf.link_of_interests, self.cfg.erem, stage)
        return stage

    def load_managers(self):
        super().load_managers()
        self.transition.walk = JointWalk(self, self.cfg.fusion_rewards, self.cfg.fusion_loco_rewards_enabled)
