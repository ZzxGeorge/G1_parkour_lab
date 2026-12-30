"""Climb58 Stage 5A. Keep the full C.2 training task behind the 4A camera interface."""

from dataclasses import asdict, field
from functools import partial

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.depth_stage4a import DEPTH_SCHEMA
from instinct_rl.composable_parkour.depth_stage5a import DepthStage5AState, PushCfg
from .composable_depth_stage4a_cfg import ComposableDepthStage4AEnv, ComposableDepthStage4AEnvCfg_PLAY, DepthPolicyCfg
from .composable_height_cfg import ScalarGroupCfg
from .composable_joint_cfg import joint_state
from .composable_v3_cfg import V3CriticCfg
from .composable_v33c2_cfg import ComposableV33C2Env, ComposableV33C2EnvCfg
from .d435i_camera import D435iDepthCfg
from .depth_distillation_utils import DEPTH_FAR_M, DEPTH_NEAR_M
from .masked_transition_depth_ppo_cfg import DepthPpoRandomizationCfg
from .stage5a_sensors import (
    PROPRIO_NOISE_TERMS, Stage5ASensorCfg, capture_depth_frame, init_sensor_state, install_camera,
    noisy_proprio, reset_sensors, sensor_metrics, set_sensor_iteration, tapped_depth,
)
from .unified_depth_dagger_cfg import configure_depth_camera


def keep_context(env):
    return env.transition.keep_context()


@configclass
class Stage5APolicyCfg(DepthPolicyCfg):
    def __post_init__(self):
        super().__post_init__()
        self.depth_image.func = tapped_depth
        # Corrupt only the newest sample before Isaac inserts it into the term's history.
        # Leave 4A's noise=None in place so the manager does not add a second draw.
        for name in PROPRIO_NOISE_TERMS:
            term = getattr(self, name)
            term.func, term.params = noisy_proprio, {"name": name}


@configclass
class Stage5AReferenceCfg(DepthPolicyCfg):
    def __post_init__(self):
        super().__post_init__()
        self.depth_image.func = tapped_depth
        self.depth_image.params = {"reference": True}


@configclass
class Stage5AObservationsCfg:
    policy: Stage5APolicyCfg = Stage5APolicyCfg()
    critic: V3CriticCfg = V3CriticCfg()
    joint_state: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=joint_state))
    reference: Stage5AReferenceCfg = Stage5AReferenceCfg()
    keep_context: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=keep_context))


@configclass
class ComposableDepthStage5AEnvCfg(ComposableV33C2EnvCfg):
    depth_camera: D435iDepthCfg = D435iDepthCfg()
    depth_update_period_s: float = 1. / 30.
    depth_noise_std_m: float = .01
    depth_dropout_prob: float = .01
    depth_near_m: float = DEPTH_NEAR_M
    depth_far_m: float = DEPTH_FAR_M
    depth_taps: tuple = (12, 6, 2, 0)
    show_depth_camera: bool = False
    depth_dr: DepthPpoRandomizationCfg = DepthPpoRandomizationCfg()
    sensors: Stage5ASensorCfg = field(default_factory=Stage5ASensorCfg)
    push: PushCfg = field(default_factory=PushCfg)
    stage5a_iteration: int = 0
    entry_initial_levels: tuple = (2, 2)
    height_initial_levels: tuple = (2, 2)
    size_initial_levels: tuple = (2, 2)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage5A_6612D"
        self.scene.num_envs = 128
        self.scene.env_spacing = 56.
        self.sim.physx.gpu_max_rigid_contact_count = 2**22
        self.sim.physx.gpu_max_rigid_patch_count = 2**17
        self.transition.fixed_levels = self.entry_initial_levels
        self.v3.height.fixed_levels = self.height_initial_levels
        self.v3.size.fixed_levels = self.size_initial_levels
        self.v3.replay_augmentation_enabled = False
        self.v3.perturbation_enabled = False
        # Inherit the robot-only startup material selector, torso COM and
        # torso/ankle/wrist mass draws. Keep the plane and all 16 boxes intact.
        self.events.physics_material.params.update(
            static_friction_range=(.2, 1.3), dynamic_friction_range=(.2, 1.1),
            restitution_range=(0., .5), num_buckets=64, make_consistent=True,
        )
        self.observations = Stage5AObservationsCfg()
        configure_depth_camera(self)


@configclass
class ComposableDepthStage5AEnvCfg_PLAY(ComposableDepthStage4AEnvCfg_PLAY):
    """Use the standalone 4A Play environment, with nominal robot dynamics as well."""

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage5A_6612D_Play"
        self.events.physics_material = None
        self.events.base_com = None
        self.events.randomize_rigid_body_mass = None
        self.depth_camera.play_delay_s = .02


class ComposableDepthStage5AEnv(ComposableV33C2Env):
    state_type = DepthStage5AState

    def __init__(self, cfg, *args, **kwargs):
        configure_depth_camera(cfg)  # camera intrinsics from the checkpoint are now bound
        init_sensor_state(self, cfg)
        super().__init__(cfg, *args, **kwargs)

    def load_managers(self):
        # The scene's camera views now exist. Set the real transforms once
        # before the observation manager probes any sensor terms.
        install_camera(self)
        super().load_managers()

    def _make_transition(self, buf):
        stage = super()._make_transition(buf)
        stage.joint_config.update(sensors=asdict(self.cfg.sensors), depth_dr=asdict(self.cfg.depth_dr))
        stage.sensor_metrics = partial(sensor_metrics, self)
        return stage

    def _validate_observations(self, schema):
        for group in ("policy", "reference"):
            if schema(group) != DEPTH_SCHEMA:
                raise RuntimeError(f"Unexpected Stage 5A {group} input: {schema(group)}")
        if schema("keep_context") != (("value", 4),) or "height_scan" not in dict(schema("critic")):
            raise RuntimeError("Stage 5A requires decision tags and the C.2 privileged critic.")

    def set_stage5a_iteration(self, completed_iterations):
        set_sensor_iteration(self, completed_iterations)

    def _capture_depth_frame(self):
        capture_depth_frame(self)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        reset_sensors(self, env_ids)

    def step(self, action):
        self.transition.push.before_physics(self.transition, self.scene["robot"].write_root_com_velocity_to_sim)
        result = super().step(action)
        if self.cfg.show_depth_camera and self.sim.has_gui():
            ComposableDepthStage4AEnv._preview(self)
        return result

    def close(self):
        if self._depth_preview is not None:
            self._depth_preview.close()
            self._depth_preview = None
        super().close()
