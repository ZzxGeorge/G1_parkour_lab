"""Stage 4A.1. Keep the clean C.2 teacher and randomize only the visual student's sensors."""

from dataclasses import field
from functools import partial

from isaaclab.utils import configclass

from instinct_rl.composable_parkour.depth_stage5a import PushCfg
from .composable_depth_stage4a_cfg import ComposableDepthStage4AEnv, ComposableDepthStage4AEnvCfg, DepthStage4AState
from .composable_depth_stage5a_cfg import ComposableDepthStage5AEnvCfg_PLAY, Stage5APolicyCfg
from .masked_transition_depth_ppo_cfg import DepthPpoRandomizationCfg
from .stage5a_sensors import (
    Stage5ASensorCfg, capture_depth_frame, init_sensor_state, install_camera,
    reset_sensors, sensor_metrics, set_sensor_iteration,
)


@configclass
class ComposableDepthStage4A1EnvCfg(ComposableDepthStage4AEnvCfg):
    depth_dr: DepthPpoRandomizationCfg = DepthPpoRandomizationCfg()
    sensors: Stage5ASensorCfg = field(default_factory=lambda: Stage5ASensorCfg(curriculum_enabled=False, fixed_alpha=1.))
    push: PushCfg = field(default_factory=lambda: PushCfg(enabled=False))
    stage5a_iteration: int = 0  # Existing sensor clock hook, including the first capture on resume.

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage4A1_6612D"
        self.scene.num_envs = 2048
        # Retain 4A's native HeightPolicyCfg and its own clean history. Only the
        # four current proprioceptive terms and the delivered depth taps change.
        self.observations.policy = Stage5APolicyCfg()
        self.v3.perturbation_enabled = False
        self.events.physics_material.params.update(
            static_friction_range=(.4, 1.3), dynamic_friction_range=(.4, 1.1),
            restitution_range=(0., .5), num_buckets=64, make_consistent=True,
        )


@configclass
class ComposableDepthStage4A1EnvCfg_PLAY(ComposableDepthStage5AEnvCfg_PLAY):
    """Use the same standalone 4A visual player and nominal dynamics as 5A.1."""

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage4A1_6612D_Play"


class DepthStage4A1State(DepthStage4AState):
    def _step_info(self, e):
        # These fields belong to the completed episode and must survive auto-reset.
        return dict(super()._step_info(e), timeout=e.timeout, core_timeout=self.core_timeout.clone(),
                    source=self.source.clone())


class ComposableDepthStage4A1Env(ComposableDepthStage4AEnv):
    state_type = DepthStage4A1State

    def _init_depth(self, cfg):
        if cfg.push.enabled:
            raise ValueError("Stage 4A.1 does not apply velocity pushes. Use env.push.enabled=false.")
        init_sensor_state(self, cfg, with_reference=False)

    def load_managers(self):
        install_camera(self)
        super().load_managers()

    def _make_transition(self, buf):
        stage = super()._make_transition(buf)
        stage.sensor_metrics = partial(sensor_metrics, self)
        return stage

    def set_stage5a_iteration(self, completed_iterations):
        set_sensor_iteration(self, completed_iterations)

    def _capture_depth_frame(self):
        capture_depth_frame(self)

    def _reset_depth(self, env_ids):
        reset_sensors(self, env_ids)
