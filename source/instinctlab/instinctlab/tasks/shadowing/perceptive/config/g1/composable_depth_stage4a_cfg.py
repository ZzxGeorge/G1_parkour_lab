"""Climb58 Stage 4A. C.2 owns physical events, a single camera clock feeds the depth student."""

from dataclasses import asdict

import torch
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2State
from instinctlab.managers import DummyRewardCfg
from .composable_height_cfg import HeightPolicyCfg
from .composable_v33c2_cfg import ComposableV33C2Env, ComposableV33C2EnvCfg
from .d435i_camera import D435iDepthCfg
from .depth_distillation_utils import (
    D435_OPTICAL_ROTATION, D435_POSITION, DEPTH_FAR_M, DEPTH_HEIGHT, DEPTH_HISTORY, DEPTH_NEAR_M,
    DEPTH_WIDTH, depth_projection,
)
from .depth_timing import CaptureClock, TappedDepthHistory
from .unified_depth_dagger_cfg import capture_depth_frame, configure_depth_camera, depth_image


def camera_metadata(cfg):
    """Resolve intrinsics so a deployment never needs the original SDK calibration file."""
    intrinsics, _ = depth_projection(cfg.depth_camera)
    camera = asdict(cfg.depth_camera)
    camera.pop("calibration_file", None)
    camera.update(zip(("fx", "fy", "ppx", "ppy"), intrinsics, strict=True))
    return dict(
        depth_camera=camera, depth_taps=list(cfg.depth_taps), depth_update_period_s=cfg.depth_update_period_s,
        depth_near_m=cfg.depth_near_m, depth_far_m=cfg.depth_far_m, depth_position=D435_POSITION,
        depth_optical_quaternion_wxyz=D435_OPTICAL_ROTATION, depth_noise_std_m=cfg.depth_noise_std_m,
        depth_dropout_prob=cfg.depth_dropout_prob, depth_frame="torso_link", depth_type="distance_to_image_plane",
    )


def tapped_depth(env):
    """One sample of the *delivered* image per control tick, including ticks without captures."""
    tick = env.common_step_counter
    reset = env._depth_reset_ids
    if env._depth_history is None or env._depth_tick != tick or reset is not None:
        image = depth_image(env)
        timestamp = env._depth_delivery.timestamp
        if env._depth_history is None:
            env._depth_history = TappedDepthHistory(image, timestamp, env.cfg.depth_taps)
        else:
            if env._depth_tick != tick:
                env._depth_history.append(image, timestamp)
            if reset is not None:
                env._depth_history.reset(reset, image[reset], timestamp[reset])
        env._depth_tick = tick
        env._depth_reset_ids = None
    return env._depth_history.read()[0]


@configclass
class DepthPolicyCfg(HeightPolicyCfg):
    depth_image = ObservationTermCfg(func=tapped_depth)

    def __post_init__(self):
        super().__post_init__()
        self.height_scan = None
        # The existing camera helper uses enable_corruption to select delivery/noise.
        # Explicitly keep every non-image term as clean as C.2's native 995D policy.
        self.enable_corruption = True
        for name, _ in STUDENT_SCHEMA[1:]:
            getattr(self, name).noise = None


@configclass
class DepthObservationsCfg:
    policy: DepthPolicyCfg = DepthPolicyCfg()
    teacher: HeightPolicyCfg | None = HeightPolicyCfg()


@configclass
class ComposableDepthStage4AEnvCfg(ComposableV33C2EnvCfg):
    depth_camera: D435iDepthCfg = D435iDepthCfg()
    depth_update_period_s: float = 1. / 30.
    depth_noise_std_m: float = .01
    depth_dropout_prob: float = .01
    depth_near_m: float = DEPTH_NEAR_M
    depth_far_m: float = DEPTH_FAR_M
    depth_taps: tuple = (12, 6, 2, 0)
    show_depth_camera: bool = False
    fusion_loco_rewards_enabled: bool = False
    entry_initial_levels: tuple = (2, 2)
    height_initial_levels: tuple = (2, 2)
    size_initial_levels: tuple = (2, 2)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage4A_6612D"
        self.scene.num_envs = 128
        # Reserve space for tiled cameras. C.2 inherits PhysX contact pools for thousands of replicas.
        self.sim.physx.gpu_max_rigid_contact_count = 2**22
        self.sim.physx.gpu_max_rigid_patch_count = 2**17
        # Allow two 16 s Ground runs toward each other plus the D435i viewing frusta.
        # Mirror's inactive kinematic meshes remain parked below the ground plane.
        self.scene.env_spacing = 56.
        self.transition.fixed_levels = self.entry_initial_levels
        self.v3.height.fixed_levels = self.height_initial_levels
        self.v3.size.fixed_levels = self.size_initial_levels
        self.observations = DepthObservationsCfg()
        self.rewards = DummyRewardCfg()
        configure_depth_camera(self)


@configclass
class ComposableDepthStage4AEnvCfg_PLAY(ComposableDepthStage4AEnvCfg):
    play_group: str = "all"

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 6
        self.scene.height_scanner = None
        self.observations.teacher = None
        self.observations.policy.enable_corruption = False
        self.transition.starts = ((1., 0., 0.),) * 3
        # Natural starts never consume an IK row. No training cache needed for Play.
        self.v3.reference.up_mode = "support_linear"
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye = (3., -3., 1.6)
        self.viewer.lookat = (0., 0., 0.)


class DepthStage4AState(V33C2State):
    """Preserve C.2 action commitment without running reward, trust or curriculum updates."""

    def _trusted(self, index):
        return torch.zeros_like(self.loco)

    def advance(self, s, top, heading, measured, command, regularizers):
        e = self._advance_events(s, top, heading, measured, command)
        # Contact and recovery drive the *next* command. Latch both even though
        # Stage 4A has no PPO metrics or reference tracking reward.
        self.stats.latch_contacts(self, s, e.core)
        self.just_recovered.copy_(e.recover)
        self.commands.update()
        self.step_info = self._step_info(e)
        return self.done

    def _step_info(self, e):
        # Snapshot before automatic reset, with phase aligned to the outgoing decision.
        return dict(
            group=self.group, phase=(~self.loco).long() + e.core + 2 * e.post,
            requires_cross=self.commands.requires_cross.clone(), recovered=self.recovered.clone(),
            success=e.completed, fall=e.fall,
        )


class ComposableDepthStage4AEnv(ComposableV33C2Env):
    state_type = DepthStage4AState

    def __init__(self, cfg, *args, **kwargs):
        if getattr(cfg, "play_group", "all") != "all":
            groups = {"loco": (1., 0., 0.), "up": (0., 1., 0.), "down": (0., 0., 1.)}
            cfg.group_fractions = groups[cfg.play_group]
        cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions = cfg.group_fractions
        configure_depth_camera(cfg)  # resolve final camera overrides before spawning
        self._init_depth(cfg)
        super().__init__(cfg, *args, **kwargs)

    def _init_depth(self, cfg):
        phase = 0.
        if cfg.depth_camera.randomize_capture_phase and cfg.observations.policy.enable_corruption:
            generator = torch.Generator().manual_seed(int(cfg.seed or 0))
            phase = float(torch.rand((), generator=generator)) * cfg.depth_update_period_s
        # InstinctRlEnv.step uses scheduled_camera_step when this clock is present.
        self._depth_capture_clock = CaptureClock(cfg.depth_update_period_s, phase)
        self._depth_history = self._depth_reset_ids = self._depth_preview = None

    def _validate_observations(self, schema):
        expected = (*STUDENT_SCHEMA[1:], ("depth_image", DEPTH_HISTORY * DEPTH_HEIGHT * DEPTH_WIDTH))
        if schema("policy") != expected:
            raise RuntimeError(f"Unexpected Stage 4A depth observation: {schema('policy')}")
        if self.cfg.observations.teacher is not None and schema("teacher") != STUDENT_SCHEMA:
            raise RuntimeError("Stage 4A requires the native C.2 height observation as teacher input.")
        print(f"[Stage4A] policy=6612 teacher={995 if self.cfg.observations.teacher else 'off'} "
              f"depth=4x32x48 taps={self.cfg.depth_taps} control={self.step_dt:g}s")

    def _capture_depth_frame(self):
        capture_depth_frame(self)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_depth(env_ids)

    def _reset_depth(self, env_ids):
        self._depth_reset_ids = env_ids
        self._depth_image_stamp = -1
        if getattr(self, "_depth_frames", None) is not None:
            # The existing frame helper will reseed just these queues from the
            # reset rerender, before tapped_depth prefills their control history.
            self._depth_frames[env_ids] = -1

    def step(self, action):
        _, times = self._depth_history.read()
        age_ms = ((self._depth_capture_clock.now - times[:, -1]) * 1000).float()
        distinct = (1 + (times[:, 1:] != times[:, :-1]).sum(1)).float()
        result = super().step(action)
        self.extras["stage4a"] = dict(self.transition.step_info, age_ms=age_ms, distinct_frames=distinct)
        if self.cfg.show_depth_camera and self.sim.has_gui():
            self._preview()
        return result

    def _preview(self):
        from .depth_camera_preview import DepthCameraPreview

        if self._depth_preview is None:
            self._depth_preview = DepthCameraPreview(list(range(4)), [""] * 4,
                                                     self.cfg.depth_near_m, self.cfg.depth_far_m)
        idx = self.cfg.viewer.env_index
        images, times = self._depth_history.read()
        ages = (self._depth_capture_clock.now - times[idx]) * 1000
        vx, vy, wz = self.command_manager.get_command("base_velocity")[idx].tolist()
        for label, tap, age in zip(self._depth_preview.labels, self.cfg.depth_taps, ages.tolist()):
            label.text = f"t-{tap} | {age:.0f} ms | cmd {vx:.2f} {vy:.2f} {wz:.2f}"
        self._depth_preview.update(images[idx])

    def close(self):
        if self._depth_preview is not None:
            self._depth_preview.close()
            self._depth_preview = None
        super().close()
