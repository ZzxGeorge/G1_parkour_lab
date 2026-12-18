"""Distil a frozen unified height PPO into an RTX depth-camera student."""

from copy import deepcopy
import math
import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    LocoTeacherPolicyObsCfg, OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)
from .masked_transition_ppo_cfg import G1MaskedTransitionPpoEnvCfg, G1MaskedTransitionPpoEnv
from . import masked_transition_utils as task
from .d435i_camera import D435iCameraCfg, D435iDepthCfg
from .depth_timing import CaptureClock, DepthDelivery
from .depth_distillation_utils import (
    D435_POSITION, D435_OPTICAL_ROTATION, DEPTH_HEIGHT, DEPTH_WIDTH, DEPTH_HISTORY,
    DEPTH_NEAR_M, DEPTH_FAR_M, preprocess_depth, depth_projection, depth_ray_grid, remap_depth,
)


PROPRIO_TERMS = OMNI_LOCO_OBSERVATION_TERMS[1:]
PROPRIO_DIMS = OMNI_LOCO_OBSERVATION_DIMS[1:]


def depth_image(env):
    capture_depth_frame(env)
    return env._depth_delivery.read(env._depth_capture_clock.now)


def capture_depth_frame(env):
    # Cache once per control step: normalization/diagnostics must not resample noise.
    stamp = (env.common_step_counter, env._depth_capture_clock.frames)
    if getattr(env, "_depth_image_stamp", -1) != stamp:
        camera = env.scene["depth_camera"]
        raw = camera.data.output["distance_to_image_plane"]
        if getattr(env, "_depth_ray_grid", None) is None:
            env._depth_ray_grid = depth_ray_grid(env.cfg.depth_camera, raw.device, raw.dtype)
        frames = camera.frame.clone()
        first = getattr(env, "_depth_frames", None) is None
        changed = torch.ones_like(frames, dtype=torch.bool) if first else frames != env._depth_frames
        noise = env.cfg.observations.policy.enable_corruption
        if first or bool(changed.any()):
            all_changed = first or bool(changed.all())
            # Only final-stage PPO opts in. Augment a captured frame once,
            # before delay, history, and the learner/frozen-reference split.
            dr = getattr(env.cfg, "depth_dr", None) if noise else None
            image = preprocess_depth(
                remap_depth(raw if all_changed else raw[changed], env._depth_ray_grid),
                near=env.cfg.depth_near_m, far=env.cfg.depth_far_m,
                noise_std_m=env.cfg.depth_noise_std_m if noise else 0.0,
                dropout_prob=env.cfg.depth_dropout_prob if noise else 0.0,
                dr=dr if dr is not None and dr.enabled else None,
            )
            if all_changed:
                env._depth_image = image
            else:
                env._depth_image[changed] = image
            now = env._depth_capture_clock.now
            if first:
                settings = env.cfg.depth_camera
                env._depth_delivery = DepthDelivery(image, now, env.cfg.depth_update_period_s,
                    settings.delay_range_s if noise else (settings.play_delay_s, settings.play_delay_s),
                    settings.delay_jitter_s if noise else 0.0,
                    settings.frame_drop_prob if noise else 0.0)
            else:
                # Reset observations seed a fresh frame; old-episode frames are
                # removed before the next action. Normal arrivals retain delay.
                reset = changed & (env._depth_frames < 0)
                ids = changed.nonzero().flatten()
                normal_ids = ids[~reset[ids]]
                reset_ids = ids[reset[ids]]
                if len(normal_ids):
                    env._depth_delivery.push(normal_ids, env._depth_image[normal_ids], now)
                if len(reset_ids):
                    env._depth_delivery.reset(reset_ids, env._depth_image[reset_ids], now)
        # Held frames skip remapping and noise entirely, retaining identical pixels.
        env._depth_frames = frames
        env._depth_image_stamp = stamp
    return env._depth_image


def teacher_route(env):
    return torch.zeros(env.num_envs, 1, device=env.device)


def teacher_valid(env):
    # Unified PPO labels all visited states, including student deviations.
    return torch.ones(env.num_envs, 1, device=env.device)


@configclass
class RouteObsCfg(ObservationGroupCfg):
    route = ObservationTermCfg(func=teacher_route)


@configclass
class ValidObsCfg(ObservationGroupCfg):
    valid = ObservationTermCfg(func=teacher_valid)


@configclass
class DepthPolicyObsCfg(LocoTeacherPolicyObsCfg):
    height_scan = None
    # A B,H,W image plus history produces C,H,W, consumed as CNN channels.
    depth_image = ObservationTermCfg(func=depth_image, history_length=DEPTH_HISTORY, flatten_history_dim=False)


def configure_depth_camera(cfg):
    """Resolve geometry after command-line overrides, before scene creation."""
    _, focal_px = depth_projection(cfg.depth_camera)
    if not math.isclose(cfg.depth_update_period_s, 1/30, rel_tol=1e-6):
        raise ValueError("Scheduled D435i capture uses 30 Hz")
    # The scheduled step overrides periodic rendering; this remains the GUI /
    # non-stepping default. Never set render_interval=1 to obtain camera timing.
    cfg.sim.render_interval = cfg.decimation
    cfg.scene.depth_camera = D435iCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/unified_depth_camera",
        update_period=cfg.depth_update_period_s,
        height=cfg.depth_camera.render_height, width=cfg.depth_camera.render_width,
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=1.0,
            horizontal_aperture=cfg.depth_camera.render_width/focal_px,
            vertical_aperture=cfg.depth_camera.render_height/focal_px,
            clipping_range=(0.01, 10.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=D435_POSITION, rot=D435_OPTICAL_ROTATION, convention="ros"),
    )
    cfg.num_rerenders_on_reset = 1


def configure_depth_policy(cfg):
    """Install shared D435i input for DAgger/PPO/Play."""
    configure_depth_camera(cfg)
    cfg.observations.policy = DepthPolicyObsCfg()
    for name in PROPRIO_TERMS:
        getattr(cfg.observations.policy, name).history_length = cfg.proprio_history_frames
        getattr(cfg.observations.policy, name).flatten_history_dim = True


@configclass
class G1UnifiedDepthDaggerEnvCfg(G1MaskedTransitionPpoEnvCfg):
    # Teacher and student histories are independent: frozen height PPO is Hist5.
    teacher_history_frames = 5
    proprio_history_frames = 1
    depth_near_m = DEPTH_NEAR_M
    depth_far_m = DEPTH_FAR_M
    depth_noise_std_m = 0.01
    depth_dropout_prob = 0.01
    depth_camera: D435iDepthCfg = D435iDepthCfg()
    depth_update_period_s = 1.0 / 30.0
    depth_teacher_enabled = True
    show_depth_camera = False
    show_reference_skeleton = False
    reference_skeleton_max_envs = 1
    depth_preview_max_envs = 2

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 128  # RTX cameras require a separate throughput/memory check.
        # Render the reset pose before observing it; no previous episode's camera frame.
        configure_depth_policy(self)
        teacher = LocoTeacherPolicyObsCfg()
        teacher.enable_corruption = False
        for name in OMNI_LOCO_OBSERVATION_TERMS:
            getattr(teacher, name).history_length = self.teacher_history_frames
            getattr(teacher, name).flatten_history_dim = True
        self.observations.teacher_height = teacher
        self.observations.teacher_route = RouteObsCfg()
        self.observations.teacher_valid_mask = ValidObsCfg()
        # Pure DAgger never trains/uses a value function; keep its storage small.
        self.observations.critic = deepcopy(self.observations.policy)
        self.observations.critic.depth_image = None
        self.observations.critic.enable_corruption = False
        self.run_name = "UnifiedDepthDagger_D435"


@configclass
class G1UnifiedDepthDaggerHist5EnvCfg(G1UnifiedDepthDaggerEnvCfg):
    teacher_history_frames = 5
    proprio_history_frames = 5


@configclass
class G1UnifiedDepthDaggerEnvCfg_PLAY(G1UnifiedDepthDaggerEnvCfg):
    depth_teacher_enabled = False
    show_depth_camera = True
    show_reference_skeleton = True
    show_play_markers = True
    reset_randomization = False
    reset_front_only = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        # Playback needs only the depth student; no teacher checkpoint or height rays.
        self.observations.teacher_height = None
        self.observations.teacher_route = None
        self.observations.teacher_valid_mask = None
        self.scene.height_scanner = None


@configclass
class G1UnifiedDepthDaggerHist5EnvCfg_PLAY(G1UnifiedDepthDaggerEnvCfg_PLAY):
    teacher_history_frames = 5
    proprio_history_frames = 5


class G1UnifiedDepthDaggerEnv(G1MaskedTransitionPpoEnv):
    def __init__(self, cfg, *args, **kwargs):
        configure_depth_camera(cfg)
        generator = torch.Generator().manual_seed(int(cfg.seed) if cfg.seed is not None else 0)
        phase = (float(torch.rand((), generator=generator))*cfg.depth_update_period_s
                 if cfg.depth_camera.randomize_capture_phase and cfg.observations.policy.enable_corruption else 0.0)
        self._depth_capture_clock = CaptureClock(cfg.depth_update_period_s, phase)
        super().__init__(cfg, *args, **kwargs)

    def _capture_depth_frame(self):
        capture_depth_frame(self)

    def _update_play_markers(self):
        super()._update_play_markers()
        if not getattr(self.cfg, "show_reference_skeleton", False) or not self.sim.has_gui():
            return
        if getattr(self, "_reference_skeleton", None) is None:
            from .reference_skeleton import ReferenceSkeleton

            self._reference_skeleton = ReferenceSkeleton(self)
        self._reference_skeleton.update(self)

    def _validate_policy_contract(self):
        expected = (*PROPRIO_TERMS, "depth_image")
        dims = tuple(math.prod(shape) for shape in self.observation_manager.group_obs_term_dim["policy"])
        widths = tuple(d * self.cfg.proprio_history_frames for d in PROPRIO_DIMS) + (
            DEPTH_HISTORY * DEPTH_HEIGHT * DEPTH_WIDTH,)
        if tuple(self.observation_manager.active_terms["policy"]) != expected or dims != widths:
            raise RuntimeError(f"Depth student contract mismatch: {dims}, expected {widths}.")
        if self.action_manager.total_action_dim != 29:
            raise RuntimeError("Depth distillation requires the shared 29-DoF action interface.")
        if self.cfg.depth_teacher_enabled:
            names = tuple(self.observation_manager.active_terms["teacher_height"])
            tdims = tuple(math.prod(s) for s in self.observation_manager.group_obs_term_dim["teacher_height"])
            if names != OMNI_LOCO_OBSERVATION_TERMS or tdims != tuple(
                d * self.cfg.teacher_history_frames for d in OMNI_LOCO_OBSERVATION_DIMS
            ):
                raise RuntimeError(f"Unified PPO teacher contract mismatch: {names}, {tdims}.")
        label = getattr(self.cfg, "depth_training_label", "Depth DAgger")
        print(f"[{label}] student={sum(dims)}D, depth={DEPTH_HISTORY}x{DEPTH_HEIGHT}x{DEPTH_WIDTH}, "
              f"teacher={'height' if self.cfg.depth_teacher_enabled else 'disabled'}, "
              f"camera period={self.cfg.depth_update_period_s:g}s.")
        settings = self.cfg.depth_camera
        print(f"[Depth timing] on-demand capture, phase={self._depth_capture_clock.phase:.6f}s; "
              f"assumed train delay={settings.delay_range_s}s, jitter=+/-{settings.delay_jitter_s:g}s, "
              f"frame drop={settings.frame_drop_prob:g}; Play delay={settings.play_delay_s:g}s (not calibrated).")

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._depth_image_stamp = -1
        if getattr(self, "_depth_frames", None) is not None:
            self._depth_frames[env_ids] = -1

    def step(self, action):
        result = super().step(action)
        image = depth_image(self)
        self._update_depth_preview(image)
        self.extras.setdefault("step", {}).update({
            "Depth/image_mean": image.mean(),
            "Depth/far_pixel_fraction": (image >= 1.0).float().mean(),
            "Depth/frame_age_ms": ((self._depth_capture_clock.now-self._depth_delivery.timestamp)*1000).mean(),
            "Depth/frame_age_max_ms": ((self._depth_capture_clock.now-self._depth_delivery.timestamp)*1000).max(),
        })
        return result

    def _update_depth_preview(self, image):
        if not self.cfg.show_depth_camera or not self.sim.has_gui():
            return
        if getattr(self, "_depth_preview", None) is None:
            from .depth_camera_preview import DepthCameraPreview

            loco_count = task.loco_env_count(self)
            # Exactly one representative per group, even if Play uses more environments.
            ids = [0, loco_count][:max(0, int(self.cfg.depth_preview_max_envs))]
            if not ids:
                return
            labels = ["Loco" if i < loco_count else "Transition" for i in ids]
            self._depth_preview = DepthCameraPreview(ids, labels, self.cfg.depth_near_m, self.cfg.depth_far_m)
            self._depth_preview_step = -self.max_episode_length
        interval = max(1, round(self.cfg.depth_update_period_s / self.step_dt))
        if self.common_step_counter - self._depth_preview_step >= interval:
            self._depth_preview.update(image)
            self._depth_preview_step = self.common_step_counter

    def close(self):
        skeleton = getattr(self, "_reference_skeleton", None)
        if skeleton is not None:
            skeleton.close()
            self._reference_skeleton = None
        preview = getattr(self, "_depth_preview", None)
        if preview is not None:
            preview.close()
            self._depth_preview = None
        super().close()
