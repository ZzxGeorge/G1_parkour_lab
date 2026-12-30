"""Shared visual DR. Stage 5A also needs a weak view of each capture for its frozen reference."""

import math
from copy import copy
from dataclasses import dataclass

import torch

from .depth_distillation_utils import _randomize_depth, depth_ray_grid, remap_depth
from .depth_timing import CaptureClock, DepthDelivery, TappedDepthHistory


PROPRIO_NOISE_TERMS = ("projected_gravity", "base_ang_vel", "joint_pos_rel", "joint_vel")


@dataclass
class Stage5ASensorCfg:
    curriculum_enabled: bool = True
    interval_iterations: int = 500
    levels: tuple = (.25, .50, .75, 1.)
    fixed_alpha: float = 1.
    proprio_enabled: bool = True
    projected_gravity: float = .05
    base_ang_vel: float = .20
    joint_pos_rel: float = .01
    joint_vel: float = 1.5
    extrinsics_enabled: bool = True
    xyz_m: tuple = (.002, .002, .002)
    rpy_deg: tuple = (.3, .5, .3)

    def alpha(self, completed):
        if completed < 0 or self.interval_iterations <= 0 or not self.levels:
            raise ValueError("Invalid Stage 5A sensor curriculum.")
        if not all(0. <= v <= 1. for v in (*self.levels, self.fixed_alpha)):
            raise ValueError("Stage 5A sensor strength must be in [0, 1].")
        if not self.curriculum_enabled:
            return self.fixed_alpha
        return self.levels[min(completed // self.interval_iterations, len(self.levels) - 1)]


def set_sensor_iteration(env, completed_iterations, cfg=None):
    """Update only the sampling parameters. The delay queue and histories keep their original pixels."""
    cfg = env.cfg if cfg is None else cfg
    alpha = env._sensor_alpha = cfg.sensors.alpha(completed_iterations)
    dr = env._sensor_dr = copy(cfg.depth_dr)
    dr.far_noise_std_m = cfg.depth_noise_std_m + alpha * (dr.far_noise_std_m - cfg.depth_noise_std_m)
    for key in ("edge_dropout_prob", "patch_dropout_prob", "blur_prob", "ood_frame_prob"):
        setattr(dr, key, alpha * getattr(dr, key))


def init_sensor_state(env, cfg, *, with_reference=True):
    """Called before the scene is constructed, including on resume."""
    s = cfg.sensors
    if len(s.xyz_m) != 3 or len(s.rpy_deg) != 3 or any(
        not 0 <= v < math.inf for v in (*s.xyz_m, *s.rpy_deg, *(getattr(s, k) for k in PROPRIO_NOISE_TERMS))
    ):
        raise ValueError("Expected finite non-negative Stage 5A sensor half-ranges.")
    if not (0 < cfg.depth_near_m < cfg.depth_far_m < math.inf and
            0 <= cfg.depth_noise_std_m < math.inf and 0 <= cfg.depth_dropout_prob <= 1):
        raise ValueError("Invalid Stage 5A depth range, standard deviation or pixel dropout.")
    if tuple(cfg.depth_taps) != (12, 6, 2, 0):
        raise ValueError("Stage 5A requires the Stage 4A depth taps (12, 6, 2, 0).")
    phase = 0.
    if cfg.depth_camera.randomize_capture_phase:
        generator = torch.Generator().manual_seed(int(cfg.seed or 0))
        phase = float(torch.rand((), generator=generator)) * cfg.depth_update_period_s
    env._depth_capture_clock = CaptureClock(cfg.depth_update_period_s, phase)
    env._depth_has_reference = with_reference
    env._depth_history = env._reference_history = env._depth_delivery = None
    env._depth_stamp = env._depth_tick = env._depth_reset_ids = env._depth_preview = None
    env._proprio_noise = {}
    env._mount = None
    env._mount_reset_checked = False
    set_sensor_iteration(env, getattr(cfg, "stage5a_iteration", 0), cfg)


def paired_depth(depth, cfg, dr, *, with_reference=True):
    """Remapped optical Z -> [N,views,H,W]. DAgger uses only the online view."""
    near, far, std = cfg.depth_near_m, cfg.depth_far_m, cfg.depth_noise_std_m
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    z = torch.where(valid, depth, far)
    gaussian = torch.randn_like(z)
    valid = valid & (torch.rand_like(z) >= cfg.depth_dropout_prob)
    if with_reference or not dr.enabled:
        weak = (torch.where(valid, z + gaussian * std, far).clamp(near, far) - near) / (far - near)
    # The shared pixel mask and Gaussian are already drawn. Only the online standard
    # deviation and additional stereo failures differ, with no second noise pass.
    if dr.enabled:
        strong, valid_online = _randomize_depth(
            z, valid, near, far, std, 0., dr, gaussian=gaussian, return_valid=True,
        )
    else:
        strong, valid_online = weak, valid
    invalid = (~valid_online).sum()
    if not with_reference:
        return strong[:, None], invalid[None]
    return torch.stack((strong, weak), dim=1), torch.stack((invalid, (~valid).sum()))


def capture_depth_frame(env):
    """Called at scheduled 200 Hz physics deadlines, and once for fresh reset rows."""
    clock = env._depth_capture_clock
    if env._depth_stamp == clock.frames:
        return
    cfg, reset = env.cfg, env._depth_reset_ids
    raw = env.scene["depth_camera"].data.output["distance_to_image_plane"]
    first = env._depth_delivery is None
    if first:
        env._depth_ray_grid = depth_ray_grid(cfg.depth_camera, raw.device, raw.dtype)
        env._sensor_counts = torch.zeros(4, device=raw.device, dtype=torch.long)
    elif reset is not None:
        raw = raw[reset]
    image, invalid = paired_depth(remap_depth(raw, env._depth_ray_grid), cfg, env._sensor_dr,
                                  with_reference=env._depth_has_reference)
    if first:
        camera = cfg.depth_camera
        env._depth_delivery = DepthDelivery(image, clock.now, cfg.depth_update_period_s,
                                            camera.delay_range_s, camera.delay_jitter_s, camera.frame_drop_prob)
    elif reset is not None:
        env._depth_delivery.reset(reset, image, clock.now)
    else:
        env._depth_delivery.push(env._depth_delivery.ids, image, clock.now)
    env._sensor_counts[:len(invalid)] += invalid
    env._sensor_counts[2] += image[:, 0].numel()
    env._depth_stamp = clock.frames


def tapped_depth(env, reference=False):
    """Either term can be read first. Both histories sample the same queue once per control step."""
    tick, reset = env.common_step_counter, env._depth_reset_ids
    if tick != env._depth_tick or reset is not None:
        capture_depth_frame(env)
        delivery = env._depth_delivery
        images = delivery.read(env._depth_capture_clock.now).unbind(1)
        stamp = delivery.timestamp
        if env._depth_history is None:
            env._depth_history = TappedDepthHistory(images[0], stamp, env.cfg.depth_taps)
            if env._depth_has_reference:
                env._reference_history = TappedDepthHistory(images[1], stamp, env.cfg.depth_taps)
        else:
            for history, image in zip((env._depth_history, env._reference_history), images):
                if tick != env._depth_tick:
                    history.append(image, stamp)
                if reset is not None:
                    history.reset(reset, image[reset], stamp[reset])
        env._depth_tick, env._depth_reset_ids = tick, None
        if env._depth_has_reference:
            a, b = env._depth_history.read()[1], env._reference_history.read()[1]
            env._sensor_counts[3] += (a != b).sum()
    return (env._reference_history if reference else env._depth_history).read()[0]


def noisy_proprio(env, name):
    """Sample one additive error for the new term, before Isaac's native five-step history."""
    groups = env.cfg.observations
    clean = getattr(groups.reference if env._depth_has_reference else groups.teacher, name)
    value = clean.func(env, **clean.params)
    tick = env.common_step_counter
    previous_tick, noise = env._proprio_noise.get(name, (None, None))
    if previous_tick != tick:
        width = getattr(env.cfg.sensors, name) * env._sensor_alpha if env.cfg.sensors.proprio_enabled else 0.
        noise = torch.empty_like(value).uniform_(-width, width) if width else torch.zeros_like(value)
        env._proprio_noise[name] = (tick, noise)
    return value + noise


def sensor_metrics(env):
    """Count pre-delivery invalid pixels (all on an OOD frame) and delivered tap mismatches."""
    actor, reference, total, mismatch = env._sensor_counts.clone().unbind()
    env._sensor_counts.zero_()
    metrics = {
        "Depth/alpha": env._sensor_alpha,
        "Depth/actor_invalid_fraction": actor / total.clamp_min(1),
    }
    if env._depth_has_reference:
        metrics["Depth/timestamp_mismatches"] = mismatch
        metrics["Depth/reference_invalid_fraction"] = reference / total.clamp_min(1)
    return metrics


def reset_sensors(env, env_ids):
    # The scheduled step rerenders after _reset_idx. Only these rows bypass latency
    # on that first read, even when a normal capture happened earlier this tick.
    env._depth_reset_ids = env_ids
    env._depth_stamp = None
    if env.common_step_counter == 0 and len(env_ids) == env.num_envs and env._depth_delivery is not None:
        # Exclude the observation manager's initial shape probe from the first rollout.
        env._sensor_counts.zero_()
    for name, (tick, noise) in env._proprio_noise.items():
        if tick == env.common_step_counter:
            width = getattr(env.cfg.sensors, name) * env._sensor_alpha if env.cfg.sensors.proprio_enabled else 0.
            noise[env_ids] = torch.empty_like(noise[env_ids]).uniform_(-width, width)
    if env._mount is not None and env.common_step_counter > 0 and not env._mount_reset_checked:
        _verify_mount(env)
        env._mount_reset_checked = True
        print("[Depth] Camera-to-torso poses unchanged after episode reset.")


def _verify_mount(env):
    pos, quat = env.scene["depth_camera"]._view.get_local_poses()
    expected_pos, expected_quat = env._mount
    # The same quaternion can be stored with either sign.
    aligned = torch.where((quat * expected_quat).sum(-1, keepdim=True) < 0., -quat, quat)
    if not (torch.allclose(pos, expected_pos, atol=1.e-6, rtol=0.) and
            torch.allclose(aligned, expected_quat, atol=1.e-6, rtol=0.)):
        raise RuntimeError("Rendered Stage 5A camera transforms disagree with sampled torso-local mounts.")


def install_camera(env):
    """Perturb every actual camera prim once, after tiling and before the first observation."""
    cfg = env.cfg.sensors
    if not cfg.extrinsics_enabled or env._mount is not None:
        return
    view = env.scene["depth_camera"]._view
    if view.count != env.num_envs or any(not p.endswith("/torso_link/unified_depth_camera") for p in view.prim_paths):
        raise RuntimeError("Expected one D435i camera under each torso_link.")
    pos, quat = view.get_local_poses()
    delta = torch.empty_like(pos).uniform_(-1., 1.) * pos.new_tensor(cfg.xyz_m)
    rpy = torch.empty_like(pos).uniform_(-1., 1.) * pos.new_tensor(cfg.rpy_deg).deg2rad()
    # Intrinsic ZYX (yaw, pitch, roll) in the local D435 link axes. In the USD
    # camera frame, forward/left/up correspond to -Z/-X/+Y. Compose q_nominal * dq.
    cr, cp, cy = (.5 * rpy).cos().unbind(-1)
    sr, sp, sy = (.5 * rpy).sin().unbind(-1)
    dw = (cr * cp * cy + sr * sp * sy)[:, None]
    dv = torch.stack((-(cr * sp * cy + sr * cp * sy), cr * cp * sy - sr * sp * cy,
                      -(sr * cp * cy - cr * sp * sy)), -1)
    w, v = quat[:, :1], quat[:, 1:]
    dq = torch.cat((w * dw - (v * dv).sum(-1, keepdim=True), w * dv + v * dw + torch.linalg.cross(v, dv)), -1)
    env._mount = pos + delta, torch.nn.functional.normalize(dq, dim=-1)
    view.set_local_poses(*env._mount)
    _verify_mount(env)
    print(f"[Depth] Verified {view.count} torso-local camera poses. "
          f"XYZ spread (mm)={(1000 * delta.std(0, unbiased=False)).tolist()}, "
          f"RPY spread (deg)={rpy.rad2deg().std(0, unbiased=False).tolist()}")
