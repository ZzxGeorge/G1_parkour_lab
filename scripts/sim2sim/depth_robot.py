"""Standalone Stage 4A D435i sensor and policy backend for MuJoCo."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from . import ROOT
from .height_robot import HeightG1
from .robot import SUBSTEPS


def _camera_module(name):
    # Import only simulator-independent code. The config package would start Kit.
    directory = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


depth = _camera_module("depth_distillation_utils")
timing = _camera_module("depth_timing")


def load_depth_policy(path: Path):
    """Student-only inference. Accept a native .pt file or an exported .jit."""
    from instinct_rl.composable_parkour.depth_stage4a import load_student

    actor, metadata = load_student(path, device="cpu")

    @torch.inference_mode()
    def predict(observation):
        raw = np.asarray(observation, dtype=np.float32)
        if raw.shape != (6612,) or not np.isfinite(raw).all():
            raise ValueError("Expected one finite Stage 4A 6612D observation.")
        return actor(torch.from_numpy(raw)[None])[0].numpy()

    predict.metadata = metadata
    predict.max_forward = 1.2
    return predict


class D435i:
    """Batch rays against MuJoCo visual meshes, including the robot's own limbs."""

    def __init__(self, metadata):
        cfg = SimpleNamespace(source_width=848, source_height=480, render_width=48, render_height=32,
                              fx=None, fy=None, ppx=None, ppy=None, distortion_coeffs=(0.,) * 5, play_delay_s=.02)
        vars(cfg).update(metadata.get("depth_camera", {}))
        cfg.calibration_file = None  # intrinsics are resolved at export time
        self.delay = cfg.play_delay_s
        self.period = metadata.get("depth_update_period_s", 1 / 30)
        self.position = np.asarray(metadata.get("depth_position", depth.D435_POSITION))
        quaternion = metadata.get("depth_optical_quaternion_wxyz", depth.D435_OPTICAL_ROTATION)
        self.near = metadata.get("depth_near_m", depth.DEPTH_NEAR_M)
        self.far = metadata.get("depth_far_m", depth.DEPTH_FAR_M)
        _, focal = depth.depth_projection(cfg)
        grid = depth.depth_ray_grid(cfg, "cpu")
        # Reproduce the Isaac proxy's nearest remap once, on pixel coordinates.
        # This also works when the proxy is larger than the policy image.
        h, w = cfg.render_height, cfg.render_width
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        u, v = depth.remap_depth(torch.stack((x, y)).float(), grid).numpy()
        optical = np.stack(((u - w/2) / focal, (v - h/2) / focal, np.ones_like(u)), axis=-1)
        optical = optical.reshape(-1, 3).astype(np.float64)
        self.cos_z = 1 / np.linalg.norm(optical, axis=1)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, np.asarray(quaternion, dtype=np.float64))
        self.rays = (optical * self.cos_z[:, None]) @ rotation.reshape(3, 3).T
        self.geom_ids = np.empty(len(self.rays), np.int32)
        self.dist = np.empty(len(self.rays))

    def capture(self, robot):
        torso = robot.data.xmat[robot.torso].reshape(3, 3)
        origin = robot.data.xpos[robot.torso] + torso @ self.position
        rays = (self.rays @ torso.T).ravel()
        # All visible geom groups, static and moving. Transparent collision
        # proxies are ignored by MuJoCo. No GL context is required in workers.
        mj.mj_multiRay(robot.model, robot.data, origin, rays, None, True, -1,
                       self.geom_ids, self.dist, len(self.dist), 10.)
        z = (self.dist * self.cos_z).astype(np.float32).reshape(1, depth.DEPTH_HEIGHT, depth.DEPTH_WIDTH)
        return depth.preprocess_depth(torch.from_numpy(z), near=self.near, far=self.far)


class DepthG1(HeightG1):
    """Reuse 995D terrain, drives and proprioception. No height rays enter the actor."""

    def __init__(self, model, spawn="ground", *, spawn_yaw_deg=0., metadata=None, show_depth_camera=False):
        metadata = metadata or {}
        self.depth_taps = tuple(metadata.get("depth_taps", (12, 6, 2, 0)))
        self.show_depth_camera = show_depth_camera
        self.camera = D435i(metadata)
        super().__init__(model, spawn, spawn_yaw_deg=spawn_yaw_deg)

    def reset(self, spawn=None, *, start_xy=None, start_yaw=None):
        super().reset(spawn, start_xy=start_xy, start_yaw=start_yaw)
        # A new independent trial starts at t=0. Seed all taps from the new pose.
        self.clock = timing.CaptureClock(self.camera.period)
        frame = self.camera.capture(self)
        delay = self.camera.delay
        self.delivery = timing.DepthDelivery(frame, 0., self.clock.period, (delay, delay), 0., 0.)
        self.frames = timing.TappedDepthHistory(frame, self.delivery.timestamp, self.depth_taps)

    def _advance_physics(self):
        for _ in range(SUBSTEPS):
            mj.mj_step(self.model, self.data)
            if self.clock.tick(self.model.opt.timestep):
                # mj_step leaves transforms at the pre-integration pose.
                mj.mj_fwdPosition(self.model, self.data)
                self.delivery.push(self.delivery.ids, self.camera.capture(self), self.clock.now)
        self.frames.append(self.delivery.read(self.clock.now), self.delivery.timestamp)

    @property
    def depth_history(self):
        return self.frames.read()[0][0].numpy()

    def depth_preview(self):
        stack, timestamps = self.frames.read()
        pixels = depth.depth_preview_rgba(stack[0]).numpy()[..., :3]
        return pixels, (self.clock.now - timestamps[0].numpy()) * 1e3

    def observe(self, command):
        return np.concatenate((command, *(h.ravel() for h in self.history), self.depth_history.ravel()),
                              dtype=np.float32)
