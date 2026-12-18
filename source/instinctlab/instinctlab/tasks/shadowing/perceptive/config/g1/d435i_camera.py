"""D435i rectified-depth projection with environment-scheduled capture.

The RTX proxy is deliberately square-pixel. Resampling, not vertical aperture,
implements the target calibration. See docs/d435i_camera.md for limitations.
"""
import torch
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.utils import configclass


class PhaseLockedTiledCamera(TiledCamera):
    def _initialize_impl(self):
        super()._initialize_impl()
        # Float64 avoids accumulated phase error in long training episodes.
        self._timestamp = self._timestamp.double()
        self._timestamp_last_update = self._timestamp_last_update.double()

    def update(self, dt, force_recompute=False):
        self._timestamp += dt
        # No automatic refresh between explicit capture deadlines. Reset keeps
        # its outdated flag, so its first observation reads the reset rerender.

    def capture(self):
        self._is_outdated[:] = True
        self._update_outdated_buffers()

    def _update_buffers_impl(self, env_ids):
        if len(env_ids) == self.num_instances:
            super()._update_buffers_impl(env_ids)
            return
        # The tiled annotator copies every tile. Preserve cameras not due yet,
        # including those whose capture phase differs after an individual reset.
        keep = torch.ones(self.num_instances, dtype=torch.bool, device=self.device)
        keep[env_ids] = False
        saved = {k: v[keep].clone() for k, v in self._data.output.items()}
        super()._update_buffers_impl(env_ids)
        for name, value in saved.items():
            self._data.output[name][keep] = value


@configclass
class D435iCameraCfg(TiledCameraCfg):
    class_type: type = PhaseLockedTiledCamera


@configclass
class D435iDepthCfg:
    calibration_file: str | None = None
    # Selected supported stream, NOT a claim about Unitree's default profile.
    source_width: int = 848
    source_height: int = 480
    # None uses datasheet HD nominal 87 x 58 deg; set all four from the SDK.
    fx: float | None = None
    fy: float | None = None
    ppx: float | None = None
    ppy: float | None = None
    # Rectified, unaligned depth. Nonzero lens distortion must be rectified first.
    distortion_coeffs: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    # Computational proxy, not an advertised hardware stream resolution.
    render_width: int = 48
    render_height: int = 32
    # Training assumptions, NOT measured D435i latency. Per-reset base delay,
    # per-frame jitter/drop; Play defaults to a fixed assumed 20 ms delay.
    delay_range_s: tuple = (0.0, 0.04)
    delay_jitter_s: float = 0.005
    frame_drop_prob: float = 0.01
    play_delay_s: float = 0.02
    randomize_capture_phase: bool = True
