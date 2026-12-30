"""Camera geometry and fixed depth preprocessing; independent of Isaac Sim."""

import math
import json
from functools import lru_cache
import torch
import torch.nn.functional as F


# Unitree's official G1 Rev1.0 URDF, torso_link -> d435_link (metres, radians).
D435_POSITION = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009
# d435_link is x-forward/z-up; a ROS optical frame is z-forward/y-down.
# Quaternion order everywhere below is w,x,y,z (Isaac Lab convention).
_c, _s = math.cos(D435_PITCH / 2), math.sin(D435_PITCH / 2)
D435_OPTICAL_ROTATION = ((-_c + _s) / 2, (_c + _s) / 2, (-_c - _s) / 2, (_c - _s) / 2)
DEPTH_HEIGHT, DEPTH_WIDTH, DEPTH_HISTORY = 32, 48, 4
DEPTH_HFOV_DEG, DEPTH_VFOV_DEG = 87.0, 58.0
DEPTH_NEAR_M, DEPTH_FAR_M = 0.3, 3.0


def pinhole_parameters(hfov_deg=DEPTH_HFOV_DEG, vfov_deg=DEPTH_VFOV_DEG, focal_length=1.0):
    """Nominal aperture math; RTX may ignore vertical aperture (use ray remap)."""
    if not 0 < hfov_deg < 180 or not 0 < vfov_deg < 180 or focal_length <= 0:
        raise ValueError("Invalid pinhole field of view or focal length.")
    return dict(focal_length=focal_length,
                horizontal_aperture=2 * focal_length * math.tan(math.radians(hfov_deg) / 2),
                vertical_aperture=2 * focal_length * math.tan(math.radians(vfov_deg) / 2))


def depth_projection(cfg):
    """Return source (fx,fy,cx,cy) and a covering square-pixel proxy focal length.

    Pixel coordinates use RealSense's integer pixel centers. No RGB alignment,
    cropping or distortion is silently introduced.
    """
    if getattr(cfg, "calibration_file", None):
        with open(cfg.calibration_file, encoding="utf-8") as stream:
            calibration = json.load(stream)
        if calibration["fps"] != 30 or calibration["format"] != "z16" or calibration["aligned_to_rgb"]:
            raise ValueError("Calibration must describe unaligned Z16 depth at 30 Hz")
        intrinsics = calibration["intrinsics"]
        cfg.source_width, cfg.source_height = intrinsics["width"], intrinsics["height"]
        cfg.fx, cfg.fy, cfg.ppx, cfg.ppy = (intrinsics[k] for k in ("fx", "fy", "ppx", "ppy"))
        cfg.distortion_coeffs = tuple(intrinsics["coeffs"])
    w, h = cfg.source_width, cfg.source_height
    if min(w, h, cfg.render_width, cfg.render_height) <= 1:
        raise ValueError("Camera dimensions must exceed one pixel")
    values = (cfg.fx, cfg.fy, cfg.ppx, cfg.ppy)
    if all(v is None for v in values):
        if (w, h) != (848, 480):
            raise ValueError("Non-default profiles require measured fx, fy, ppx, ppy")
        values = (w / (2 * math.tan(math.radians(87) / 2)),
                  h / (2 * math.tan(math.radians(58) / 2)), (w-1)/2, (h-1)/2)
    elif any(v is None for v in values):
        raise ValueError("Specify all of fx, fy, ppx, ppy")
    fx, fy, cx, cy = values
    if not all(math.isfinite(v) for v in values) or min(fx, fy) <= 0 or not (0 <= cx < w and 0 <= cy < h):
        raise ValueError("Invalid depth intrinsics")
    if any(v != 0 for v in cfg.distortion_coeffs):
        raise ValueError("Use rectified depth intrinsics; nonzero distortion is not supported")
    rx = max(cx + .5, w - .5 - cx) / fx
    ry = max(cy + .5, h - .5 - cy) / fy
    # Leave a one-pixel margin so nearest resampling never requests off-image rays.
    proxy_f = min((cfg.render_width/2-1)/rx, (cfg.render_height/2-1)/ry)
    return tuple(values), proxy_f


def depth_ray_grid(cfg, device, dtype=torch.float32):
    """Grid for nearest sampling: native stream -> 48x32 via half-pixel resize.

    Source pixel centers are chosen exactly as nearest-exact downsampling. This
    avoids interpolation across obstacle edges or into invalid depth holes.
    """
    (fx, fy, cx, cy), f = depth_projection(cfg)
    u = torch.floor((torch.arange(DEPTH_WIDTH, device=device, dtype=dtype)+.5)
                    * cfg.source_width / DEPTH_WIDTH)
    v = torch.floor((torch.arange(DEPTH_HEIGHT, device=device, dtype=dtype)+.5)
                    * cfg.source_height / DEPTH_HEIGHT)
    # RTX pinhole uses centered principal point W/2,H/2 (Isaac Lab 2.3).
    x = (u-cx)/fx*f + cfg.render_width/2
    y = (v-cy)/fy*f + cfg.render_height/2
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((2*(xx+.5)/cfg.render_width-1,
                        2*(yy+.5)/cfg.render_height-1), dim=-1).unsqueeze(0)


def remap_depth(raw, grid):
    if raw.ndim == 4:
        raw = raw[..., 0]
    return torch.nn.functional.grid_sample(
        raw.unsqueeze(1), grid.expand(raw.shape[0], -1, -1, -1),
        mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]


@lru_cache(maxsize=8)
def _blur_kernel(sigma, device, dtype):
    # Construct once, including for partial-reset batches of varying size.
    a = math.exp(-0.5 / sigma**2)
    return torch.tensor([[a*a, a, a*a], [a, 1., a], [a*a, a, a*a]],
                        device=device, dtype=dtype).view(1, 1, 3, 3)


def _randomize_depth(z, valid, near, far, noise_std_m, dropout_prob, dr, *, gaussian=None, return_valid=False):
    """Batched image-space approximation of stereo failures, in metres."""
    for name in ("edge_dropout_prob", "patch_dropout_prob", "blur_prob", "ood_frame_prob"):
        if not 0 <= getattr(dr, name) <= 1:
            raise ValueError(f"depth_dr.{name} must be in [0, 1]")
    if not math.isfinite(dr.far_noise_std_m) or dr.far_noise_std_m < 0:
        raise ValueError("depth_dr.far_noise_std_m must be finite and nonnegative")
    if not (0 < dr.edge_threshold_m < math.inf and 0 < dr.blur_sigma_px < math.inf):
        raise ValueError("Depth edge threshold and blur sigma must be finite and positive")

    n, h, w = z.shape
    # Use clean geometry for disparity shadows. Only the farther side of a
    # horizontal depth discontinuity is eligible, up to two pixels from it.
    if dr.edge_dropout_prob:
        closest = -F.max_pool2d(-z[:, None], (1, 5), stride=1, padding=(0, 2))[:, 0]
        edge = (z - closest) > dr.edge_threshold_m
        # Correlate adjacent rows, without aligning an entire batch's masks.
        strips = torch.rand((n, (h+2)//3, w), device=z.device) < dr.edge_dropout_prob
        valid = valid & ~(edge & strips.repeat_interleave(3, dim=1)[:, :h])
    if dr.patch_dropout_prob:
        patches = torch.rand((n, (h+1)//2, (w+2)//3), device=z.device) < dr.patch_dropout_prob
        valid = valid & ~patches.repeat_interleave(2, 1).repeat_interleave(3, 2)[:, :h, :w]
    if dropout_prob:
        valid = valid & (torch.rand_like(z) >= dropout_prob)

    # Interpolate noise scale between the near and far endpoints. The same
    # standard-normal draw can supply replacement pixels on OOD frames.
    if gaussian is None:
        gaussian = torch.randn_like(z)
    sigma = noise_std_m + (dr.far_noise_std_m - noise_std_m) * ((z - near) / (far - near))
    value = z + gaussian * sigma
    if dr.blur_prob:
        # Normalized convolution excludes holes and padding. A missing pixel
        # stays missing and cannot pull a neighbouring surface toward 3 m.
        kernel = _blur_kernel(dr.blur_sigma_px, z.device, z.dtype)
        mass = valid.to(z.dtype)
        weighted = F.conv2d((value * mass)[:, None], kernel, padding=1)[:, 0]
        support = F.conv2d(mass[:, None], kernel, padding=1)[:, 0]
        blur = torch.rand((n, 1, 1), device=z.device) < dr.blur_prob
        value = torch.where(blur, weighted / support.clamp_min(1), value)
    value = torch.where(valid, value, far)
    image = ((value - near) / (far - near)).clamp_(0, 1)
    if dr.ood_frame_prob:
        # Replace a single capture, never the proprioception or whole history.
        failed = torch.rand((n, 1, 1), device=z.device) < dr.ood_frame_prob
        image = torch.where(failed, (0.5 + 0.25 * gaussian).clamp_(0, 1), image)
        if return_valid:
            valid = valid & ~failed
    if return_valid:
        return image, valid
    return image


def preprocess_depth(depth, near=DEPTH_NEAR_M, far=DEPTH_FAR_M, noise_std_m=0.0, dropout_prob=0.0, *, dr=None):
    """Optical Z in metres -> [0,1]; invalid/no-return pixels map to the far value.

    Accepts [B,H,W,1] or [B,H,W], returns [B,H,W]. This exact transform must also
    be used on robot depth (convert uint16 units to metres before calling).
    """
    if not math.isfinite(near + far + noise_std_m + dropout_prob) or not 0 < near < far:
        raise ValueError("Require finite settings and 0 < near < far.")
    if noise_std_m < 0 or not 0 <= dropout_prob <= 1:
        raise ValueError("Invalid depth noise/dropout settings.")
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3:
        raise ValueError(f"Expected [B,H,W,1] or [B,H,W], got {tuple(depth.shape)}.")
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    value = torch.where(valid, depth, torch.full_like(depth, far))
    if dr is not None and dr.enabled:
        return _randomize_depth(value, valid, near, far, noise_std_m, dropout_prob, dr)
    if noise_std_m:
        value = torch.where(valid, value + torch.randn_like(value) * noise_std_m, value)
    if dropout_prob:
        value = torch.where(torch.rand_like(value) < dropout_prob, torch.full_like(value, far), value)
    return ((value.clamp(near, far) - near) / (far - near)).clone()


def depth_preview_rgba(images):
    """Normalized B,H,W depth -> B,H,W,4 uint8; near white, far/invalid black.

    Use fixed scaling across frames and leave the policy's input untouched.
    """
    if images.ndim != 3:
        raise ValueError("Depth preview expects [B,H,W] images.")
    value = torch.nan_to_num(images, nan=1.0, posinf=1.0, neginf=1.0).clamp(0, 1)
    gray = ((1 - value) * 255).round().to(torch.uint8)
    return torch.cat((gray.unsqueeze(-1).expand(-1, -1, -1, 3),
                      torch.full_like(gray.unsqueeze(-1), 255)), dim=-1)
