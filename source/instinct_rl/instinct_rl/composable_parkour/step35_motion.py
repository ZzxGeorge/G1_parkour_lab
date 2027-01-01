"""Stage 1B.3 reference queries. Global BIN frames are the only time coordinate."""

from dataclasses import asdict, is_dataclass

import numpy as np
import torch

from .mirror_frames import configure_frame
from .mirror_motion import CONTROL_HZ, GROUPS
from .step35_ik import FPS, WINDOWS as STORED_WINDOWS


# (storage start, storage stop exclusive, Full start, tail start, endpoint inclusive)
WINDOWS = ((*STORED_WINDOWS["up"], 670, 765, 776), (*STORED_WINDOWS["down"], 765, 810, 830))
CONFIG_FIELDS = ("variable_speed", "fixed_alpha", "up_alpha", "down_alpha", "tail_weight",
                 "rsi", "sampling", "limits", "settings", "terrain", "height_delta", "xy_noise")


def reference_config(cfg):
    """Only primitives go in the checkpoint, never executable Isaac config objects."""
    result = {}
    for name in CONFIG_FIELDS:
        value = getattr(cfg, name)
        result[name] = asdict(value) if is_dataclass(value) else value
    return result


def configure_step35(cfg, state=None, requested=None, evaluation=False):
    """Restore the teacher contract before constructing the scene or sampling resets."""
    if state is not None:
        if state.get("step35_version") != 1 or state.get("step35_windows") != WINDOWS:
            raise ValueError("Expected a Stage 1B.3 Step35 checkpoint with matching source windows.")
        from .joint_config import _restore
        fields = state["step35_config"].copy()
        if evaluation:
            for key in ("rsi", "terrain", "height_delta", "xy_noise", "fixed_alpha", "variable_speed"):
                fields.pop(key, None)
        if isinstance(cfg, dict):
            cfg["scene"]["motion_reference"]["motion_buffers"]["mirror"].update(fields)
        else:
            buffer = cfg.scene.motion_reference.motion_buffers["mirror"]
            if tuple(map(tuple, buffer.settings.sizes)) != tuple(map(tuple, state["step35_slots"])):
                raise ValueError("Step35 physical platform slots differ from the saved experiment.")
            _restore(buffer, fields)
    return configure_frame(cfg, requested, state)


def source_clock(start, end, alpha, elapsed):
    """Return clamped pose, first-crossing-inclusive validity, and endpoint status.

    The sensor timestamps are seconds since the individual reset. A small tolerance
    covers accumulated float32 simulation ticks at exact multiples of the control step.
    """
    duration = (end - start) / (FPS * alpha)
    reached = elapsed >= duration - 5.e-6
    valid = elapsed < duration + 1. / CONTROL_HZ - 5.e-6
    frame = torch.where(reached, end.float(), start + FPS * alpha * elapsed)
    return frame, valid, reached


def tracking_scale(frame, tail, end, minimum):
    u = ((frame - tail) / (end - tail)).clamp(0., 1.)
    return 1. - (1. - minimum) * u.square() * (3. - 2. * u)


def _slerp(a, b, weight):
    """Batched shortest arc between WXYZ unit quaternions."""
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0., -b, b)
    theta = dot.abs().clamp_max(1.).acos()
    value = (a * ((1. - weight) * theta).sin() + b * (weight * theta).sin()) / theta.sin().clamp_min(1.e-8)
    return torch.nn.functional.normalize(torch.where(dot.abs() > .9995, torch.lerp(a, b, weight), value), dim=-1)


class Step35Cache:
    """Pack all channels once. Four corner gathers serve every joint, base and link."""

    def __init__(self, joints, links, device="cpu", cache_path=None):
        from .step35_ik import CACHE_PATH, load_step35_reference
        from .contacts import BODIES
        from .geometry import _shapes
        from .reference import quat_rotate

        path = cache_path or CACHE_PATH
        with np.load(path, allow_pickle=False) as file:
            heights = file["height_delta"]
        self.heights = torch.as_tensor(heights, dtype=torch.float32, device=device)
        self.source_fps = FPS
        self.edges = []
        segments, contacts, feet = [], [], []
        ankle = [list(links).index(name) for name in BODIES[:2]]
        balls = np.array([[s.xyz for s in _shapes() if s.link == name] for name in BODIES[:2]])
        for g in range(len(GROUPS)):
            start, stop, *_ = WINDOWS[g // 2]
            part = "up" if g < 2 else "down"
            frames, data, edge, labels = load_step35_reference(part, bool(g % 2), joints, links, path)
            if not np.array_equal(frames, np.arange(start, stop)):
                raise ValueError(f"Unexpected Step35 {part} source frames")
            self.edges.append(edge)
            segments.append(data)
            contacts.append(labels)
            centres = data["link_pos_w"][:, :, ankle, None, :] + quat_rotate(
                data["link_quat_w"][:, :, ankle, None, :], balls)
            feet.append(edge.local(centres)[..., :2])

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.stack(x), device=device, dtype=dtype)

        width = max(stop - start for start, stop, *_ in WINDOWS)
        indices = [np.minimum(np.arange(width), len(row) - 1) for row in contacts]
        self.edge_basis = tensor([e.basis for e in self.edges])
        self.edge_origin = tensor([e.origin for e in self.edges])
        self.contacts = tensor([v[i] for v, i in zip(contacts, indices)], torch.bool)
        self.feet = tensor([v[:, i] for v, i in zip(feet, indices)])
        self.windows = tensor([row for row in WINDOWS for _ in range(2)], torch.long)
        self.start = self.windows[:, 0]
        self.end = self.windows[:, -1]
        self.data = tuple(segments[0])
        self.shapes = {name: segments[0][name].shape[2:] for name in self.data}
        self.blocks = []
        for kind in ("pos", "vel", "quat"):
            names = [k for k in self.data if kind in k]
            sizes = [int(np.prod(self.shapes[k])) for k in names]
            array = tensor([np.concatenate([seg[k][:, idx].reshape(len(heights), width, -1)
                                            for k in names], axis=2) for seg, idx in zip(segments, indices)])
            self.blocks.append((kind, names, sizes, array))

    def bracket(self, delta):
        hi = torch.searchsorted(self.heights, delta.contiguous()).clamp(1, len(self.heights) - 1)
        lo = hi - 1
        weight = ((delta - self.heights[lo]) / (self.heights[hi] - self.heights[lo])).clamp(0., 1.)
        return lo, hi, weight

    def sample(self, group, frame, delta, alpha):
        """Inputs have the same [N,K] shape. Interpolate in height, then in source time."""
        local = frame - self.start[group]
        a = local.long()
        b = (a + 1).minimum(self.windows[group, 1] - self.start[group] - 1)
        lo, hi, h = self.bracket(delta)
        t = local - a
        result = {}
        for kind, names, sizes, array in self.blocks:
            x0, x1 = array[group, lo, a], array[group, hi, a]
            y0, y1 = array[group, lo, b], array[group, hi, b]
            if kind == "quat":
                shape = (*group.shape, sum(sizes) // 4, 4)
                x = _slerp(x0.view(shape), x1.view(shape), h[..., None, None])
                y = _slerp(y0.view(shape), y1.view(shape), h[..., None, None])
                values = _slerp(x, y, t[..., None, None]).flatten(-2)
            else:
                values = torch.lerp(torch.lerp(x0, x1, h[..., None]), torch.lerp(y0, y1, h[..., None]), t[..., None])
                if kind == "vel":
                    values *= alpha[..., None]
            for name, value in zip(names, values.split(sizes, dim=-1)):
                result[name] = value.view(*group.shape, *self.shapes[name])
        return result

    def sample_phase(self, down, mirror, phase, delta, alpha):
        """Query a normalized Full phase, independent of a live simulation clock."""
        group = 2 * down.long() + mirror.long()
        start, end = self.windows[group, 2], self.end[group]
        return self.sample(group, start + phase.clamp(0., 1.) * (end - start), delta, alpha)

    def safe_jitter(self, ids, group, frame, terrain, maximum):
        """Bound local reset noise by each stance sphere's distance to all platform edges."""
        idx = frame - self.start[group]
        lo, hi, w = self.bracket(terrain.delta_h[ids])
        balls = torch.lerp(self.feet[group, lo, idx], self.feet[group, hi, idx], w[:, None, None, None])
        x, y = balls.unbind(-1)
        inward = torch.where(group[:, None, None] < 2, x, -x)
        lateral = y + terrain.offset[ids, None, None]
        dx = torch.minimum(inward.abs(), (terrain.depth[ids, None, None] - inward).abs())
        dy = (.5 * terrain.span[ids, None, None] - lateral.abs()).abs()
        margin = torch.stack((dx, dy), dim=-1).masked_fill(~self.contacts[group, idx, :, None, None], torch.inf)
        limit = (margin.amin((1, 2)) - .006).clamp(0., maximum)
        return torch.bmm(terrain.edge_basis[ids, :2, :2], ((torch.rand_like(limit) * 2. - 1.) * limit)[..., None])[..., 0]
