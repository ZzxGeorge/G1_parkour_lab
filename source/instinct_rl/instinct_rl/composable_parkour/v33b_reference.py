"""Device-local UP reference. No per-step IK or per-environment trajectory copies."""

from dataclasses import dataclass

import numpy as np
import torch

from .erem_match import project_targets
from .v31_reference import V31Reference
from .v31_stage3 import V31ReferenceCfg


@dataclass
class V33BReferenceCfg(V31ReferenceCfg):
    up_mode: str = "support_ik"
    down_mode: str = "support_linear"
    ik_path: str = "data/composable_parkour/v33b/climb58_up_ik.npz"
    ik_sha256: str = ""


class UpIK:
    """Map each UP row to two nodes once at reset, shared by REF, BC and tracking."""

    def __init__(self, path, buffer, up, bodies):
        cache = buffer.cache
        device = up.device
        self.up = up
        self.ids = up.nonzero(as_tuple=True)[0]  # fixed partition, no dynamic gather of active rows

        def tensor(a):
            return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)

        with np.load(path, allow_pickle=False) as src:
            if int(src["version"]) != 1 or not src["solved"].all():
                raise ValueError("Unsupported or incomplete Climb58 UP IK cache.")
            self.nodes = tensor(src["heights"])
            h0 = float(cache.edge_origin[0, 2])
            expected = sorted([cm / 100 for cm in range(47, 67)] + [h0])
            if not torch.equal(self.nodes, tensor(expected)) or not torch.equal(
                    tensor(src["source_frame"]), cache.source_frame[0]):
                raise ValueError("Climb58 UP IK heights or source frames differ from the motion buffer.")
            origin = tensor(src["edge_origin"])
            basis = tensor(src["edge_basis"]).expand(len(self.nodes), 3, 3)
            if (not torch.allclose(origin[:, 2], self.nodes)
                    or not torch.allclose(origin[:, :2], cache.edge_origin[0, :2].expand_as(origin[:, :2]))
                    or not torch.allclose(basis[0], cache.edge_basis[0])):
                raise ValueError("Climb58 UP IK edge coordinates differ from this scene.")
            joints, links = src["joint_names"].tolist(), src["link_names"].tolist()
            joint_ids = [joints.index(j) for j in buffer.isaac_joint_names]
            link_ids = [links.index(b) for b in buffer.link_of_interests]
            self.data = {}
            for name in cache.data:
                value = src[name]
                if name.startswith("joint_"):
                    value = value[..., joint_ids]
                elif name.startswith("link_"):
                    value = value[:, :, link_ids]
                self.data[name] = tensor(value)

        root, self.tracking = project_targets(self.data, bodies, origin, basis)
        self.pose = torch.cat((root, self.data["joint_pos"]), -1)
        self.nominal = expected.index(h0)
        self.lo = torch.full_like(up, self.nominal, dtype=torch.long)
        self.hi = self.lo.clone()
        self.weight = self.nodes.new_zeros(len(up))

    def reset(self, ids, height):
        # Non-UP rows are never read by tracking. Pin them to H0, even when a
        # descent's positive drop lies outside the UP interpolation grid.
        h = torch.where(self.up[ids], height, self.nodes[self.nominal])
        hi = torch.searchsorted(self.nodes, h).clamp_max(len(self.nodes) - 1)
        lo = (hi - 1).clamp_min(0)
        a, b = self.nodes[lo], self.nodes[hi]
        exact = h == b
        self.lo[ids], self.hi[ids] = torch.where(exact, hi, lo), hi
        self.weight[ids] = torch.where(exact, 0., (h - a) / (b - a).clamp_min(1.e-8))

    def at(self, table, frame):
        """Only the current clock index of each UP row, with no extra height slope."""
        i = self.ids
        k = frame[i]
        return torch.lerp(table[self.lo[i], k], table[self.hi[i], k], self.weight[i, None])

    def sample(self, ids, index, name):
        """MotionBuffer convention: [environment, requested times, ...]."""
        data = self.data[name]
        a = data[self.lo[ids, None], index]
        b = data[self.hi[ids, None], index]
        w = self.weight[ids].view(-1, *([1] * (a.ndim - 1)))
        if "quat" in name:
            b = torch.where((a*b).sum(-1, keepdim=True) < 0, -b, b)
            q = torch.nn.functional.normalize(torch.lerp(a, b, w), dim=-1)
            return torch.where(w == 0., a, q)
        return torch.lerp(a, b, w)


class V33BReference(V31Reference):
    """Retain V3.1's clock, trust thresholds and seven residual groups."""

    ik = None

    def _pose_target(self, k, delta_h):
        root, q = super()._pose_target(k, delta_h)
        if self.ik is not None:
            target = self.ik.at(self.ik.pose, k)
            root[self.ik.ids], q[self.ik.ids] = target[:, :3], target[:, 3:]
        return root, q

    def _tracking_target(self, k, delta_h):
        values = super()._tracking_target(k, delta_h)
        if self.ik is not None:
            values[self.ik.ids] = self.ik.at(self.ik.tracking, k)
        return values
