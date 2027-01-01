"""Tensor operations at the boundary between C.2's scene and the Step35 sub-batch."""

from dataclasses import dataclass
import math

import torch

from .mirror_terrain import TerrainSettings
from .step35_terrain import Step35TerrainSettings
from .v33c2_size import SizeCfg


@dataclass
class SharedTerrain(TerrainSettings):
    short_fraction: float = 0.

    @property
    def sizes(self):
        # C.2's size sampler indexes the first 16 entries directly. Deduplicate
        # Step35 shapes, but never renumber the original C.2 collision meshes.
        return tuple(dict.fromkeys(SizeCfg().sizes + Step35TerrainSettings().sizes))


def partition(ids, fractions):
    if len(fractions) != 5 or min(fractions) < 0 or not math.isclose(sum(fractions), 1., abs_tol=1e-6):
        raise ValueError("Expected five task fractions summing to one.")
    bounds = torch.tensor(fractions, device=ids.device).cumsum(0)[:-1].mul(len(ids)).round().long()
    return torch.bucketize(ids, bounds, right=True)


def bind_platforms(shared, step, global_ids, local_ids, slot_map):
    """Only physical geometry is shared. Each reference system owns its own delta_h."""
    shared.slot[global_ids] = slot_map[step.slot[local_ids]]
    for name in ("box_pose", "edge_origin", "edge_basis", "object_basis", "depth", "span", "top"):
        getattr(shared, name)[global_ids] = getattr(step, name)[local_ids]
    # Leave Step35's native (0.40 m) object centre intact for object-frame teachers.
    # The shared colliders extend farther underground, with exactly the same top.
    shared.box_pose[global_ids, 2] = step.top[local_ids] - shared.thickness / 2


def fusion_scan(sensor_z, origin_z, top, groups, offset):
    support = origin_z + torch.where(groups == 4, top, 0.)
    return (sensor_z - support - offset)[:, None].expand(-1, 272)


def label_routes(groups, step, origins, hits, trusted, walking):
    """Unused rows still have a legal route ID, but no teacher may take them over."""
    route = torch.zeros_like(groups)
    valid = groups < 3
    if step is not None:
        rows = slice(-len(step.group), None)
        # Only UP requires a visible top. Down starts already disclose the exit
        # through the local scan and must not depend on seeing some other edge.
        z = origins[:, 2] + step.terrain.top
        visible = ((hits[..., 2] - z[:, None]).abs() < .02).any(1)
        skill, fusion = step.route(visible, trusted)
        fusion &= walking & ~skill
        route[rows] = 1 + fusion.long()
        valid[rows] = skill | fusion
    return route[:, None].float(), valid[:, None].float()


def merge_step(row, score, offset):
    """Copy outgoing Step35 events before per-environment auto-resets mutate their buffers."""
    n = len(row["task_group"])
    for key, value in score.items():
        if key not in row:
            default = -1 if key in ("lead", "step35_group", "failure_code") else 0
            row[key] = value.new_full((n, *value.shape[1:]), default)
        row[key][offset:] = value
