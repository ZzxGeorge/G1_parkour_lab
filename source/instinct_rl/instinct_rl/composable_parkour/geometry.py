"""Offline Climb58 contact candidates. Spatial proximity does not establish load."""

from dataclasses import dataclass
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np

from .reference import URDF, WINDOWS, quat_mul, quat_rotate, relocate, rpy_quat


NEAR = .02  # metres
SIDES = ("left", "right")
PARTS = {"foot": ("ankle_roll",), "knee": ("knee",), "wrist": ("wrist_roll", "wrist_pitch", "wrist_yaw")}
SURFACES = ("top", "ground", "wall")


@dataclass(frozen=True)
class _Shape:
    link: str
    xyz: np.ndarray
    quat: np.ndarray
    vertices: np.ndarray | None = None
    radius: float = 0.
    length: float = 0.


def _vertices(mesh):
    """Binary STL triangles in the Rev10 URDF. Ignore stored normals and attribute bytes."""
    path = URDF.parent / mesh.get("filename")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    n = int(np.fromfile(path, dtype="<u4", count=1, offset=80)[0])
    if path.stat().st_size != 84 + n * dtype.itemsize:
        raise ValueError(f"Expected binary STL: {path}")
    vertices = np.fromfile(path, dtype=dtype, offset=84)["vertices"].reshape(-1, 3)
    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    return np.unique(vertices, axis=0) * scale


@lru_cache(maxsize=1)
def _shapes():
    """Use collision elements only, including each individual foot sphere."""
    shapes = []
    for link in ET.parse(URDF).findall("link"):
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            quat = rpy_quat(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
            geometry = collision.find("geometry")[0]
            if geometry.tag not in ("mesh", "sphere", "cylinder"):
                raise ValueError(f"Unexpected Rev10 collision primitive: {geometry.tag}")
            vertices = _vertices(geometry) if geometry.tag == "mesh" else None
            shapes.append(_Shape(link.get("name"), xyz, quat, vertices,
                                 float(geometry.get("radius", 0)), float(geometry.get("length", 0))))
    return shapes


def _pose(shape, body_pos, body_quat, origin, basis):
    """Collision frame centres and row-vector rotation matrices in the chosen frame."""
    q = body_quat[shape.link]
    center = body_pos[shape.link] + quat_rotate(q, shape.xyz)
    axes = quat_rotate(quat_mul(q, shape.quat)[:, None], np.eye(3))
    return (center - origin) @ basis, axes @ basis


def surface_gaps(body_pos, body_quat, scene):
    """Nearest absolute distances in metres by link and face for the two feet, knees and wrists.

    Inputs are dictionaries of [T,3] positions and [T,4] wxyz quaternions without the
    environment origin. Require a projected sphere centre or STL vertex inside the
    face. An absent projection gives infinity. This is a geometric aid for inferring
    the support surface of a measured net force, never a force measurement.
    """
    basis = quat_rotate(scene.box_quat, np.eye(3)).T
    origin = np.array([*scene.box_pos[:2], 0.])
    half = np.asarray(scene.box_size[:2]) / 2
    result = {}
    for shape in _shapes():
        if shape.link not in body_pos or shape.length:
            continue  # Rev10 cylinders are shoulders, not contact landmarks.
        center, axes = _pose(shape, body_pos, body_quat, origin, basis)
        if shape.link not in result:
            result[shape.link] = {face: np.full(len(center), np.inf) for face in SURFACES}
        gaps = result[shape.link]
        # Chunk the vertex projection to bound peak memory even on long physics traces.
        for start in range(0, len(center), 32):
            sl = slice(start, start + 32)
            points = center[sl, :, None]
            if shape.vertices is not None:
                points = points + axes[sl].transpose(0, 2, 1) @ shape.vertices.T
            x, y, z = points.transpose(1, 0, 2)
            dx, dy = np.abs(x) - half[0], np.abs(y) - half[1]
            inside = (dx <= 0) & (dy <= 0)
            bottom = z - shape.radius
            # Test each wall separately. Do not label the buried underside as a wall.
            wall = np.minimum(np.where(dy <= 0, np.abs(np.abs(dx) - shape.radius), np.inf),
                              np.where(dx <= 0, np.abs(np.abs(dy) - shape.radius), np.inf))
            for face, valid, distance in (("top", inside, np.abs(bottom - scene.top)),
                                          ("ground", ~inside, np.abs(bottom)),
                                          ("wall", (z >= 0) & (z <= scene.top), wall)):
                nearest = np.min(distance, axis=1, where=valid, initial=np.inf)
                gaps[face][sl] = np.minimum(gaps[face][sl], nearest)
    return result


def event_rows(motion, scene, tolerance=NEAR):
    """Flat, zero-indexed source-frame annotations, for either original or relocated motion."""
    groups = {f"{side}_{part}": [f"{side}_{link}_link" for link in links]
              for side in SIDES for part, links in PARTS.items()}
    bodies = {link: motion.body_pos[link] for links in groups.values() for link in links}
    gaps = surface_gaps(bodies, motion.body_quat, scene)
    flags = {f"{group}_{face}": np.minimum.reduce([gaps[link][face] for link in links]) <= tolerance
             for group, links in groups.items() for face in SURFACES}
    rows = []
    for i, (p, v) in enumerate(zip(motion.root_pos, motion.root_vel, strict=True)):
        rows.append({
            "frame": i, "time_s": i / motion.fps,
            "x_m": float(p[0]), "y_m": float(p[1]), "z_m": float(p[2]),
            "vx_mps": float(v[0]), "vy_mps": float(v[1]), "vz_mps": float(v[2]),
            "speed_xy_mps": float(np.linalg.norm(v[:2])),
            "height_above_top_m": float(p[2] - scene.top),
            "entry_distance_m": float((scene.entry.origin - p) @ scene.entry.forward),
            "exit_distance_m": float((scene.exit.origin - p) @ scene.exit.forward),
            **{key: bool(value[i]) for key, value in flags.items()},
        })
    return rows


def _bounds(shape, center, axes):
    """Exact per-frame AABB of mesh vertices, sphere or finite cylinder in edge axes."""
    if shape.vertices is not None:
        lower, upper = np.empty_like(center), np.empty_like(center)
        for start in range(0, len(center), 32):
            sl = slice(start, start + 32)
            projection = axes[sl].transpose(0, 2, 1) @ shape.vertices.T
            lower[sl] = projection.min(axis=2)
            upper[sl] = projection.max(axis=2)
        return center + lower, center + upper
    extent = shape.radius
    if shape.length:
        # A cylinder's axis is local Z after applying the collision's own RPY.
        z = axes[:, 2]
        extent = .5 * shape.length * np.abs(z) + shape.radius * np.sqrt(np.maximum(0., 1. - z*z))
    return center - extent, center + extent


def _added_region(motion, scene, part, original_size):
    """AABB intersections with the target volume outside the co-moving short box."""
    a, b = WINDOWS[part]
    edge = scene.exit if part == "down" else scene.entry
    center = (scene.box_pos - edge.origin) @ edge.basis
    axes = quat_rotate(scene.box_quat, np.eye(3)) @ edge.basis
    half = np.asarray(scene.box_size) @ np.abs(axes) / 2
    # In exit axes the original platform was behind the edge, even for a side exit.
    w, length, height = original_size
    start = -length if part == "down" else 0.
    old_lo = np.array([start, -w / 2, -height])
    old_hi = np.array([start + length, w / 2, 0.])
    links, overlap = set(), np.zeros(b - a + 1, dtype=bool)
    eps = 1.e-8
    for shape in _shapes():
        pos, rot = _pose(shape, motion.body_pos, motion.body_quat, edge.origin, edge.basis)
        low, high = _bounds(shape, pos[a:b + 1], rot[a:b + 1])
        # Clip to the actual platform before looking for extension in any axis.
        low, high = np.maximum(low, center - half), np.minimum(high, center + half)
        hit = ((high - low) > eps).all(axis=1) & ((low < old_lo - eps) | (high > old_hi + eps)).any(axis=1)
        if hit.any():
            links.add(shape.link)
            overlap |= hit
    return (a + np.flatnonzero(overlap)).tolist(), sorted(links)


def frame_intervals(flags, offset=0):
    """Inclusive source-frame runs for a dense per-frame mask."""
    edges = np.diff(np.r_[0, flags, 0])
    return np.column_stack((np.flatnonzero(edges == 1) + offset,
                            np.flatnonzero(edges == -1) - 1 + offset)).tolist()


def audit_geometry(motion, scenes, mirror=False, tolerance=NEAR):
    """Check every active frame of each independent segment, without splicing them."""
    def feet(clip, scene):
        bodies = {k: clip.body_pos[k] for k in ("left_ankle_roll_link", "right_ankle_roll_link")}
        gaps = surface_gaps(bodies, clip.body_quat, scene)
        return np.stack([gaps[key]["top"] <= tolerance for key in bodies])

    source = feet(motion, scenes["short"])
    if mirror:
        source = source[::-1]
    summary = {"collision_shapes": len(_shapes()), "tolerance_m": tolerance, "scenes": {}}
    for name, scene in scenes.items():
        parts = summary["scenes"][name] = {}
        for part in scene.parts:
            relocated = relocate(motion, scene, part, mirror=mirror)
            a, b = WINDOWS[part]
            flags = feet(relocated, scene)[:, a:b + 1]
            frames, links = _added_region(relocated, scene, part, motion.box_size)
            parts[part] = {
                "frames": [a, b],
                "foot_top_frames": {side: frame_intervals(f, a) for side, f in zip(SIDES, flags, strict=True)},
                "foot_top_matches": bool(np.array_equal(flags, source[:, a:b + 1])),
                "extra_overlap_frames": frames, "extra_overlap_links": links,
            }
    return summary
