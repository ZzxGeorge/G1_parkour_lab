"""Build and open a self-contained G1 motion viewer using NumPy and CPU or GPU PyTorch.

No Isaac Sim or web server needed. The generated HTML works offline on its own.

    python scripts/tools/visualize_amp_motions.py
    python scripts/tools/visualize_amp_motions.py data/amp_locomotion/php/cfg0003_motion.npz
"""

import argparse
import base64
import csv
import json
import math
import os
from pathlib import Path
import struct
import sys
import webbrowser
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10"
TEMPLATE = Path(__file__).with_name("amp_viewer")
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
try:
    import numpy as np
    from instinct_rl.amp_features import DEFAULT_MOTION_PATH, G1_JOINT_ORDER, MOTION_BUNDLE_PATH, training_motion_path
    from instinct_rl.amp_motion import _motion_files, _read_clip
except ModuleNotFoundError as exc:
    if __name__ != "__main__" or exc.name not in ("numpy", "torch"):
        raise
    sys.exit(f"Missing {exc.name}. Activate a Python environment with NumPy and PyTorch, or open output/amp_motions.html if already built.")


def encode(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def mesh_data(path):
    """Index the Rev10 binary STL triangles to keep the standalone page compact."""
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * 50:
        raise ValueError(f"Expected binary STL: {path}")
    vertices = np.ndarray((count, 3, 3), dtype="<f4", buffer=data, offset=96, strides=(50, 12, 4))
    points, indices = np.unique(vertices.reshape(-1, 3), axis=0, return_inverse=True)
    if len(points) > 65536 or not np.isfinite(points).all():
        raise ValueError(f"Invalid Rev10 mesh: {path}")
    return {"points": encode(points, "<f4"), "indices": encode(indices, "<u2")}


def vector(text):
    return list(map(float, text.split()))


def origin(element):
    """URDF xyz and fixed-axis RPY, stored as a column-major transform for WebGL."""
    if element is None:
        return np.eye(4).T.flatten().tolist()
    roll, pitch, yaw = vector(element.get("rpy", "0 0 0"))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    return [
        cy * cp, sy * cp, -sp, 0,
        cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr, 0,
        cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr, 0,
        *vector(element.get("xyz", "0 0 0")), 1,
    ]


def robot_data():
    """Export the parent-first kinematic chain, including fixed head, palms and shell."""
    robot = ET.parse(ASSETS / "g1_29dof_rev_1_0_visual.urdf")
    links = [{"name": "pelvis"}]
    index = {"pelvis": 0}
    # The vendored Rev10 file lists each parent before its children.
    for joint in robot.findall("joint"):
        name = joint.find("child").get("link")
        parent = joint.find("parent").get("link")
        link = {"name": name, "parent": index[parent], "origin": origin(joint.find("origin"))}
        if joint.get("type") == "revolute":
            link["angle"] = 7 + G1_JOINT_ORDER.index(joint.get("name"))
            link["axis"] = vector(joint.find("axis").get("xyz"))
        elif joint.get("type") != "fixed":
            raise ValueError(f"Unsupported joint: {joint.get('name')}")
        index[name] = len(links)
        links.append(link)
    meshes = []
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            meshes.append({
                "link": index[link.get("name")], "origin": origin(visual.find("origin")),
                "dark": visual.find("material").get("name") == "dark",
                **mesh_data(ASSETS / mesh.get("filename")),
            })
    return {"links": links, "meshes": meshes}


def clip_data(path, source_name=None):
    """Keep the recorded timeline. Use the trainer's name mapping, FK validation and wxyz convention."""
    try:
        kind, fps, pos, quat, joints = _read_clip(path, G1_JOINT_ORDER)
    except (KeyError, IndexError, ValueError, OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return {
        "file": path.name, "source": source_name or path.name,
        "kind": {"php": "PHP", "walkandrun": "WalkandRun", "retargeted": "Retargeted"}[kind],
        "fps": fps, "frames": len(pos), "poses": encode(np.column_stack((pos, quat, joints)), "<f4"),
    }


def build_page(path, paused=False):
    bundle = ROOT / MOTION_BUNDLE_PATH
    names = {}
    if (bundle / "manifest.tsv").is_file():
        with (bundle / "manifest.tsv").open(encoding="utf-8", newline="") as f:
            names = {(bundle / row["path"]).resolve(): row["source_file"] for row in csv.DictReader(f, delimiter="\t")}
    clips = [clip_data(p, names.get(p)) for p in _motion_files(path)]
    # Start with a moving example instead of the long initial stand in most PHP clips.
    preferred = "walk_arc_cw_loop_002__A046.npz"
    first = next((i for i, clip in enumerate(clips) if clip["file"] == preferred), 0)
    payload = {**robot_data(), "clips": clips, "first": first, "paused": paused}
    page = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    for name in ("scene", "player"):
        page = page.replace(f"/*@{name}*/", (TEMPLATE / f"{name}.js").read_text(encoding="utf-8"))
    # A user-selected filename must not be able to close a script tag.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("/*@data*/", encoded), len(clips), sum(c["frames"] for c in clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="Single locomotion NPZ or directory")
    parser.add_argument("--path", help="As for audit_amp_motions.py, quote semicolon-separated directories")
    parser.add_argument("--output", type=Path, help="Defaults to output/amp_motions.html or output/<clip>.html")
    parser.add_argument("--no-open", action="store_true", help="Build the offline viewer without opening a browser")
    parser.add_argument("--paused", action="store_true", help="Start on the first frame")
    args = parser.parse_args()
    if args.input and args.path:
        parser.error("Specify either a positional input or --path")
    path = args.path or args.input or training_motion_path(os.environ.get("AMP_MOTION_DIR") or ROOT / DEFAULT_MOTION_PATH)
    single = ";" not in str(path) and Path(path).suffix.lower() == ".npz"
    name = Path(path).stem if single else "amp_motions"
    output = (args.output or ROOT / "output" / f"{name}.html").expanduser().resolve()
    if output.suffix.lower() != ".html":
        parser.error("--output must end in .html")
    try:
        if output.exists():
            with output.open("rb") as f:
                if b"G1 AMP offline viewer" not in f.read(128):
                    parser.error(f"Refusing to overwrite unrelated file: {output}")
        page, count, frames = build_page(path, args.paused)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(page, encoding="utf-8")
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.error(str(exc))
    print(f"G1 AMP: {count} clips, {frames:,} frames. Open {output}")
    if not args.no_open:
        webbrowser.open(output.as_uri())


if __name__ == "__main__":
    main()
