"""PHP motion/terrain pairs and playlists for the offline MuJoCo browser."""

import json
from pathlib import Path

import numpy as np

from scripts.tools.convert_parkour_motions import JOINT_NAMES


ROOT = Path(__file__).resolve().parents[2]
PHP = ROOT / "php_parkour"
SELECTION = ROOT / "selected_parkour_motions.json"
DATASETS = ("motions-low-step", "motions-high-step", "motions-low-climb-76", "motions-high-climb-76")
# Filenames alone are ambiguous across PHP datasets. Keep the source with every entry.
RECOMMENDED = (
    ("motions-low-step", "forward_walk0.8s_step0s_motion.npz"),
    ("motions-low-step", "forward_walk0.8s_step0.5s_motion.npz"),
    ("motions-low-step", "forward_walk0.8s_step1.0s_motion.npz"),
    ("motions-low-climb-76", "forward_walk0.9s_step0.7s_motion.npz"),
    ("motions-low-climb-76", "forward_walk0.9s_step1.2s_motion.npz"),
    ("motions-high-climb-76", "run_forward_0.6s_step0.8s_motion.npz"),
    ("motions-high-climb-76", "run_forward_1.0s_step0.8s_motion.npz"),
    ("motions-high-step", "run_forward_0.6s_step0s_motion.npz"),
)


def terrain_path(path):
    return path.with_name(path.name.removesuffix("_motion.npz") + "_terrain.npy")


def read_php(path, npz, variant=0):
    """Use the converter's Holosoma layout in memory, with a variable number of boxes."""
    qpos = npz["joint_pos"]
    if qpos.ndim != 2 or qpos.shape[1] != 36 or not np.array_equal(npz["joint_names"], JOINT_NAMES):
        raise ValueError(f"Unexpected PHP qpos or G1 joint order in {path}")
    terrain = np.load(terrain_path(path), allow_pickle=False)
    if terrain.ndim != 3 or terrain.shape[2] != 10 or not 0 <= variant < terrain.shape[1]:
        raise ValueError(f"Invalid terrain variant {variant} for {terrain_path(path)}: {terrain.shape}")
    # PHP supplies [box, variant, xyz + WXYZ + full extents]. No intermediate NPZ is written.
    boxes = [(row[:3], row[3:7], row[7:]) for row in terrain[:, variant, :]]
    return float(npz["fps"].item()), qpos[:, :3], qpos[:, 3:7], qpos[:, 7:], boxes


def install_component(name, folder):
    """Use PHP's release installer for either raw databases or prepared motion pairs."""
    if not (PHP / "release-assets.json").is_file():
        raise FileNotFoundError(f"Missing {name}. Place the official amazon-far/php_parkour checkout at {PHP}")
    from php_parkour.scripts import download_assets

    component = download_assets.read_component(PHP / "release-assets.json", name)
    archive = folder.with_suffix(".tar.gz")
    if archive.is_file() and download_assets.sha256(archive) == component["archive"]["sha256"]:
        # The official installer verifies both the release archive and individual extracted files.
        component["archive"]["url"] = archive.as_uri()
    print(f"Installing {name} from {component['archive']['url']}", flush=True)
    download_assets.fetch(component, folder)


def dataset_files(name):
    """Prefer the local release bundles. Fetch only missing/incomplete datasets."""
    folder = PHP / f"php-{name}-v1"
    manifest = PHP / "release-assets.json"
    count = json.loads(manifest.read_text(encoding="utf-8"))["components"][name]["motion_count"] if manifest.is_file() else 0
    for location in (folder, PHP / name, Path.home() / ".cache/php-parkour" / name):
        paths = sorted(location.glob("*_motion.npz"))
        if paths and len(paths) >= count and all(terrain_path(p).is_file() for p in paths):
            return paths
    install_component(name, folder)
    return sorted(folder.glob("*_motion.npz"))


def playlist(dataset="all", keyword="", recommended=False):
    groups = DATASETS if dataset == "all" else (dataset,)
    files = {(name, p.name): p for name in groups for p in dataset_files(name)}
    paths = [files[key] for key in RECOMMENDED] if recommended else files.values()
    matches = [p for p in paths if keyword.casefold() in p.name.casefold()]
    if not matches:
        raise ValueError(f"No motion matching {keyword!r} in {dataset}")
    return matches


def selections(destination=SELECTION):
    if not destination.exists():
        return []
    paths = json.loads(destination.read_text(encoding="utf-8"))
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise ValueError(f"Expected a list of motion paths in {destination}")
    return paths


def save_selection(path, destination=SELECTION):
    """Append once, preserving selection order across sessions and equal filenames in different sets."""
    paths = selections(destination)
    entry = path.resolve().as_posix()
    if entry not in paths:
        paths.append(entry)
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(paths, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    return paths
