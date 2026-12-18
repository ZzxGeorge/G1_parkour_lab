"""Check a source checkout with Python only. Run with python scripts/check_repo.py."""

import ast
import importlib
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/instinctlab"
LAB = SOURCE / "instinctlab"
MOTIONS = LAB / "tasks/shadowing/beyondmimic/config/g1/motions"
PIPELINE = (
    "Unified-OmniLoco",
    "Perceptive-Parkour-Climb58",
    "Unified-Height-Dagger-Hist5",
    "Masked-Transition-PPO-Hist5",
    "Unified-Depth-Dagger",
    "Masked-Transition-Depth-PPO",
)


def source_classes():
    """Parse source without importing the simulator. Index classes and direct re-exports."""
    classes = set()
    exports = {}
    count = 0
    for folder in (ROOT / "scripts", ROOT / "source"):
        for path in folder.rglob("*.py"):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            count += 1
            if not path.is_relative_to(LAB):
                continue
            module = ".".join(path.relative_to(SOURCE).with_suffix("").parts).removesuffix(".__init__")
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    classes.add(f"{module}:{node.name}")
                elif isinstance(node, ast.ImportFrom) and path.name == "__init__.py" and node.level == 1 and node.module:
                    for alias in node.names:
                        exports[f"{module}:{alias.asname or alias.name}"] = f"{module}.{node.module}:{alias.name}"
    print(f"Parsed {count} Python files")
    return classes | {alias for alias, target in exports.items() if target in classes}


def check_tasks(classes):
    registered = set()

    def register(id, entry_point, kwargs, **options):
        if id in registered:
            raise ValueError(f"Duplicate Gym registration: {id}")
        registered.add(id)
        for ref in (entry_point, kwargs["env_cfg_entry_point"], kwargs["instinct_rl_cfg_entry_point"]):
            if ref not in classes:
                raise ValueError(f"{id}: missing class {ref}")

    # Execute the real registration loops. OmniLoco imports its classes eagerly,
    # so stand in for them with the same module:class strings as the other tasks.
    loco = "instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg"
    names = {ref.split(":")[1]: ref for ref in classes if ref.startswith(loco + ":")}
    stubs = {"gymnasium": SimpleNamespace(register=register), loco: SimpleNamespace(**names)}
    with patch.dict(sys.modules, stubs), patch.object(sys, "path", [str(SOURCE), *sys.path]):
        importlib.import_module("instinctlab")

    required = {f"Instinct-{task}-G1{play}-v0" for task in PIPELINE for play in ("", "-Play")}
    if missing := required - registered:
        raise ValueError(f"Missing training or play tasks: {sorted(missing)}")
    print(f"Checked {len(registered)} Gym registrations including {len(required)} pipeline tasks")


def check_robot():
    robot = LAB / "assets/resources/unitree_g1/official_rev10"
    # Compare strings to catch Linux path errors even on case-insensitive filesystems.
    files = {p.relative_to(robot).as_posix() for p in robot.rglob("*") if p.is_file() and p.stat().st_size}
    for suffix in ("", "_visual"):
        name = f"g1_29dof_rev_1_0{suffix}.urdf"
        if name not in files:
            raise FileNotFoundError(robot / name)
        meshes = {node.attrib["filename"] for node in ET.parse(robot / name).iter("mesh")}
        if not meshes or meshes - files:
            raise ValueError(f"{name}: invalid mesh list, missing {sorted(meshes - files)}")
        print(f"Checked {name} with {len(meshes)} meshes")


def check_motions():
    # All four clips supply obstacle metadata at module import time.
    required = {
        "vault/g1_vault_only_motion_selection.yaml": "g1_speed_vault_retargeted.npz",
        "parkour/climb_58/climb_58_clip_02_motion_selection.yaml": "climb_58_clip_02_retargeted.npz",
        "parkour/low_step/low_step_motion_selection.yaml": "forward_walk0.8s_step0s_retargeted.npz",
        "parkour/low_climb_76/low_climb_76_motion_selection.yaml": "forward_walk0.9s_step0.7s_retargeted.npz",
    }
    archives = {p.relative_to(MOTIONS).as_posix() for p in MOTIONS.rglob("*.npz")}
    selections = {p.relative_to(MOTIONS).as_posix() for p in MOTIONS.rglob("*_motion_selection.yaml")}
    if missing := required.keys() - selections:
        raise ValueError(f"Missing motion selections: {sorted(missing)}")
    for name in sorted(selections):
        # Read the repository's simple '- file: clip.npz' format without PyYAML.
        text = (MOTIONS / name).read_text(encoding="utf-8-sig")
        if not re.search(r"(?m)^selected_files:\s*$", text):
            raise ValueError(f"{name}: missing selected_files")
        clips = [v.strip().strip("'\"") for v in re.findall(r"(?m)^\s*-\s*file:([^#\n]*)", text)]
        if not clips or (name in required and required[name] not in clips):
            raise ValueError(f"{name}: expected {required.get(name, 'a motion clip')}")
        for clip in clips:
            if (Path(name).parent / clip).as_posix() not in archives:
                raise ValueError(f"{name}: missing motion {clip}")
    for name in sorted(archives):
        try:
            with zipfile.ZipFile(MOTIONS / name) as archive:
                if not any(key.endswith(".npy") for key in archive.namelist()) or archive.testzip() is not None:
                    raise ValueError(f"Empty or corrupt motion archive: {name}")
        except (zipfile.BadZipFile, zlib.error, EOFError) as error:
            raise ValueError(f"{name}: {error}") from error
    print(f"Checked {len(selections)} selections and {len(archives)} NPZ archives (CRC)")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    check_tasks(source_classes())
    check_robot()
    check_motions()
