"""Read original PHP G1 motion databases and cut frame-exact, traceable NPZ candidates."""

from functools import lru_cache
from itertools import count
import json
from pathlib import Path
import runpy

import numpy as np

from scripts.composable_parkour.parkour_library import PHP, ROOT, install_component
from scripts.tools.convert_parkour_motions import JOINT_NAMES, _save, read_g1_database


DATABASES = ("step", "step_high_speed", "climb_76", "climb_76_high_speed_up", "climb_76_high_speed_down")
MODES = ("full", "up", "down", "custom")
OUTPUT = ROOT / "output/parkour_candidates"
FPS = 60.


@lru_cache(maxsize=1)
def registry():
    # Import the declarative table alone, without PHP's scenario/runtime dependencies.
    path = PHP / "motion_matching/motion_matching/scenarios/skill_registry.py"
    return runpy.run_path(str(path))["SKILL_REGISTRY"]


def _asset_root(files):
    bundle = PHP / "php-motion-matching-database-v1"
    for root in (bundle, PHP, Path.home() / ".cache/php-parkour/databases"):
        if all((root / file).is_file() for file in files):
            return root
    install_component("databases", bundle)
    return bundle


class Database:
    """A motion family. All UI cuts use zero-based, inclusive clip-local endpoints."""

    def __init__(self, name):
        self.name = name
        skills = registry()
        self.windows = {}
        for direction in ("up", "down"):
            key = name if name.endswith("_" + direction) else f"{name}_{direction}"
            if key in skills:
                self.windows[direction] = skills[key]["search_ranges"][0]
        config = skills[name]
        filename = config.get("bin", f"database_g1_{name}.bin")
        self.terrains = [Path(file).with_suffix(".json") for file in config["terrains"]]
        root = _asset_root([filename, *self.terrains])
        self.path = root / filename
        self.starts, self.stops, self.joints, self.pos, self.quat = read_g1_database(self.path)
        if len(self.starts) != len(self.terrains) or np.ptp(self.stops - self.starts):
            raise ValueError(f"Expected one equal-length original/mirror pair in {filename}")
        # PHP's resampled Step High Speed has a small norm drift (notably frame 270).
        # Unit length preserves the rotation and sign and satisfies the existing NPZ contract.
        self.quat /= np.linalg.norm(self.quat, axis=1, keepdims=True)
        self.boxes = [json.loads((root / file).read_text(encoding="utf-8")) for file in self.terrains]

    def windows_for(self, index):
        # The registry's second climb_76_down tuple uses an out-of-bounds +1750.
        # Always map the first tuple to the actual same-phase frame of the paired clip.
        offset = int(self.starts[index] - self.starts[0])
        return {name: tuple(frame + offset for frame in triple) for name, triple in self.windows.items()}

    def bounds(self, index, mode, before=30, after=30, marks=(None, None)):
        start, stop = int(self.starts[index]), int(self.stops[index])
        last = stop - start - 1
        if mode == "full":
            return 0, last
        if mode == "custom":
            first, end = marks
            if first is None or end is None or not 0 <= first <= end <= last:
                raise ValueError(f"Set I and O in order within local frames 0..{last}")
            return first, end
        if mode not in self.windows:
            raise ValueError(f"No {mode.upper()} window for {self.name}")
        if min(before, after) < 0:
            raise ValueError("Frame padding cannot be negative")
        a, _, c = self.windows_for(index)[mode]
        # PHP bounds are exclusive, whereas the player shows both endpoints.
        return max(0, a - start - before), min(last, c - start + after - 1)

    def export(self, index, marks, directory=OUTPUT):
        first, end = self.bounds(index, "custom", marks=marks)
        begin = int(self.starts[index]) + first
        stop = int(self.starts[index]) + end + 1
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{self.name}_clip_{index:02d}_{first}-{end}"
        # Repeated S presses and existing candidates must never replace any data.
        for version in count(1):
            suffix = "" if version == 1 else f"_v{version}"
            target = directory / f"{stem}{suffix}_retargeted.npz"
            try:
                stream = target.open("xb")
            except FileExistsError:
                continue
            with stream:
                _save(stream, FPS, JOINT_NAMES, self.joints[begin:stop], self.pos[begin:stop],
                      self.quat[begin:stop], self.boxes[index],
                      source_database=self.path.name, source_clip=np.int32(index), mirrored=bool(index % 2),
                      source_range=np.array([begin, stop], dtype=np.int32),
                      clip_range=np.array([first, end + 1], dtype=np.int32),
                      source_clip_range=np.array([self.starts[index], self.stops[index]], dtype=np.int32),
                      source_terrain=self.terrains[index].as_posix())
            return target
