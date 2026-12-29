"""995D collision scenes, real terrain scans and five-frame student observations."""

import mujoco as mj
import numpy as np

from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_TERMS
from .generalization_plan import H0
from .robot import G1, INITIAL_Z, build_spec


PLATFORM_HEIGHT = H0  # Backwards-compatible name for existing players.
APPROACH = 2.5
# Isaac Lab GridPattern(ordering="xy") flattens x first, then y.
_X, _Y = np.meshgrid(np.arange(-15, 16) * .1, np.arange(-8, 9) * .1, indexing="xy")
_GRID = np.column_stack((_X.ravel(), _Y.ravel()))


def build_height_model(friction=.6, *, flat=False, length=3., width=3., height=H0,
                       exit_height=None, center=(0., 0.), thickness=None):
    """Use a plane for a single box, or two separate floors for independent rises and drops."""
    spec = build_spec(friction=friction)
    if flat:
        return spec.compile()
    drop = height if exit_height is None else exit_height
    if not np.isfinite((length, width, height, drop, *center)).all() or min(length, width, height, drop) <= 0.:
        raise ValueError("Platform dimensions must be finite and positive and its center finite.")
    top = max(height, drop)
    if exit_height is not None:
        # The two static slabs meet underneath the middle platform. Replace the
        # infinite plane entirely so it cannot mask or double-load either floor.
        entry = spec.geom("ground")
        exit_floor = spec.worldbody.add_geom(name="exit_ground", material="grid",
                                              friction=[friction, .005, .0001])
        span = length / 2 + 12.  # 12 m of unobstructed run-in and run-out.
        for slab, sign, z in ((entry, -1, top - height), (exit_floor, 1, top - drop)):
            slab.type = mj.mjtGeom.mjGEOM_BOX
            slab.pos[:] = [center[0] + sign * span / 2, center[1], z - .25]
            slab.size[:] = [span / 2, width / 2 + 12., .25]
    # The optional C.2 solid extends below the ground, preserving its real top.
    half = (top if thickness is None else thickness) / 2
    spec.worldbody.add_geom(
        name="platform", type=mj.mjtGeom.mjGEOM_BOX, pos=[*center, top - half], size=[length/2, width/2, half],
        friction=[friction, .005, .0001], rgba=[.64, .44, .24, 1.],
    )
    return spec.compile()


class HeightG1(G1):
    # The flat-ground tilt threshold can trigger during a normal ascent.
    # Keep simulating even after a fall until the operator resets.
    stop_on_fall = False

    def __init__(self, model, spawn="ground", *, spawn_yaw_deg=0.):
        self.spawn = spawn
        self.spawn_yaw = np.deg2rad(spawn_yaw_deg)
        box = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "platform")
        self.box = None if box == -1 else box
        ground = model.geom("ground").id
        exit_floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "exit_ground")
        self.exit_ground = ground if exit_floor == -1 else exit_floor
        self.terrain_ids = tuple(i for i in (ground, exit_floor, box) if i != -1)
        # Cache the exact worldbody collision footprints. A plane's third size
        # component is visual thickness and must not shift its support height.
        self._rectangles = []
        self._floor_z = -np.inf
        surface = {}
        for i in self.terrain_ids:
            p, h = model.geom_pos[i], model.geom_size[i]
            if model.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE:
                surface[i] = self._floor_z = p[2]
            else:
                surface[i] = p[2] + h[2]
                self._rectangles.append((p[0]-h[0], p[0]+h[0], p[1]-h[1], p[1]+h[1], surface[i]))
        self.entry_z, self.exit_z = surface[ground], surface[self.exit_ground]
        self.top_z = surface.get(self.box, self.entry_z)
        if self.box is None:
            self.scene_label = "Flat"
        else:
            length, width = model.geom_size[self.box, :2] * 2
            self.scene_label = f"Box {length:g} x {width:g} x {self.top_z - self.entry_z:g} m"
            if self.exit_ground != ground:
                self.scene_label += f"    Drop {self.top_z - self.exit_z:g} m"
        self.history = [np.empty((frames, dim), np.float32) for _, dim, frames in STUDENT_TERMS[2:]]
        super().__init__(model)  # calls reset after setting up the joint and body indices

    def reset(self, spawn=None, *, start_xy=None, start_yaw=None):
        if spawn is not None:
            self.spawn = spawn
        if self.box is None and self.spawn == "flat":
            position = (0., 0., INITIAL_Z)
        elif self.box is not None and self.spawn in ("ground", "platform"):
            center, half = self.model.geom_pos[self.box], self.model.geom_size[self.box]
            if self.spawn == "ground":
                floor_z = self.exit_z if start_xy is not None and start_xy[0] > center[0] else self.entry_z
                position = (center[0] - half[0] - APPROACH, center[1], floor_z + INITIAL_Z)
            else:
                position = (center[0], center[1], self.top_z + INITIAL_Z)
        else:
            raise ValueError(f"Spawn {self.spawn} is incompatible with {self.scene_label}.")
        if start_xy is not None:
            position = (*start_xy, position[2])
        super().reset(position, yaw=self.spawn_yaw if start_yaw is None else start_yaw)
        for history, value in zip(self.history, self.proprioception(), strict=True):
            history[:] = value  # prefill all five frames, including the zero action

    def height_scan(self):
        """Highest terrain hit at each yaw-aligned ray, excluding the robot."""
        d = self.data
        origin = d.xpos[self.torso]
        if self.box is None:
            height = origin[2] - self._floor_z - .5
            return np.full(len(_GRID), np.clip(height, -1., 1.))
        forward = d.xmat[self.torso].reshape(3, 3)[:, 0]
        yaw = np.arctan2(forward[1], forward[0])
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = (origin[:2] + _GRID @ np.array([[c, s], [-s, c]])).T
        hits = np.full(len(x), self._floor_z)
        for xmin, xmax, ymin, ymax, z in self._rectangles:
            inside = (xmin <= x) & (x <= xmax) & (ymin <= y) & (y <= ymax)
            np.maximum(hits, z, out=hits, where=inside)
        # Isaac Lab's +20 m ray origin offset does not enter mdp.height_scan.
        return np.clip(origin[2] - hits - .5, -1., 1.)

    def observe(self, command):
        # Reading a new command, drawing or pausing must never advance history.
        obs = np.concatenate((self.height_scan(), command, *(h.ravel() for h in self.history)), dtype=np.float32)
        if obs.shape != (STUDENT_DIM,) or not np.isfinite(obs).all():
            raise ValueError("Invalid Stage 2 student observation.")
        return obs

    def step(self, action):
        super().step(action)
        # One write per 50 Hz control step, after all four physics substeps.
        for history, value in zip(self.history, self.proprioception(), strict=True):
            history[:-1] = history[1:]
            history[-1] = value
