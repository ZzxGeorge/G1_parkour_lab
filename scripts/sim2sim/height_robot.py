"""Stage 2 collision scene, real terrain scan and five-frame student observations."""

import mujoco as mj
import numpy as np

from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_TERMS
from .robot import G1, INITIAL_Z, build_spec


# climb_58_clip_02_retargeted.npz: obstacle_pos[2] + obstacle_size[2] / 2.
# Only the exposed height is needed. Playback has no dependency on the motion file.
PLATFORM_HEIGHT = .585843026638031
APPROACH = 2.5
# Isaac Lab GridPattern(ordering="xy") flattens x first, then y.
_X, _Y = np.meshgrid(np.arange(-15, 16) * .1, np.arange(-8, 9) * .1, indexing="xy")
_GRID = np.column_stack((_X.ravel(), _Y.ravel()))


def build_height_model(friction=.6, *, flat=False, length=3., width=3., center=(0., 0.)):
    spec = build_spec(friction=friction)
    if flat:
        return spec.compile()
    if not np.isfinite((length, width, *center)).all() or min(length, width) <= 0.:
        raise ValueError("Platform dimensions must be finite and positive and its center finite.")
    half = PLATFORM_HEIGHT / 2
    spec.worldbody.add_geom(
        name="platform", type=mj.mjtGeom.mjGEOM_BOX, pos=[*center, half], size=[length/2, width/2, half],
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
        if self.box is None:
            self.scene_label = "Flat"
        else:
            length, width = model.geom_size[self.box, :2] * 2
            self.scene_label = f"Box {length:g} x {width:g} m"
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
                position = (center[0] - half[0] - APPROACH, center[1], INITIAL_Z)
            else:
                position = (center[0], center[1], center[2] + half[2] + INITIAL_Z)
        else:
            raise ValueError(f"Spawn {self.spawn} is incompatible with {self.scene_label}.")
        if start_xy is not None:
            position = (*start_xy, position[2])
        super().reset(position, yaw=self.spawn_yaw if start_yaw is None else start_yaw)
        for history, value in zip(self.history, self.proprioception(), strict=True):
            history[:] = value  # prefill all five frames, including the zero action

    def height_scan(self):
        """Vertical rays against just the plane and axis-aligned collision box."""
        d = self.data
        origin = d.xpos[self.torso]
        if self.box is None:
            height = origin[2] - d.geom_xpos[self.ground, 2] - .5
            return np.full(len(_GRID), np.clip(height, -1., 1.))
        forward = d.xmat[self.torso].reshape(3, 3)[:, 0]
        yaw = np.arctan2(forward[1], forward[0])
        c, s = np.cos(yaw), np.sin(yaw)
        xy = origin[:2] + _GRID @ np.array([[c, s], [-s, c]])
        center, half = d.geom_xpos[self.box], self.model.geom_size[self.box]
        on_top = (np.abs(xy - center[:2]) <= half[:2]).all(axis=1)
        hits = np.where(on_top, center[2] + half[2], d.geom_xpos[self.ground, 2])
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
