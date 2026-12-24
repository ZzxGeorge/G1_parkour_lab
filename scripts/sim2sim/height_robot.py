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


def build_height_model(friction=.6):
    spec = build_spec(friction=friction)
    half = PLATFORM_HEIGHT / 2
    spec.worldbody.add_geom(
        name="platform", type=mj.mjtGeom.mjGEOM_BOX, pos=[0., 0., half], size=[1.5, 1.5, half],
        friction=[friction, .005, .0001], rgba=[.64, .44, .24, 1.],
    )
    return spec.compile()


class HeightG1(G1):
    # The flat-ground tilt threshold can trigger during a normal ascent.
    # Keep simulating even after a fall until the operator resets.
    stop_on_fall = False

    def __init__(self, model, spawn="ground"):
        self.spawn = spawn
        self.box = model.geom("platform").id
        self.history = [np.empty((frames, dim), np.float32) for _, dim, frames in STUDENT_TERMS[2:]]
        super().__init__(model)  # calls reset after setting up the joint and body indices

    def reset(self, spawn=None):
        if spawn is not None:
            self.spawn = spawn
        center, half = self.model.geom_pos[self.box], self.model.geom_size[self.box]
        if self.spawn == "ground":
            position = (center[0] - half[0] - APPROACH, center[1], INITIAL_Z)
        elif self.spawn == "platform":
            position = (center[0], center[1], center[2] + half[2] + INITIAL_Z)
        else:
            raise ValueError(f"Unknown spawn: {self.spawn}")
        super().reset(position)
        for history, value in zip(self.history, self.proprioception(), strict=True):
            history[:] = value  # prefill all five frames, including the zero action

    def height_scan(self):
        """Vertical rays against just the plane and axis-aligned collision box."""
        d = self.data
        origin = d.xpos[self.torso]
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
