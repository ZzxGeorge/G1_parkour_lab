"""Keyboard state independent of the window backend. All commands use SI units."""

import numpy as np


# Positive vx, absolute vy and absolute yaw rate. Reverse has a smaller range.
MAX_LIMITS = (1.5, .7, 1.57)
MAX_REVERSE = .7


class Keyboard:
    """Hold a key to drive. A stop clears held keys until the next fresh press."""

    def __init__(self, speed=.5, yaw_rate=1., *, spawn=None, max_forward=MAX_LIMITS[0]):
        self.max_limits = (max_forward, *MAX_LIMITS[1:])
        if not (0. < speed <= max_forward and 0. < yaw_rate <= MAX_LIMITS[2]):
            raise ValueError(f"Expected speed in (0, {max_forward}] m/s and yaw-rate in (0, 1.57] rad/s.")
        self.initial_limits = (speed, min(MAX_LIMITS[1], speed), yaw_rate)
        self.limits = list(self.initial_limits)
        self.keys = set()
        self.spawn = spawn  # Only the platform player enables spawn selection.
        self.reset = False
        self.paused = False

    def set_limit(self, index, value):
        """Update one cap without interrupting a held key or a paused simulation."""
        if not np.isfinite(value):
            raise ValueError("Expected a finite command limit.")
        self.limits[index] = round(min(self.max_limits[index], max(0., value)), 2)

    def restore_limits(self):
        self.limits[:] = self.initial_limits

    def press(self, key):
        if self.spawn in ("ground", "platform") and key in ("G", "T"):
            self.spawn = "ground" if key == "G" else "platform"
            key = "R"
        if key in ("SPACE", "R", "P"):
            self.keys.clear()
            if key == "R":
                self.reset = True
                self.paused = False
            elif key == "P":
                self.paused = not self.paused
        elif key in ("1", "2", "3"):
            # The original speed presets set both translation sliders, never yaw.
            for index in (0, 1):
                self.set_limit(index, {"1": .3, "2": .5, "3": 1.0}[key])
        elif not self.paused and key in ("W", "S", "A", "D", "Q", "E"):
            self.keys.add(key)

    def release(self, key):
        self.keys.discard(key)

    def command(self):
        def axis(positive, negative):
            return int(positive in self.keys) - int(negative in self.keys)

        x, y, yaw = self.limits
        return np.array((max(-MAX_REVERSE, x * axis("W", "S")),
                         y * axis("A", "D"), yaw * axis("Q", "E")), dtype=np.float32)
