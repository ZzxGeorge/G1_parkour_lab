"""Keyboard state independent of the window backend. All commands use SI units."""

import numpy as np


class Keyboard:
    """Hold a key to drive. A stop clears held keys until the next fresh press."""

    def __init__(self, speed=.5, yaw_rate=1.):
        if not (0. < speed <= 1.5 and 0. < yaw_rate <= 1.57):
            raise ValueError("Expected speed in (0, 1.5] m/s and yaw-rate in (0, 1.57] rad/s.")
        self.speed = speed
        self.yaw_rate = yaw_rate
        self.keys = set()
        self.reset = False
        self.paused = False

    def press(self, key):
        if key in ("SPACE", "R", "P"):
            self.keys.clear()
            if key == "R":
                self.reset = True
                self.paused = False
            elif key == "P":
                self.paused = not self.paused
        elif key in ("1", "2", "3"):
            self.speed = {"1": .3, "2": .5, "3": 1.0}[key]
        elif not self.paused and key in ("W", "S", "A", "D", "Q", "E"):
            self.keys.add(key)

    def release(self, key):
        self.keys.discard(key)

    def command(self):
        def axis(positive, negative):
            return int(positive in self.keys) - int(negative in self.keys)

        # Keep backward and lateral commands inside the CmdV4 envelope.
        return np.array((max(-.7, self.speed * axis("W", "S")),
                         min(.7, self.speed) * axis("A", "D"),
                         self.yaw_rate * axis("Q", "E")), dtype=np.float32)
