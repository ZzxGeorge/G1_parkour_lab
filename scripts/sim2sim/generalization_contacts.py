"""Read-only 50 Hz event tracking for a single ascent, descent, or both in one episode."""

import numpy as np

from .height_eval import _Contacts, _LIMITS


class GeneralizationContacts(_Contacts):
    """Latch the first physical occurrence, even across later command changes and falls."""

    names = ("up_started", "hand", "knee", "hand_to_knee", "foot_on_platform", "up_recovered",
             "reached_exit", "down_started", "swing", "crossed", "controlled", "jumped", "landed",
             "down_recovered", "wrong_edge", "off_platform", "fallen")

    def __init__(self, robot, *, down_only=False, exit_edge="+X", exit_z=None):
        super().__init__(robot, skills=True, exit_edge=exit_edge)
        self.down_only = down_only
        self.exit_z = robot.exit_z if exit_z is None else exit_z
        self.center = robot.model.geom_pos[robot.box, :2]
        self.half = robot.model.geom_size[robot.box, :2]
        for name in self.names:
            setattr(self, name, False)
            setattr(self, name + "_s", None)

    def _mark(self, name, when):
        if getattr(self, name + "_s") is None:
            setattr(self, name, True)
            setattr(self, name + "_s", float(when))

    def events(self):
        row = {key: getattr(self, key) for name in self.names for key in (name, name + "_s")}
        return dict(row, exit_speed_mps=self.exit_speed_mps, bearing=self.bearing)

    def measure(self, robot, command=None):
        """Observe the outgoing state and the command consumed by that control step."""
        top, load, _, fell = self._forces(robot)
        now = round(robot.data.time, 6)
        if fell:
            self._mark("fallen", now)
        # Same intent projection as Stage 3. The measured fallback supports offline state traces.
        velocity = (robot.data.qvel[robot.root_v:robot.root_v+2] if command is None
                    else robot.yaw_rotation() @ command[:2])
        if not self.down_only and not self.up_recovered:
            self._up(robot, top, velocity[0], now)
        else:
            self._down(robot, top[self.feet], load, velocity @ self.edge.normal, now)
        if self.fallen or self.wrong_edge:
            self.bearing = False

    def _up(self, robot, top, toward, now):
        dx, dy = robot.position[:2] - self.center
        x = dx + self.half[0]  # all approaches use the -X entrance
        lane = abs(dy) <= self.half[1]
        if -.40 <= x <= 0. and lane and toward > 1.e-4:
            self._mark("up_started", now)
        # Oblique approaches may start outside the lane, before the entrance.
        if (x >= 0. and not lane) or dx > self.half[0]:
            self._mark("wrong_edge", now)
        if top[self.hands].max() >= _LIMITS.contact_n:
            self._mark("hand", now)
        if top[self.right_knee] >= _LIMITS.contact_n:
            self._mark("knee", now)
            if self.hand:
                self._mark("hand_to_knee", now)
        feet = top[self.feet]
        if feet.max() >= _LIMITS.min_foot_n:
            self._mark("foot_on_platform", now)
        # Hands and knees are diagnostics only. A low step may need neither.
        if self.up_started:
            self._ascent(robot, feet, self.fallen or self.wrong_edge)
        if self.recovered_s is not None:
            self._mark("up_recovered", now)
            self.top_seen = True
            self._reset_support()  # only the destination-specific physical counters

    def _down(self, robot, top, load, toward, now):
        x, y = self.edge.project(robot.position[:2])
        lane = abs(y) <= self.edge.width * .5
        # The return-side experiment starts near its own exit after ascent.
        # Wait for an outbound command before counting arrival at that exit.
        if -.40 <= x <= 0. and lane and toward > 1.e-4:
            self._mark("reached_exit", now)
            if x >= -.20:
                self._mark("down_started", now)
        if self.down_recovered:
            # After a valid landing, the lower surface extends beyond the
            # target edge's width. An oblique walk may keep moving sideways.
            self.bearing = self._bearing(robot, self.exit_load, robot.position[2] - self.exit_z)
            if x < 0.:
                self._mark("wrong_edge", now)
            return
        lower_contact = load - top >= _LIMITS.min_foot_n
        if x >= 0. or x < -self.edge.depth or not lane or lower_contact.any():
            self._mark("off_platform", now)
        if x < -self.edge.depth or not lane:
            self._mark("wrong_edge", now)
        if lower_contact.any():
            # A foot can land before the pelvis crosses. Reject lower support
            # beyond a different side, even when the pelvis is still on top.
            foot_x, foot_y = self.edge.project(robot.data.xpos[self.feet, :2])
            wrong = (foot_x < -self.edge.depth) | (np.abs(foot_y) > self.edge.width * .5)
            if (wrong & lower_contact).any():
                self._mark("wrong_edge", now)
        self._descent(robot, top, self.exit_load, self.fallen or self.wrong_edge, exit_z=self.exit_z,
                      active=self.down_started)
        if not self.crossed:
            self.bearing = self._bearing(robot, top, robot.position[2] - robot.top_z)
        if self.swing_s is not None:
            self.swing = True
        if self.land_s is not None:
            self._mark("landed", self.land_s)
        for name in ("crossed", "controlled", "jumped"):
            if getattr(self, name):
                self._mark(name, now)
        if self.recovered_s is not None:
            self._mark("down_recovered", now)
