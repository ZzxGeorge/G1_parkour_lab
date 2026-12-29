"""High-level command schedules and response scoring. No write access to MuJoCo state."""

import math

import numpy as np

from .generalization_plan import NORMALS
from .height_skills import STOP


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading(robot):
    return math.atan2(robot.rotation[1, 0], robot.rotation[0, 0])


def platform_sequence(case, speed, xy):
    """Place the active part near the centre. A reverse segment frees space for the arcs."""
    length, width = case["length"], case["width"]
    scale = min(2., min(length, width) / 3.)
    ahead = min(.42 * length, max(.20, length/2 - .85 - xy[0]))
    side = min(.40 * scale, max(.16, width/2 - abs(xy[1]) - .50))
    reverse = min(.55 * scale, max(.15, xy[0] + ahead + length/2 - .55))
    arc_speed = min(speed, .40)
    pivot = .85 * math.sqrt(scale)
    return [
        ("settle", .85, STOP),
        ("forward", ahead / speed, (speed, 0., 0.)),
        ("stop", .9, STOP),
        ("left", side / .4, (0., .4, 0.)),
        ("right", side / .4, (0., -.4, 0.)),
        ("reverse", reverse / .4, (-.4, 0., 0.)),
        ("turn_left", pivot, (0., 0., 1.)),
        ("turn_right", pivot, (0., 0., -1.)),
        ("arc_left", pivot, (arc_speed, 0., .8)),
        ("arc_right", pivot, (arc_speed, 0., -.8)),
        ("final_stop", 1., STOP),
    ]


class Movement:
    """Score each commanded segment using actual signed travel, yaw and tail tracking."""

    def __init__(self, cfg, dt, sequence, xy, yaw):
        self.cfg, self.dt = cfg, dt
        self.sequence = [(name, max(1, round(s / dt)), np.array(cmd)) for name, s, cmd in sequence]
        self.origin = xy.copy()
        self.prev_xy = xy.copy()
        self.prev_yaw = yaw
        self.steps = self.path = self.angle = self.abs_angle = 0.
        self.errors = np.zeros(2)
        self.steps_log = []
        self.segments = []

    @property
    def done(self):
        return len(self.segments) == len(self.sequence)

    @property
    def command(self):
        return self.sequence[len(self.segments)][2]

    def record(self, xy, yaw, velocity, bearing):
        name, duration, cmd = self.sequence[len(self.segments)]
        delta = xy - self.prev_xy
        dyaw = wrap(yaw - self.prev_yaw)
        c, s = math.cos(self.prev_yaw), math.sin(self.prev_yaw)
        x, y = delta
        self.steps_log.append((c*x+s*y, c*y-s*x, dyaw, *velocity, float(bearing)))
        self.path += math.hypot(x, y)
        self.angle += dyaw
        self.abs_angle += abs(dyaw)
        self.prev_xy[:] = xy
        self.prev_yaw = yaw
        self.steps += 1
        self.errors += (np.linalg.norm(velocity[:2] - cmd[:2]), abs(velocity[2] - cmd[2]))
        if len(self.steps_log) == duration:
            self.segments.append(self._score(name, cmd))
            self.steps_log.clear()

    def _score(self, name, cmd):
        log = np.asarray(self.steps_log)
        n = min(max(1, len(log)//2), max(1, round(self.cfg.response_window_s / self.dt)))
        tail = log[-n:]
        seconds = self.dt * len(log)
        moved = log[:, :3].sum(axis=0)
        norm = np.linalg.norm(cmd[:2])
        # A motionless robot cannot pass a nonzero command, even at very low test speeds.
        fraction = self.cfg.min_motion_fraction
        translation = moved[:2] @ cmd[:2] >= fraction * seconds * norm**2
        rotation = moved[2] * cmd[2] >= fraction * seconds * cmd[2]**2
        mean = tail[:, 3:6].mean(axis=0)
        linear = np.linalg.norm(mean[:2] - cmd[:2]) <= max(.2, .65 * norm)
        yaw = abs(mean[2] - cmd[2]) <= max(.35, .65 * abs(cmd[2]))
        if norm == 0.:
            linear = np.linalg.norm(tail[:, 3:5], axis=1).mean() <= .2
        if cmd[2] == 0.:
            yaw = np.abs(tail[:, 5]).mean() <= .35
        supported = tail[:, 6].mean() >= self.cfg.min_bearing_fraction
        return dict(name=name, duration_s=seconds, command=cmd.tolist(), travel_body=moved.tolist(),
                    tail_velocity=mean.tolist(), supported=bool(supported),
                    passed=bool(supported and linear and yaw and translation and rotation))

    def result(self):
        xy, wz = self.errors / self.steps if self.steps else (None, None)
        return dict(xy_error_mps=xy, yaw_error_radps=wz, displacement_m=np.linalg.norm(self.prev_xy - self.origin),
                    path_length_m=self.path,
                    heading_change_deg=math.degrees(self.angle), heading_travel_deg=math.degrees(self.abs_angle),
                    segment_results=self.segments)


class Waypoints:
    """Experiment 6 goes via the centre, then aims through the specified face.
    Experiment 7 holds straight forward throughout the bridge without steering.
    """

    def __init__(self, case, cfg, start):
        self.cfg = cfg
        self.start = start.copy()
        self.normal = np.asarray(NORMALS[case["exit_edge"]])
        self.target = self.normal * (np.array([case["length"], case["width"]]) / 2 + .7)
        self.straight = case["experiment"] == 7
        self.via = self.moved = False

    def command(self, xy, yaw):
        speed = self.cfg.speed
        if self.straight:
            return (speed, 0., 0.)
        goal = self.target if self.via else np.zeros(2)
        delta = goal - xy
        error = wrap(math.atan2(delta[1], delta[0]) - yaw)
        # Turn in place when far off course. No pose edits at the turn or the exit.
        vx = 0. if abs(error) > .65 else speed * math.cos(error)
        if not self.via and self.normal[0] < .5:
            vx = min(vx, max(.25, np.linalg.norm(delta)))
        return (vx, 0., max(-1.2, min(1.2, 2.*error)))

    def record(self, xy, yaw, bearing):
        if not self.via:
            self.via = bool(xy[0] >= 0. if self.straight else np.linalg.norm(xy) <= self.cfg.via_radius)
        aligned = math.cos(yaw) * self.normal[0] + math.sin(yaw) * self.normal[1] > .7
        if self.via and bearing and aligned and np.linalg.norm(xy - self.start) >= .20:
            self.moved = True
