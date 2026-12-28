"""Headless key sequences. The policy only receives the usual 995D observation."""

from dataclasses import dataclass

import numpy as np


FORWARD = (.8, 0., 0.)
STOP = (0., 0., 0.)


@dataclass
class SkillCase:
    name: str
    approach: tuple
    after: tuple
    second: tuple | None = None
    cancel: bool = False

    def reset(self, robot):
        # Plan an open-loop arc ending normal to the edge at the nominal trigger.
        # A straight run-in lets the policy build speed first. Never correct the
        # simulated pose, heading or speed once the trial starts.
        center, half = robot.model.geom_pos[robot.box], robot.model.geom_size[robot.box]
        up = robot.spawn == "ground"
        goal = center[:2].copy()
        goal[0] += (-half[0] - .4) if up else (half[0] - .2)
        vx, vy, wz = self.approach
        self.yaw = -.4 * wz
        self.heading = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        if wz:
            c, s = np.cos(self.yaw/2), np.sin(self.yaw/2)
            delta = .4 * np.sinc(self.yaw / (2*np.pi)) * np.array([c*vx - s*vy, s*vx + c*vy])
            self.arc_start = goal - delta
            start = self.arc_start - .8 * self.heading
        else:
            start = goal - 1.4 * np.array([vx, vy])
        robot.reset(start_xy=start, start_yaw=self.yaw)
        self.arc_started = not wz
        self.cancel_x = goal[0] - .30
        self.switch_s = None

    def command(self, robot, contacts):
        # Events detected after the last physics step affect only the next key
        # command. No forced switch if the robot stalls before the event.
        if not self.arc_started and (robot.position[:2] - self.arc_start) @ self.heading >= 0.:
            self.arc_started = True
        event = contacts.hand_s if robot.spawn == "ground" else contacts.swing_s
        ready = robot.position[0] >= self.cancel_x if self.cancel else event is not None
        now = round(robot.data.time, 6)
        if self.switch_s is None:
            if not ready:
                return self.approach if self.arc_started else FORWARD
            self.switch_s = now
        # End the withdrawal after 1 s so it cannot drive off the opposite side.
        if self.cancel and now >= self.switch_s + 1. - 1.e-8:
            return STOP
        if self.second and now >= self.switch_s + .30 - 1.e-8:
            return self.second
        return self.after


def skill_cases():
    yield SkillCase("1_straight", FORWARD, FORWARD)
    yield SkillCase("2_release_all", FORWARD, STOP)
    for label, sign in (("left", 1.), ("right", -1.)):
        w, y = sign * 1.57, sign * .2
        turn, side = (.8, 0., w), (.8, y, 0.)
        yield SkillCase(f"3_add_{label}", FORWARD, turn)
        yield SkillCase(f"4_hold_{label}", turn, turn)
        yield SkillCase(f"5_release_{label}", turn, FORWARD)
        yield SkillCase(f"6_reverse_{label}", turn, (.8, 0., -w))
        yield SkillCase(f"7_side_{label}", side, side)
        yield SkillCase(f"8_segments_{label}", (.8, y, w), (.5, -y, -w), turn)
    yield SkillCase("entry_stop", FORWARD, STOP, cancel=True)
    yield SkillCase("entry_withdraw", FORWARD, (-.4, 0., 0.), cancel=True)
