"""V3.3-C.1 geometry probes and continuous short-platform traversals."""

import math

import numpy as np

from .generalization_contacts import GeneralizationContacts
from .generalization_episode import run_trial
from .generalization_motion import Movement, heading
from .height_eval import _Contacts, _LIMITS
from .height_skills import STOP
from .robot import DT


def run_geometry_trial(robot, policy, cfg, case, render=None):
    """Use the E1/E2/E4 episode unchanged. Measure the outgoing state at skill entry."""
    down = case["direction"] == "DOWN"
    center = robot.model.geom_pos[robot.box, :2]
    half = robot.model.geom_size[robot.box, :2]
    edge_x = center[0] + (half[0] if down else -half[0])
    probe = dict(edge_s=None, edge_yaw_deg=None, edge_vx_mps=None, edge_vy_mps=None,
                 edge_speed_mps=None, edge_support=None, edge_lateral_m=None, max_abs_lateral_m=0.)

    def measure(robot, command):
        x, y = robot.position[:2] - (edge_x, center[1])
        probe["max_abs_lateral_m"] = max(probe["max_abs_lateral_m"], abs(y))
        # The same start bands and intent projection as GeneralizationContacts.
        if (probe["edge_s"] is None and (-.20 if down else -.40) <= x <= 0. and abs(y) <= half[1]
                and (robot.yaw_rotation() @ command[:2])[0] > 1.e-4):
            contacts = _Contacts(robot)
            _, load, _, _ = contacts._forces(robot)
            left, right = load >= _LIMITS.min_foot_n
            vx, vy = robot.data.qvel[robot.root_v:robot.root_v+2]
            probe.update(edge_s=round(robot.data.time, 6), edge_yaw_deg=math.degrees(heading(robot)),
                         edge_vx_mps=vx, edge_vy_mps=vy, edge_speed_mps=math.hypot(vx, vy),
                         edge_support=("none", "left", "right", "both")[int(left) + 2 * int(right)],
                         edge_lateral_m=y)
        if render is not None:
            render(robot, command)

    run = _short_chain if case["variant"] == "short_chain" else run_trial
    row = run(robot, policy, cfg, case, measure)
    return {**row, **probe}


class _ShortContacts:
    """Independent support counters let a loaded step lead directly into descent."""

    def __init__(self, robot):
        self.up = GeneralizationContacts(robot)
        self.down = GeneralizationContacts(robot, down_only=True)
        self.entered = False
        self.top_load_steps = self.streak = self.max_top_load_steps = 0

    def measure(self, robot, command):
        up, down = self.up, self.down
        now = round(robot.data.time, 6)
        top, load, _, fell = up._forces(robot)
        x, y = down.edge.project(robot.position[:2])
        toward = (robot.yaw_rotation() @ command[:2])[0]
        if fell:
            up._mark("fallen", now)
            down._mark("fallen", now)
        # _up would flag any +X departure before standard recovery as wrong.
        # Only probe the ascent while the pelvis is still on the approach side.
        if x <= 0. and not up.up_recovered and not down.crossed:
            up._up(robot, top, toward, now)
        if -down.edge.depth <= x <= 0. and abs(y) <= down.edge.width / 2:
            self.entered = True
        if (up.wrong_edge or (self.entered and x < -down.edge.depth)
                or (not down.down_recovered and x >= -down.edge.depth and abs(y) > down.edge.width / 2)):
            down._mark("wrong_edge", now)

        feet = top[up.feet]
        # Count trailing-foot support past the exit too, but never accept the
        # first load after the pelvis has already flown over the platform.
        loaded = bool(up.up_started and (x <= 0. or self.top_load_steps) and feet.max() >= _LIMITS.min_foot_n)
        self.top_load_steps += int(loaded)
        self.streak = self.streak + 1 if loaded else 0
        self.max_top_load_steps = max(self.max_top_load_steps, self.streak)
        if self.entered and self.top_load_steps:
            down.top_seen = True
            down.forces[:] = up.forces
            down.exit_load[:] = up.exit_load
            # A trailing foot still on the entry floor is not a landing.
            # Both sides share one MuJoCo plane. Retain target and side contacts.
            foot_x, foot_y = down.edge.project(robot.data.xpos[up.feet, :2])
            outgoing = (foot_x > 0.) | (np.abs(foot_y) > down.edge.width / 2)
            down._down(robot, feet, np.where(outgoing, load, feet), toward, now)

        if fell:
            return "fall"
        if down.wrong_edge:
            return "wrong_edge"
        if x >= 0. and not self.top_load_steps:
            return "no_top_load"
        if down.jumped:
            return "excess_flight"
        if x >= 0. and not down.controlled:
            return "uncontrolled_exit"
        return ""

    def events(self):
        row = self.down.events()
        for key in ("up_started", "hand", "knee", "hand_to_knee", "foot_on_platform", "up_recovered"):
            row[key] = getattr(self.up, key)
            row[key + "_s"] = getattr(self.up, key + "_s")
        row.update(top_load_steps=self.top_load_steps, max_top_load_steps=self.max_top_load_steps,
                   forward_pass=self.down.crossed, valid_exit=self.down.controlled and not self.down.jumped)
        return row


def _short_chain(robot, policy, cfg, case, measure):
    robot.reset(spawn="ground", start_xy=(case["start_x"], case["start_y"]),
                start_yaw=math.radians(case["start_yaw_deg"]))
    start_z = float(robot.position[2])
    contact = _ShortContacts(robot)
    down = contact.down
    warmup = round(cfg.warmup_s / DT)
    travel = (case["distance_m"] + case["length"]) / cfg.speed
    deadline = warmup + round((travel + cfg.up_budget_s + cfg.down_budget_s) / DT)
    forward = np.array([cfg.speed, 0., 0.], np.float32)
    stop = np.asarray(STOP, np.float32)
    motion = None
    step = 0
    while True:
        command = stop if step < warmup else forward
        robot.step(policy(robot.observe(command)))
        step += 1
        failure = contact.measure(robot, command)
        measure(robot, command)
        if failure:
            break
        if motion is not None:
            motion.record(robot.position[:2], heading(robot), robot.velocity(), down.bearing)
            if motion.done:
                segment = motion.segments[0]
                if not segment["supported"]:
                    failure = "post_support"
                elif not segment["passed"]:
                    failure = "response_walk"
                break
        elif down.down_recovered:
            motion = Movement(cfg, DT, [("walk", cfg.post_s, forward)], robot.position[:2], heading(robot))
        elif step >= deadline:
            if contact.top_load_steps:
                failure = "timeout_down" if down.down_started else "timeout_exit_approach"
            else:
                failure = "timeout_up" if contact.up.up_started else "timeout_approach"
            break

    row = dict(case, **contact.events())
    row.update(start_z=start_z, entry_z=robot.entry_z, top_z=robot.top_z, exit_z=robot.exit_z,
               end_x=robot.position[0], end_y=robot.position[1], end_z=robot.position[2],
               end_yaw_deg=math.degrees(heading(robot)), steps=step, elapsed_s=step * DT,
               started=contact.up.up_started, recovered=down.down_recovered,
               stable=bool(motion and motion.done and motion.segments[0]["supported"]),
               success=not failure, failure=failure, timeout=failure.startswith("timeout"),
               post_recovery_failure=bool(failure and down.down_recovered), segment_results=[])
    if motion and motion.steps:
        row.update(motion.result())
    return row
