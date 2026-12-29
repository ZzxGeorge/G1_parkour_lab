"""Run one continuous episode. Only the initial pose and velocity commands are scripted."""

import math

import numpy as np

from .generalization_contacts import GeneralizationContacts
from .generalization_motion import Movement, Waypoints, heading, platform_sequence
from .height_skills import STOP
from .robot import DT


def run_trial(robot, policy, cfg, case, render=None):
    direction = case["direction"]
    down, chain = direction == "DOWN", direction == "CHAIN"
    robot.reset(spawn="platform" if down else "ground", start_xy=(case["start_x"], case["start_y"]),
                start_yaw=math.radians(case["start_yaw_deg"]))
    origin = robot.position.copy()
    contact = GeneralizationContacts(robot, down_only=down, exit_edge=case["exit_edge"])
    forward = (cfg.speed, 0., 0.)
    warmup = round(cfg.warmup_s / DT)
    deadline = warmup + round((case["distance_m"] / cfg.speed +
                               (cfg.down_budget_s if down else cfg.up_budget_s)) / DT)
    route = motion = None
    motion_s = None
    recovery_yaw_deg = None
    failure = ""
    step = 0
    # An ascent recovery only changes the next command. The same robot, Actor
    # and five-frame history remain live through navigation and the descent.
    while True:
        if step < warmup:
            command = STOP
        elif motion is not None:
            command = motion.command
        elif route is not None and not contact.down_started:
            command = route.command(robot.position[:2], heading(robot))
        else:
            command = forward
        command = np.asarray(command, dtype=np.float32)
        robot.step(policy(robot.observe(command)))
        step += 1
        contact.measure(robot, command)
        if render is not None:
            render(robot, command)
        pos = robot.position[:2]
        yaw = heading(robot)
        if motion is not None:
            motion.record(pos, yaw, robot.velocity(), contact.bearing)
        if contact.fallen:
            failure = "fall"
        elif contact.wrong_edge:
            failure = "wrong_edge"
        elif not (chain or down) and contact.off_platform:
            failure = "unexpected_exit"
        elif contact.jumped:
            failure = "excess_flight"
        elif contact.crossed and not contact.controlled:
            failure = "uncontrolled_exit"
        if failure:
            break

        if motion is not None:
            if motion.done:
                for segment in motion.segments:
                    if not segment["supported"]:
                        failure = "post_support"
                        break
                    if not segment["passed"]:
                        failure = "response_" + segment["name"]
                        break
                break
            continue

        if chain and contact.up_recovered:
            if route is None:
                route = Waypoints(case, cfg, pos)
                seconds = 1.6 * max(case["length"], case["width"]) / cfg.speed + 6. + cfg.down_budget_s
                deadline = step + round(seconds / DT)
            route.record(pos, yaw, contact.bearing)
            if route.moved and motion_s is None:
                motion_s = step * DT
            if contact.reached_exit and not route.moved:
                failure = "missed_platform_motion"
                break

        # UP trials brake immediately at physical recovery, including on short boxes.
        # DOWN/CHAIN must actively resume walking on the lower support.
        if (contact.down_recovered if down or chain else contact.up_recovered):
            if direction == "UP_MOTION":
                sequence = platform_sequence(case, cfg.speed, pos)
            elif direction == "UP":
                # This post-step pose is the exact physical recovery event.
                # The first zero command is consumed on the next control tick.
                recovery_yaw_deg = math.degrees(yaw)
                sequence = [("stop", cfg.post_s, STOP)]
            else:
                sequence = [("walk", cfg.post_s, forward)]
            motion = Movement(cfg, DT, sequence, pos, yaw)
        elif step >= deadline:
            if not down and not contact.up_recovered:
                failure = "timeout_up" if contact.up_started else "timeout_approach"
            else:
                failure = "timeout_down" if contact.down_started else "timeout_exit_approach"
            break

    row = dict(case, **contact.events())
    success = not failure
    unexpected = contact.off_platform and not (chain or down)
    stable = bool(motion and motion.done and all(s["supported"] for s in motion.segments)
                  and not (contact.fallen or contact.wrong_edge or unexpected))
    recovered = contact.down_recovered if chain or down else contact.up_recovered
    if chain:
        # Keep the physical event times, but only credit ordered milestones.
        row["reached_exit"] = bool(route and route.moved and contact.reached_exit)
        row["down_recovered"] = recovered = bool(row["reached_exit"] and contact.down_recovered)
    row.update(start_z=origin[2], entry_z=robot.entry_z, top_z=robot.top_z, exit_z=robot.exit_z,
               end_x=robot.position[0], end_y=robot.position[1], end_z=robot.position[2],
               end_yaw_deg=math.degrees(heading(robot)), steps=step, elapsed_s=step*DT,
               started=contact.down_started if down else contact.up_started, recovered=recovered,
               platform_motion=bool(route and route.moved), platform_motion_s=motion_s,
               stable=stable, unexpected_exit=unexpected, success=success, failure=failure,
               post_recovery_failure=recovered and not success, timeout=failure.startswith("timeout"))
    if motion is not None and motion.steps:
        row.update(motion.result())
    else:
        row.update(xy_error_mps=None, yaw_error_radps=None, displacement_m=None, path_length_m=None, heading_change_deg=None,
                   heading_travel_deg=None, segment_results=[])
    if direction == "UP" and case.get("suite") in ("c3", "sizes"):
        # A fall/exit can leave a partial Movement.result(). Keep its raw
        # telemetry but never count it as an observation at 1.2 seconds.
        full = motion is not None and motion.done
        row.update(recovery_yaw_deg=recovery_yaw_deg,
                   stop_yaw_deg=row["end_yaw_deg"] if full else None,
                   stop_signed_yaw_deg=row["heading_change_deg"] if full else None,
                   stop_displacement_m=row["displacement_m"] if full else None,
                   # Platforms face +X. Use the fixed +Y axis, not a rotating body frame.
                   stop_lateral_m=row["end_y"] - motion.origin[1] if full else None)
    return row
