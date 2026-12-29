"""V3.3-C.1 deterministic command forks and physical commitment probes."""

import hashlib
import math

import numpy as np

from .generalization_motion import Movement, heading
from .height_skills import STOP


def command_plan(cfg, case):
    """One source for the recorded plan and the actual command scheduler."""
    c1 = case["suite"] == "c1"
    variant = case["variant"]
    down = case["direction"] == "DOWN"
    forward = (cfg.speed, 0., 0.)
    event = "up_recovered" if c1 else ("swing_after_start" if down else "hand_after_start")
    turn = variant.endswith(("left", "right"))
    duration, margin = cfg.post_s, None
    command = forward
    if turn:
        command = (0. if c1 else cfg.speed, 0., 1. if variant.endswith("left") else -1.)
        if c1:
            duration = 1.58
    elif variant in ("stop", "early_stop"):
        command = STOP
    if variant == "early_stop":
        event, duration, margin = "edge_margin", 1.5, .70 if down else .90
    elif variant.startswith("arc_"):
        event, margin = "edge_margin", .40
    return dict(approach=list(forward), event=event, command=list(command), post_s=duration, margin_m=margin)


def _state_hash(robot, contacts):
    """Compare the outgoing state before reading any next command. Never restore a partial snapshot."""
    import mujoco as mj

    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(robot.model, spec))
    mj.mj_getState(robot.model, robot.data, state, spec)
    digest = hashlib.sha256(state)
    for values in (robot.last_action, *robot.history, contacts.loaded):
        digest.update(values.tobytes())
    depth = getattr(robot, "depth_history", None)
    if depth is not None:
        digest.update(depth.tobytes())
    digest.update(repr((contacts.double, contacts.walking, contacts.flight, contacts.top_seen,
                        contacts.events())).encode())
    return digest.hexdigest()


def _tracker(robot, down):
    # Import the physics stack only when running an episode, not when generating plans.
    from .generalization_contacts import GeneralizationContacts
    from .height_eval import _LIMITS

    class CommandContacts(GeneralizationContacts):
        """Keep the ordinary latch semantics and also inspect contact on this exact tick."""

        def _forces(self, robot):
            sample = super()._forces(robot)
            top, load = sample[:2]
            feet = top[self.feet]
            self.source_load = feet if down else load - feet
            self.hand_now = bool(top[self.hands].max() >= _LIMITS.contact_n)
            # Withdrawal removes the forward-intent gate. Detect genuine contact
            # or outbound swing even if up_started/down_started remains false.
            if down:
                loaded = feet >= _LIMITS.min_foot_n
                toe_x, _ = self.edge.project(robot.data.geom_xpos[self.toes, :2])
                _, foot_y = self.edge.project(robot.data.xpos[self.feet, :2])
                swing = (toe_x.max(axis=1) > 0.) & ~loaded & loaded[::-1] & (abs(foot_y) <= self.edge.width/2)
                self.lower_now = bool((load - feet >= _LIMITS.min_foot_n).any())
                self.physical_now = bool(swing.any() or self.lower_now)
            else:
                self.physical_now = bool(top[self.aux].max() >= _LIMITS.contact_n or
                                         feet.max() >= _LIMITS.min_foot_n)
            return sample

    return CommandContacts(robot, down_only=down)


def _response_metrics(motion, positions, yaw, turn_target):
    xyz = np.asarray(positions)
    c, s = math.cos(yaw), math.sin(yaw)
    delta = xyz - xyz[0]
    x, y = delta[:, 0], delta[:, 1]
    lateral = c*y - s*x
    result = motion.result()
    error = None
    if turn_target and motion.done:
        error = abs(result["heading_change_deg"] - turn_target)
    result.update(forward_m=c*x[-1] + s*y[-1], net_lateral_m=lateral[-1],
                  max_lateral_m=np.abs(lateral).max(), max_vertical_m=np.abs(delta[:, 2]).max(),
                  braking_distance_m=np.hypot(x, y).max(), turn_error_deg=error,
                  turn_within_20=None if error is None else error <= 20.)
    return result


def run_command_trial(robot, policy, cfg, case, render=None):
    """Replay the same warm-up/approach on every branch. Events are *post*-step only."""
    from .robot import DT

    plan = command_plan(cfg, case)
    variant = case["variant"]
    c1, down = case["suite"] == "c1", case["direction"] == "DOWN"
    early, baseline = variant == "early_stop", variant == "baseline"
    robot.reset(spawn="platform" if down else "ground", start_xy=(case["start_x"], case["start_y"]),
                start_yaw=math.radians(case["start_yaw_deg"]))
    contact = _tracker(robot, down)
    warmup = round(cfg.warmup_s / DT)
    deadline = warmup + round((case["distance_m"] / cfg.speed +
                               (cfg.down_budget_s if down else cfg.up_budget_s)) / DT)
    row = dict(case, start_z=float(robot.position[2]), entry_z=robot.entry_z, top_z=robot.top_z, exit_z=robot.exit_z,
               early_step=None, early_hash=None, trigger_step=None, prefix_hash=None, trigger_command=None,
               command_step=None, physical_start_s=None, lower_contact_s=None, edge_cross_s=None, min_margin_m=None,
               turn_error_deg=None, turn_within_20=None)
    active = too_late = False
    failure = ""
    motion = None
    positions = []
    step = 0
    while True:
        target = STOP if step < warmup else plan["approach"]
        if active and not baseline:
            target = plan["command"]
            if row["command_step"] is None:
                row["command_step"] = step + 1
        cmd = np.asarray(target, dtype=np.float32)
        robot.step(policy(robot.observe(cmd)))
        step += 1
        contact.measure(robot, cmd)
        if render is not None:
            render(robot, cmd)
        pos, yaw = robot.position, heading(robot)
        recovered = contact.down_recovered if down else contact.up_recovered
        margin = contact.center[0] + (contact.half[0] if down else -contact.half[0]) - pos[0]
        if contact.physical_now and row["physical_start_s"] is None:
            row["physical_start_s"] = step * DT
        if down and contact.lower_now and row["lower_contact_s"] is None:
            row["lower_contact_s"] = step * DT
        if margin <= 0. and row["edge_cross_s"] is None:
            row["edge_cross_s"] = step * DT

        if contact.fallen:
            failure = "fall"
        elif contact.wrong_edge:
            failure = "wrong_edge"
        elif not down and contact.off_platform:
            failure = "unexpected_exit"
        elif not early and contact.jumped:
            failure = "excess_flight"
        elif not early and contact.crossed and not contact.controlled:
            failure = "uncontrolled_exit"

        if motion is not None:
            bearing = contact.bearing
            if early:
                source_z = robot.top_z if down else robot.entry_z
                bearing = contact._bearing(robot, contact.source_load, pos[2] - source_z)
            motion.record(pos[:2], yaw, robot.velocity(), bearing)
            positions.append(pos.copy())
        if not c1 and row["early_step"] is None and margin <= (.70 if down else .90):
            row.update(early_step=step, early_hash=_state_hash(robot, contact))
        # A no-contact ascent still gets a forward baseline. Its later post-
        # recovery contacts cannot retroactively create an intervention point.
        if motion is None and row["trigger_step"] is None:
            event = plan["event"]
            if event == "edge_margin":
                fired = margin <= plan["margin_m"]
            elif event == "up_recovered":
                fired = recovered
            elif down:
                fired = contact.down_started and contact.swing
            else:
                fired = contact.up_started and contact.hand_now
            if fired:
                row.update(trigger_step=step, prefix_hash=_state_hash(robot, contact), trigger_command=cmd.tolist())
                too_late = not c1 and (recovered or row["lower_contact_s"] is not None or
                                        (not early and step >= deadline) or
                                        (event == "edge_margin" and row["physical_start_s"] is not None))
                active = not (too_late or failure)

        # Include the trigger state and a possible final step beyond the edge.
        if active and (early or c1):
            space = (contact.half - abs(pos[:2] - contact.center)).min() if c1 else margin
            row["min_margin_m"] = min(space, row["min_margin_m"]) if row["min_margin_m"] is not None else space
        if failure:
            break
        if too_late and not baseline:
            failure = "too_late"
            break
        if motion is None and (active if early else recovered):
            if not (baseline or active):
                failure = "untriggered"
                break
            # The first sample in the response belongs to the next control tick.
            motion = Movement(cfg, DT, [(variant, plan["post_s"], plan["command"])], pos[:2], yaw)
            positions, origin_yaw = [pos.copy()], yaw
        if motion is not None:
            if motion.done:
                segment = motion.segments[0]
                if early and row["edge_cross_s"] is not None:
                    failure = "crossed_after_cancel"
                elif early and row["physical_start_s"] is not None:
                    failure = "started_after_cancel"
                elif not segment["supported"]:
                    failure = "post_support"
                elif not segment["passed"]:
                    failure = "response_" + variant
                break
        elif step >= deadline:
            failure = "timeout_down" if down else "timeout_up"
            break

    # A trigger on the last budgeted tick can have no following policy action.
    intervened = row["command_step"] is not None
    pre_failure = not (active or too_late) and failure in (
        "fall", "wrong_edge", "unexpected_exit", "excess_flight", "uncontrolled_exit")
    if motion is not None:
        turn_target = 90.*plan["command"][2] if c1 else 0.
        row.update(_response_metrics(motion, positions, origin_yaw, turn_target))
    row.update(contact.events())
    row.update(end_hash=_state_hash(robot, contact), end_x=pos[0], end_y=pos[1], end_z=pos[2],
               end_yaw_deg=math.degrees(yaw), steps=step, elapsed_s=step*DT,
               triggered=row["trigger_step"] is not None, intervened=intervened, too_late=too_late,
               pre_failure=pre_failure, untriggered=not (active or too_late or pre_failure),
               recovered=bool(recovered and (baseline or active) and not early),
               success=not failure, failure=failure, timeout=failure.startswith("timeout"))
    return row
