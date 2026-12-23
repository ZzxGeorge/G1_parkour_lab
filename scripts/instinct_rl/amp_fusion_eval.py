"""Fixed G1 Play protocol and post-step, CPU-only metrics for AMP and Fusion.

Each decision controls [t, t+dt). Samples in the trace are from t+dt, including
the receipt of a done. The returned auto-reset pose is never a valid sample.
"""
import math
from dataclasses import dataclass

import numpy as np

FPS = 50
DT = 1 / FPS
CONTACT_N = 10.
HOLD = round(.3 * FPS)
SUPPORT = ("air", "left", "right", "double")
STOP = (0., 0., 0.)
DIRECTIONS = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}
PRIMARY = tuple(f"{d}_{s}" for d in ("backward", "left", "right") for s in (0.3, 0.5))
FORWARD_CHECKS = ("forward_0.5", "forward_1.0")
FOOT_SCREEN = {"min_turn_fraction": .70, "min_swing_s": .06, "min_peak_m": .02}
_SIGNALS = ("loaded_foot_spin", "moving_swing_clearance", "turn_flight", "spin_unclipped")


@dataclass(frozen=True)
class Screen:
    """Exploratory acceptance thresholds, independent of the physical measurement definitions."""

    min_along_fraction: float = .70
    max_along_fraction: float = 1.30
    max_abs_cross_mps: float = .10
    min_success_rate: float = .75

    def __post_init__(self):
        if not (0 < self.min_along_fraction <= 1 <= self.max_along_fraction < math.inf
                and 0 <= self.max_abs_cross_mps < math.inf and 0 <= self.min_success_rate <= 1):
            raise ValueError("Invalid speed or success threshold")


# Durations in seconds. Every case begins with the same two-second zero command.
CASES = {
    f"{d}_{s}": ((6, (s * x, s * y, 0.)),)
    for d, (x, y) in DIRECTIONS.items() for s in (.25, .3, .45, .5)
}
CASES.update({
    "forward_1.0": ((6, (1., 0., 0.)),),
    "forward_1.5": ((6, (1.5, 0., 0.)),),  # Separate high-speed diagnostic.
    "stand": ((6, STOP),),
    "turn_left": ((6, (0., 0., 1.)),),
    "turn_right": ((6, (0., 0., -1.)),),
    "forward_to_backward": ((4, (.8, 0., 0.)), (4, (-.4, 0., 0.))),
    "left_to_right": ((4, (0., .4, 0.)), (4, (0., -.4, 0.))),
    "right_to_left": ((4, (0., -.4, 0.)), (4, (0., .4, 0.))),
})
for side, sign in (("left", 1), ("right", -1)):
    CASES[f"back_turn90_{side}"] = (
        (3, (-.4, 0., 0.)), (2, (0., 0., sign * math.pi / 4)), (3, (0., sign * .3, 0.)),
    )
    CASES[f"brake_{side}"] = ((4, (.8, 0., 0.)), (2, STOP), (3, (0., sign * .3, 0.)), (2, STOP))


def segments(case):
    first = 0
    for seconds, cmd in ((2, STOP), *CASES[case]):
        end = first + seconds * FPS
        yield first, end, cmd
        first = end


def case_slice(case, replicas):
    i = list(CASES).index(case)
    return slice(i * replicas, (i + 1) * replicas)


def protocol(replicas):
    """Fixed-size batch, with zero padding after each scenario for the simulator only."""
    if replicas < 1:
        raise ValueError("replicas must be positive")
    lengths = np.array([list(segments(case))[-1][1] for case in CASES])
    cmds = np.zeros((max(lengths), len(CASES), 3), dtype=np.float32)
    for i, case in enumerate(CASES):
        for start, end, command in segments(case):
            cmds[start:end, i] = command
    return cmds.repeat(replicas, axis=1), lengths.repeat(replicas)


def _mean(x):
    return float(np.mean(x)) if x.size else None


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else None


def _distribution(x):
    if not x.size:
        return {"n": 0, "mean": None, "p10": None, "median": None, "p90": None}
    q = np.quantile(x, [.1, .5, .9])
    return {"n": int(x.size), "mean": _mean(x), "p10": float(q[0]), "median": float(q[1]), "p90": float(q[2])}


def _moving_average(x):
    total = np.concatenate((np.zeros_like(x[:1]), np.cumsum(x, axis=0, dtype=np.float64)))
    return (total[HOLD:] - total[:-HOLD]) / HOLD


def _latency(condition, valid):
    # The first completed 0.30 s window ends at sample 15, not sample 1 or 14.
    good = condition & valid[HOLD - 1:]
    hit = good.any(axis=0)
    return hit, good.argmax(axis=0) + HOLD


def contact_history(force_z):
    """Two consecutive confirmations to change contact, using no future samples."""
    raw = force_z > CONTACT_N
    state = raw.copy()
    for t in range(1, len(state)):
        state[t] = np.where(raw[t] == raw[t - 1], raw[t], state[t - 1])
    landing = np.zeros_like(state)
    landing[1:] = state[1:] & ~state[:-1]
    return state, landing


def _contact_stats(trace, mask, contact, touches, start, end):
    support = contact[start:end][mask]
    speed = trace["foot_speed"][start:end][mask]
    contact_count = support.sum(axis=-1)
    contact_points = int(touches.any(axis=-1).sum())
    sync = int(touches.all(axis=-1).sum())
    return {
        "slip_mps": _mean(speed[support]),
        "slip_left_mps": _mean(speed[:, 0][support[:, 0]]),
        "slip_right_mps": _mean(speed[:, 1][support[:, 1]]),
        "single_support_fraction": _mean(contact_count == 1),
        "double_support_fraction": _mean(contact_count == 2),
        "air_fraction": _mean(contact_count == 0),
        "raw_air_fraction": _mean((trace["force_z"][start:end][mask] <= CONTACT_N).all(axis=-1)),
        "synchronous_landings": sync,
        "landing_events": contact_points,
        "synchronous_landing_fraction": sync / contact_points if contact_points else None,
    }


def _natural(trace, valid, contact, landing, start, end, cmd):
    mask = valid[start:end]
    touches = landing[start:end] & mask[:, :, None]
    sync = touches.all(axis=-1)
    # Consecutive opposite-foot landings within a replica. Simultaneous
    # touchdowns are counted separately and cannot create zero-time steps.
    replica, t = np.nonzero(touches.any(axis=-1).T)
    foot = touches[t, replica].argmax(axis=-1)
    paired = (np.diff(replica) == 0) & (np.diff(foot) != 0)
    both = sync[t, replica]
    paired &= ~(both[1:] | both[:-1])
    positions = trace["foot_xy"][start:end][t, replica, foot]
    displacement = np.diff(positions, axis=0)[paired]
    cadence = FPS / np.diff(t)[paired]
    linear = math.hypot(*cmd[:2])
    # Along-command step length at the previous touchdown's heading. Keep
    # planar separation too, since a stationary wide stance can appear large.
    step_length = np.array([])
    if linear:
        heading = trace["pose"][start:end][t[:-1][paired], replica[:-1][paired], 2]
        step_length = _projection(displacement, heading, np.array(cmd[:2]) / linear)
    mode = ("run" if linear >= 1.5 else "walk" if linear > 0 else "turn" if cmd[2] else "stand")
    return {
        "command_mode": mode,
        **_contact_stats(trace, mask, contact, touches, start, end),
        "cadence_hz": _distribution(cadence),
        "step_length_m": _distribution(step_length),
        "opposite_foot_touchdown_distance_m": _distribution(np.linalg.norm(displacement, axis=-1)),
        "torso_angular_speed_rms_rad_s": _rms(np.linalg.norm(trace["torso_omega"][start:end][mask], axis=-1)),
        "wrist_joint_speed_rms_rad_s": _rms(trace["wrist_dq"][start:end][mask]),
        "action_delta_rms": _rms(trace["action_delta"][start:end][mask]),
    }


def _landing_peaks(contact, landing, valid, site_z, blocks):
    """A peak belongs to its touchdown. Do not borrow a lift from a previous command."""
    t = np.arange(len(contact))
    last = np.maximum.accumulate(np.where(contact, t[:, None, None], -1), axis=0)
    peaks = np.zeros_like(site_z)
    for start, end, _ in blocks:
        # Only loop over confirmed touchdowns on the CPU, never individual time steps.
        for offset, n, foot in zip(*np.nonzero(landing[start:end] & valid[start:end, :, None])):
            touchdown = start + offset
            lift = last[touchdown - 1, n, foot] + 1
            if lift == 0 or lift < start or (touchdown - lift) * DT < FOOT_SCREEN["min_swing_s"]:
                continue
            other = 1 - foot
            if not contact[lift:touchdown, n, other].all():
                continue  # Reject interrupted support and simultaneous landings.
            z = site_z[lift:touchdown, n]
            peak = (z[:, foot] - z[:, other]).max()
            if peak >= FOOT_SCREEN["min_peak_m"] - np.finfo(np.float32).eps:
                peaks[touchdown, n, foot] = peak
    return peaks


def _step_stats(peaks, touches):
    events = peaks > 0
    # Pair consecutive effective landings within a replica, breaking at synchronous contacts.
    sync = touches.all(axis=-1)
    replica, t = np.nonzero((events.any(axis=-1) | sync).T)
    foot = events[t, replica].argmax(axis=-1)
    both = sync[t, replica]
    pairs = (np.diff(replica) == 0) & ~(both[1:] | both[:-1])
    return {
        "effective_landings_left": int(events[..., 0].sum()),
        "effective_landings_right": int(events[..., 1].sum()),
        "both_feet_landed_replicas": int(events.any(axis=0).all(axis=1).sum()),
        "alternation_fraction": _mean((np.diff(foot) != 0)[pairs]),
        "peak_height_median_m": float(np.median(peaks[events])) if events.any() else None,
    }


def _reward_stats(trace, start, end, mask):
    """Unweighted rates from the training functions, conditional on valid samples only."""
    if "valid_swing" not in trace or not all(k in trace for k in _SIGNALS):
        return None
    swing = trace["valid_swing"][start:end][mask]
    result = {
        "valid_swing_fraction": _mean(swing.any(axis=-1)),
        "valid_swing_left_s": float(swing[:, 0].sum() * DT),
        "valid_swing_right_s": float(swing[:, 1].sum() * DT),
    }
    for name in _SIGNALS:
        v = trace[name][start:end][mask]
        result[name] = {"mean": _mean(v), "positive_fraction": _mean(v > 0),
                        "max": float(v.max()) if v.size else None}
    return result


def _foot_window(trace, valid, contact, landing, peaks, start, end, cmd, before, falls, invalid):
    """Measure [start, end) on the existing post-step trace. The pose at start-1 is t=0."""
    mask = valid[start:end]
    touches = landing[start:end] & mask[..., None]
    loaded = contact[start:end] & mask[..., None]
    spin = np.abs(trace["foot_omega_z"][start:end])
    velocity = trace["velocity"][start:end][mask].astype(float)
    pos = trace["pose"][start:end]
    heading = np.unwrap(np.vstack((before[:, 2], pos[..., 2])).astype(float), axis=0)
    yaw = heading[-1] - heading[0]
    drift = np.linalg.norm(pos[-1, :, :2] - before[:, :2], axis=-1)
    linear = math.hypot(*cmd[:2])
    report = {
        **_contact_stats(trace, mask, contact, touches, start, end),
        **_step_stats(peaks[start:end], touches),
        "valid_steps": int(mask.sum()),
        "completed": int(mask[-1].sum()),
        "fall_rate": _mean(falls[:end].any(axis=0)),
        "invalid_rate": _mean(invalid[:end].any(axis=0)),
        "mean_wz_rad_s": _mean(velocity[:, 2]),
        "mean_vy_mps": _mean(velocity[:, 1]),
        "signed_wz_rad_s": _mean(velocity[:, 2] * np.sign(cmd[2])) if cmd[2] else None,
        "signed_speed_mps": _mean(velocity[:, :2] @ (np.array(cmd[:2]) / linear)) if linear else None,
        "wz_rmse": _rms(velocity[:, 2] - cmd[2]),
        "heading_change_rad": _mean(yaw[mask[-1]]),
        "planar_drift_m": _mean(drift[mask[-1]]),
        "turn_successes": None, "turn_failures": None, "spin_per_rad": None,
        "reward_signals": _reward_stats(trace, start, end, mask),
    }
    for suffix, feet in (("", slice(None)), ("_left", 0), ("_right", 1)):
        values = spin[..., feet][loaded[..., feet]]
        report[f"contact_spin{suffix}_mean_rad_s"] = _mean(values)
        report[f"contact_spin{suffix}_p90_rad_s"] = float(np.quantile(values, .90)) if values.size else None

    if cmd[2]:
        # A stop, a wrong-direction turn or an incomplete episode is a failure.
        # Integrate both contacts over exactly the interval used in the denominator.
        target = abs(cmd[2]) * (end - start) * DT
        minimum = FOOT_SCREEN["min_turn_fraction"] * target
        eps = 8 * np.finfo(np.float32).eps
        success = valid[-1] & (np.sign(cmd[2]) * yaw >= minimum - eps)
        rubbed = (spin * loaded).sum(axis=(0, 2), dtype=float) * DT
        report.update(
            turn_successes=int(success.sum()), turn_failures=int((~success).sum()),
            turn_incomplete=int((~valid[-1]).sum()),
            spin_per_rad=_mean(rubbed[success] / np.abs(yaw[success])),
        )
    return report


def _tracking(velocity, valid, command):
    error = velocity[valid] - command
    return {
        "valid_steps": int(valid.sum()),
        "vx_rmse": _rms(error[:, 0]), "vy_rmse": _rms(error[:, 1]),
        "vxy_rmse": _rms(np.linalg.norm(error[:, :2], axis=-1)), "wz_rmse": _rms(error[:, 2]),
    }


def _projection(xy, yaw, unit):
    """World displacement projected on the direction frozen at command onset."""
    c, s = np.cos(yaw), np.sin(yaw)
    return xy[..., 0] * (c * unit[0] - s * unit[1]) + xy[..., 1] * (s * unit[0] + c * unit[1])


def _translation(velocity, delta, heading, valid, unit, speed, previous, support, screen):
    parallel = velocity[:, :, :2] @ unit
    orthogonal = velocity[:, :, :2] @ np.array([-unit[1], unit[0]])
    world = _projection(delta, heading, unit)
    started, step = _latency(_moving_average(parallel) >= .5 * speed, valid)
    along = parallel[FPS:].mean(axis=0)
    cross = orthogonal[FPS:].mean(axis=0)
    complete = valid[-1]
    # Command and measured velocities arrive in float32. Include boundary values.
    eps = np.finfo(np.float32).eps
    success = (complete & (along >= screen.min_along_fraction * speed - eps)
               & (along <= screen.max_along_fraction * speed + eps)
               & (np.abs(cross) <= screen.max_abs_cross_mps + eps))
    first = valid[FPS - 1]
    signed_distance = parallel[:FPS].sum(axis=0) * DT
    report = {
        "start_latency_s": _distribution(step[started] * DT),
        "start_failures": int((~started).sum()),
        "first_s_along_m": _mean(signed_distance[first]),
        "first_s_world_along_m": _mean(world[FPS - 1, first]),
        "steady_signed_mps": _mean(along[complete]),
        "steady_abs_cross_mps": _mean(np.abs(cross[complete])),
        "steady_cross_drift_m": _mean(np.abs(cross[complete]) * (len(velocity) - FPS) * DT),
        "world_along_m": _mean(world[-1, complete]),
        "successes": int(success.sum()), "success_rate": _mean(success),
    }
    if np.dot(previous[:2], unit) < 0:
        # Issued only to surviving replicas. The main denominator always includes
        # every replica, including those lost before the direction switch.
        groups = {}
        for i, name in enumerate(SUPPORT):
            group = support == i
            groups[name] = {
                "n": int(group.sum()), "success_rate": _mean(success[group]),
                "first_s_along_m": _mean(signed_distance[group & first]),
                "steady_signed_mps": _mean(along[group & complete]),
                "latency_s": _mean(step[group & started] * DT),
            }
        report["pre_switch_support"] = groups
    return report, success


def _brake(velocity, delta, heading, valid, previous, was_moving):
    previous_unit = np.array(previous[:2]) / math.hypot(*previous[:2])
    projected = _projection(delta, heading, previous_unit)
    overshoot = np.where(valid, projected, 0.).max(axis=0).clip(min=0.)
    slow = np.linalg.norm(_moving_average(velocity[..., :2]), axis=-1) < .10
    slow &= _moving_average(np.abs(velocity[..., 2])) < .20
    hit, steps = _latency(slow, valid)
    # A policy which never walked cannot pass the braking task by standing still.
    stopped = hit & was_moving & valid[-1]
    pose_stopped = delta[steps[stopped] - 1, stopped]
    drift = delta[-1, stopped] - pose_stopped
    path = np.linalg.norm(np.diff(delta, axis=0, prepend=np.zeros_like(delta[:1])), axis=-1).cumsum(axis=0)
    return {
        "moving_at_entry": int(was_moving.sum()), "settled": int(stopped.sum()),
        "failures": int((~stopped).sum()), "success_rate": _mean(stopped),
        "overshoot_m": _distribution(overshoot[valid[0]]),
        "settle_time_s": _distribution(steps[stopped] * DT),
        "distance_until_settled_m": _mean(path[steps[stopped] - 1, stopped]),
        "post_stop_drift_m": _mean(np.linalg.norm(drift, axis=-1)),
    }, stopped


def summarize(case, trace, initial_pose, screen=Screen()):
    """Summarize one unpadded scenario. Never drop failed replicas from success rates."""
    blocks = list(segments(case))
    steps = blocks[-1][1]
    if trace["done"].shape[0] != steps:
        raise ValueError(f"Expected {steps} steps for {case}")
    done, timeout = trace["done"], trace["timeout"]
    for key in ("foot_omega_z", "site_z", "valid_swing", *_SIGNALS):
        expected = done.shape if key in _SIGNALS else (*done.shape, 2)
        if key in trace and trace[key].shape != expected:
            raise ValueError(f"Expected {key} shape {expected}")
    finite = np.ones_like(done, dtype=bool)
    for value in trace.values():
        finite &= np.isfinite(value).reshape(*done.shape, -1).all(axis=-1)
    invalid = trace["invalid"] | ~finite
    invalid[0] |= ~np.isfinite(initial_pose).all(axis=-1)
    valid = np.logical_and.accumulate(~(done | timeout | invalid), axis=0)
    active = np.vstack([np.ones_like(valid[0]), valid[:-1]])
    # Strip invalid and post-reset rows before computing differences and windows.
    trace = {k: np.where(valid.reshape(*valid.shape, *([1] * (v.ndim - 2))), v, 0) for k, v in trace.items()}
    contact, landing = contact_history(trace["force_z"])
    peaks = None
    if "foot_omega_z" in trace and "site_z" in trace:
        peaks = _landing_peaks(contact, landing, valid, trace["site_z"], blocks)
        falls, invalid_events = active & done & ~timeout, active & invalid
    support = contact[..., 0].astype(int) + 2 * contact[..., 1]
    support[~valid] = -1
    completed = valid[-1]
    report = {
        "replicas": len(completed), "completed": int(completed.sum()),
        "warmup_failures": int((~valid[blocks[0][1] - 1]).sum()),
        "fall_rate": _mean((active & done & ~timeout).any(axis=0)),
        "timeout_rate": _mean((active & timeout).any(axis=0)),
        "invalid_replicas": int((active & invalid).any(axis=0).sum()),
        "valid_steps": int(valid.sum()), "valid_steps_per_replica": valid.sum(axis=0).tolist(),
        "segments": [],
    }
    previous = STOP
    was_moving = np.zeros_like(completed)
    passed = completed.copy()
    has_translation = False
    for start, end, cmd in blocks:
        velocity = trace["velocity"][start:end].astype(np.float64)
        mask = valid[start:end]
        pos = trace["pose"][start:end]
        before = trace["pose"][start - 1] if start else initial_pose
        delta = pos[..., :2] - before[:, :2]
        headings = np.unwrap(np.vstack((before[:, 2], pos[..., 2])), axis=0)
        yaw = headings[-1] - headings[0]
        linear = math.hypot(*cmd[:2])
        segment = {
            "start_s": start * DT, "end_s": end * DT, "command": cmd,
            "completed": int(mask[-1].sum()),
            "first_second": _tracking(velocity[:FPS], mask[:FPS], cmd),
            "steady": _tracking(velocity[FPS:], mask[FPS:], cmd),
            "naturalness": _natural(trace, valid, contact, landing, start, end, cmd),
            "heading_change_rad": _mean(yaw[mask[-1]]),
            "heading_mae_rad": _mean(np.abs(yaw[mask[-1]] - cmd[2] * (end - start) * DT)),
            "foot_diagnostics": None,
        }
        if peaks is not None:
            segment["foot_diagnostics"] = {
                name: _foot_window(trace, valid, contact, landing, peaks, first, last, cmd,
                                   trace["pose"][first - 1] if first else initial_pose, falls, invalid_events)
                for name, first, last in (("all", start, end), ("first_second", start, start + FPS),
                                          ("steady", start + FPS, end))
            }
        if linear:
            has_translation = True
            unit = np.array(cmd[:2]) / linear
            motion, success = _translation(velocity, delta, headings[0], mask, unit, linear, previous,
                                           support[start - 1], screen)
            segment.update(motion)
            passed &= success
            was_moving = mask[-1] & ((velocity[-HOLD:, :, :2] @ unit).mean(axis=0) >= .5 * linear)
        else:
            segment["planar_drift_m"] = _mean(np.linalg.norm(delta[-1, mask[-1]], axis=-1))
            if math.hypot(*previous[:2]) > 0 and cmd == STOP:
                segment["brake"], stopped = _brake(velocity, delta, headings[0], mask, previous, was_moving)
                passed &= stopped
        report["segments"].append(segment)
        previous = cmd
    if has_translation:
        report.update(successes=int(passed.sum()), success_rate=_mean(passed))
    return report, valid
