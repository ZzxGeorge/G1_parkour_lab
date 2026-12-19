"""Reproducible 50 Hz command sequences and trajectory metrics for both G1 teachers."""

import math

import numpy as np


DT = 0.02
STEADY = 50  # Skip one second for fixed-command tracking and support sampling.
CHANGE, RESUME, STEPS = 150, 250, 400  # Intervals [0, 3), [3, 5), [5, 8) seconds.
CONTACT_N = 10.0
HOLD = 10  # 0.2 s
STAND, WALK, SLOW = (0, 0, 0), (1, 0, 0), (0.15, 0, 0)
FIXED = {
    "stand": STAND, "slow": SLOW, "forward": WALK, "backward": (-0.5, 0, 0),
    "strafe_left": (0, 0.5, 0), "strafe_right": (0, -0.5, 0),
    "spin_left": (0, 0, 1), "spin_right": (0, 0, -1), "combined": (1, 0.5, 1),
}
CASES = {
    **{name: (cmd,) * 3 for name, cmd in FIXED.items()},
    "stop_restart": (WALK, STAND, WALK),
    "slowdown": (WALK, SLOW, SLOW),
    "turn_left_90": ((0.5, 0, 0), (0.5, 0, math.pi / 4), (0.5, 0, 0)),
    "turn_right_90": ((0.5, 0, 0), (0.5, 0, -math.pi / 4), (0.5, 0, 0)),
    "push": (WALK,) * 3,
}


def protocol(replicas, seed):
    """Return commands [step, environment, (vx, vy, wz)] and world-frame push Δv [replica, xy]."""
    if replicas < 1:
        raise ValueError("Need at least one replica per case")
    phases = np.asarray(list(CASES.values()), dtype=np.float32).transpose(1, 0, 2)
    commands = np.repeat(phases, [CHANGE, RESUME - CHANGE, STEPS - RESUME], axis=0)
    angle = np.random.default_rng(seed).uniform(-math.pi, math.pi, size=replicas)
    kicks = 0.5 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return np.repeat(commands, replicas, axis=1), kicks.astype(np.float32)


def case_slice(name, replicas):
    start = list(CASES).index(name) * replicas
    return slice(start, start + replicas)


def _mean(values):
    return float(np.mean(values)) if values.size else None


def _window(trace, error, valid, contact, window):
    mask = valid[window]
    err = error[window][mask]
    feet = contact[window][mask]
    delta_sq = trace["delta_sq"][window][mask]
    delta = float(np.sqrt(delta_sq.mean())) if delta_sq.size else None
    return {
        "valid_steps": int(mask.sum()),
        "vx_rmse": float(np.sqrt(np.mean(err[:, 0] ** 2))) if err.size else None,
        "vy_rmse": float(np.sqrt(np.mean(err[:, 1] ** 2))) if err.size else None,
        "vxy_rmse": float(np.sqrt(np.mean(np.sum(err[:, :2] ** 2, axis=-1)))) if err.size else None,
        "wz_rmse": float(np.sqrt(np.mean(err[:, 2] ** 2))) if err.size else None,
        "slip_mps": _mean(trace["foot_speed"][window][mask][feet]),
        "single_support_fraction": _mean(feet.sum(axis=-1) == 1),
        "double_support_fraction": _mean(feet.all(axis=-1)),
        "action_delta_rms": delta,
        "action_rate_rms_per_s": None if delta is None else delta / DT,
    }


def _settle(error, valid, start, end, eligible, tolerance):
    """Count the first complete hold, excluding runs that fail later in this window."""
    err = error[start:end]
    good = (np.linalg.norm(err[..., :2], axis=-1) <= tolerance) & (np.abs(err[..., 2]) <= 0.2)
    held = np.lib.stride_tricks.sliding_window_view(good, HOLD, axis=0).all(axis=-1)
    success = eligible & valid[end - 1] & held.any(axis=0)
    steps = held.argmax(axis=0) + HOLD
    metrics = {"success_rate": _mean(success), "time_s": _mean(steps[success] * DT)}
    return metrics, success, steps


def _transitions(name, trace, error, valid):
    pose = trace["pose"]
    if name == "stand":
        drift = np.linalg.norm(pose[-1, :, :2] - pose[STEADY - 1, :, :2], axis=-1)
        return {"steady_drift_m": _mean(drift[valid[-1]])}
    walking = trace["velocity"][CHANGE - 1, :, 0] >= 0.5
    if name == "stop_restart":
        stop, stopped, steps = _settle(error, valid, CHANGE, RESUME, walking, 0.1)
        path = np.linalg.norm(np.diff(pose[CHANGE - 1:RESUME, :, :2], axis=0), axis=-1).cumsum(axis=0)
        stop["braking_distance_m"] = _mean(path[steps[stopped] - 1, stopped])
        restart, _, _ = _settle(error, valid, RESUME, STEPS, stopped, 0.2)
        return {"stop": stop, "restart": restart}
    if name in ("push", "slowdown"):
        result, _, _ = _settle(error, valid, CHANGE, STEPS, walking, 0.2 if name == "push" else 0.1)
        return {"recovery" if name == "push" else "deceleration": result}
    if name.startswith("turn_"):
        target = 90 if name == "turn_left_90" else -90
        heading = np.unwrap(pose[CHANGE - 1:, :, 2], axis=0)
        degrees = np.degrees(heading - heading[0])
        return {
            "target_deg": target,
            "turn_end_mae_deg": _mean(np.abs(degrees[RESUME - CHANGE, valid[RESUME - 1]] - target)),
            "final_mae_deg": _mean(np.abs(degrees[-1, valid[-1]] - target)),
        }
    return {}


def summarize(name, trace, commands):
    """Post-step samples of one case. The wrapper auto-resets on done, so censor from that step."""
    valid = np.logical_and.accumulate(~(trace["done"] | trace["invalid"]), axis=0)
    active = np.vstack([np.ones_like(valid[0]), valid[:-1]])
    invalid = (active & trace["invalid"]).any(axis=0)
    falls = (active & trace["done"] & ~trace["timeout"]).any(axis=0)
    # The reward at termination belongs to the old episode. The returned state does not.
    returns = np.where(active, trace["reward"], 0).sum(axis=0)
    error = trace["velocity"] - commands
    contact = trace["force_z"] > CONTACT_N
    windows = {"full": slice(None)}
    if name in FIXED:
        windows["steady"] = slice(STEADY, None)
    else:
        windows.update(initial=slice(None, CHANGE), change=slice(CHANGE, RESUME), final=slice(RESUME, None))
    report = {
        "commands": CASES[name],
        "fall_rate": _mean(falls),
        "timeout_rate": _mean((active & trace["timeout"]).any(axis=0)),
        "nonfinite_rate": _mean(invalid),
        "completed": int(valid[-1].sum()),
        "task_return": _mean(returns[~invalid]),
        **{key: _window(trace, error, valid, contact, window) for key, window in windows.items()},
        **_transitions(name, trace, error, valid),
    }
    return report, valid


def walking_samples(states, trace, commands, valid):
    """Select post-step forward walking candidates. Never include a failed or reset trajectory."""
    support = (trace["force_z"] > CONTACT_N).astype(np.uint8) @ np.array([1, 2], dtype=np.uint8)
    error = trace["velocity"] - commands
    good = (
        (np.arange(STEPS)[:, None] >= STEADY) & valid[-1] & (support != 0)
        & (np.linalg.norm(error[..., :2], axis=-1) <= 0.2) & (np.abs(error[..., 2]) <= 0.2)
        & (states["gravity_z"] < -0.95)
    )
    step, replica = np.nonzero(good)
    return {
        "step": step + 1, "replica": replica, "support": support[good],
        "command": commands[good], "foot_fz_n": trace["force_z"][good],
        "foot_speed_mps": trace["foot_speed"][good],
        **{key: values[good] for key, values in states.items()},
    }
