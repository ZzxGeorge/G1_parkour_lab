"""Per-link vertical offsets from clip_02's Stage 1B.1 geometric support events."""

import numpy as np

from .clock import SupportLimits
from .geometry import SIDES, event_rows
from .reference import UP, opposite, quat_rotate


def support_events(motion, short):
    """Find the contact boundaries once on the original 60 Hz clip, before relocation."""
    rows = event_rows(motion, short)
    events = {key: np.flatnonzero([r[key] for r in rows]) for key in rows[0]
              if key.endswith(("_top", "_ground")) and key.startswith(("left_", "right_"))}
    feet = [events[f"{s}_foot_top"] for s in SIDES]
    takeoff = min(f[-1] for f in feet)
    landing = next(r["frame"] for r in rows if r["frame"] > takeoff
                   and all(r[f"{s}_foot_ground"] for s in SIDES))
    limits = SupportLimits()
    recovered = next(r["frame"] for r in rows[landing:] if r["z_m"] >= limits.min_height_m
                     and abs(r["vz_mps"]) <= limits.max_vz_mps)
    bottom = landing + np.argmin(motion.root_pos[landing:recovered + 1, 2])
    first = min(a[0] for key, a in events.items() if key.endswith("_top") and a.size)
    return events, (first, max(f[0] for f in feet), takeoff, bottom), recovered


def height_offsets(support, frames, fps, links, mirror, inverse_root):
    """Return position/velocity changes per metre of terrain height, plus joint conflict.

    Evaluate smooth ramps directly at each cache timestamp. Wrist and knee contact
    labels are geometric candidates, so small holes within a support span are bridged.
    """
    events, (first, both, takeoff, bottom), recovered = support

    def ramp(start, end):
        u = np.clip((frames - start) / (end - start), 0., 1.)
        return u * u * (3. - 2. * u)

    # Pelvis and torso follow the transfer of load, including landing compression.
    rise = ramp(first, both)
    fall = 1. - ramp(takeoff, bottom)
    base = rise * fall
    by_link = {}
    for side in SIDES:
        top = events[f"{side}_foot_top"]
        ground = events[f"{side}_foot_ground"]
        lift = ground[ground < top[0]][-1]
        land = ground[ground > top[-1]][0]
        foot_fall = 1. - ramp(top[-1], land)
        by_link[f"{side}_ankle_roll_link"] = ramp(lift, top[0]) * foot_fall
        # The knee reaches the top before its own foot. On descent its free
        # trajectory interpolates the upper and lower endpoints of the leg.
        knee_touch = events[f"{side}_knee_top"][0]
        by_link[f"{side}_knee_link"] = ramp(lift, knee_touch) * (fall + foot_fall) / 2

        wrist_top = events[f"{side}_wrist_top"]
        # Allow a quarter second to reach the top. On the way down the trailing
        # hand can still be at the rim after the two feet have reached the floor.
        hand_up = ramp(wrist_top[0] - .25 * fps, wrist_top[0]) if wrist_top[0] < both else rise
        hand_down = 1. - ramp(wrist_top[-1], recovered) if wrist_top[-1] > takeoff else fall
        hand = hand_up * hand_down
        for axis in ("roll", "pitch", "yaw"):
            by_link[f"{side}_wrist_{axis}_link"] = hand
        by_link[f"{side}_elbow_link"] = (hand + base) / 2

    alpha = np.stack([by_link.get(opposite(k) if mirror else k, base) for k in links], axis=1)
    base_w = base[:, None] * UP
    link_w = alpha[..., None] * UP
    # Differentiate after changing frame to include rotation of the base axes.
    link_b = quat_rotate(inverse_root, link_w - base_w[:, None])
    seconds = frames / fps
    offsets = {}
    for key, values in (("base_pos_w", base_w), ("link_pos_w", link_w), ("link_pos_b", link_b)):
        offsets[key] = values
        offsets[key.replace("pos", "lin_vel")] = np.gradient(values, seconds, axis=0)
    mixed = np.ptp(np.column_stack((base, alpha)), axis=1)
    return offsets, mixed
