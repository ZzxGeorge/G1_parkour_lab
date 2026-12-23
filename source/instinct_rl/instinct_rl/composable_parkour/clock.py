"""State-triggered local reference clocks for offline labels, never Actor inputs.

Each step observes one 50 Hz sample. A clock reads a relocated copy of the
source reference and never writes robot state, moves terrain or advances
through a fictitious connection between ascent and descent.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .reference import WINDOWS, relocate, sample_pose


@dataclass(frozen=True)
class SupportLimits:
    """Both feet on the selected surface, hands and knees unloaded, pelvis recovered."""

    min_foot_n: float = 30.
    min_total_n: float = 160.
    max_aux_n: float = 15.
    min_height_m: float = .68
    max_vz_mps: float = .35
    steps: int = 3


class SupportGate:
    """One consecutive-sample counter per surface. Zero forces from other surfaces."""

    def __init__(self, limits=SupportLimits()):
        self.limits = limits
        self.reset()

    def reset(self):
        self.streak = 0
        self.reason = "no_samples"

    def update(self, foot_fz, max_aux_force, height, vz):
        limit = self.limits
        left, right = foot_fz
        if not (left >= limit.min_foot_n and right >= limit.min_foot_n and left + right >= limit.min_total_n):
            self.reason = "feet_not_loaded"
        elif not max_aux_force <= limit.max_aux_n:
            self.reason = "knees_or_wrists_loaded"
        elif not (height >= limit.min_height_m and abs(vz) <= limit.max_vz_mps):
            self.reason = "pelvis_not_recovered"
        else:
            self.streak += 1
            ready = self.streak >= limit.steps
            self.reason = "supported" if ready else "support_not_sustained"
            return ready
        self.streak = 0
        return False


@dataclass(frozen=True)
class ClockState:
    """World pelvis and ankle-roll link origins (left then right), WXYZ and SI.

    foot_fz_top contains only vertical loads attributed to the platform top.
    max_aux_force is the largest contact magnitude among knees and wrists.
    """

    root_pos: np.ndarray
    root_quat: np.ndarray
    root_vel: np.ndarray
    foot_pos: np.ndarray
    foot_vel: np.ndarray
    foot_fz_top: tuple[float, float]
    max_aux_force: float


@dataclass(frozen=True)
class TriggerLimits:
    intent_mps: float = .10
    approach_m: tuple[float, float] = (.10, .95)
    entry_lateral_m: float = .35
    exit_m: float = .50
    pelvis_xyz_m: tuple[float, float, float] = (.15, .25, .12)
    attitude_rad: float = .55
    pelvis_speed_mps: float = .60
    foot_position_m: float = .20
    foot_speed_mps: float = .75


def _feet(ref):
    names = ("left_ankle_roll_link", "right_ankle_roll_link")
    return tuple(np.stack([values[k] for k in names], axis=1) for values in (ref.body_pos, ref.body_vel))


class ClimbClock:
    """Start by the entry, or directly on top for an independent descent.

    Pass prepare_frames to restrict the overlap to physically confirmed candidates.
    The initial offline search uses the whole overlap. Inspect phase, reason,
    source_s and starts after step(). Create a new clock on episode reset.
    """

    def __init__(self, motion, scene, *, start_on_top=False, prepare_frames=None, mirror=False,
                 triggers=TriggerLimits(), support=SupportLimits(), control_hz=50):
        self.scene = scene
        self.motion = motion
        self.mirror = mirror
        self.limits = triggers
        self.support = SupportGate(support)
        self.control_hz = control_hz
        self.fps = motion.fps
        self.tick = -1
        self.source_s = None
        self.starts = []
        self.reason = "reset"
        self.phase = "free" if start_on_top or scene.name == "down_only" else "approach"
        if self.phase == "approach":
            self.up = relocate(motion, scene, "up", mirror=mirror)
            # Only the approach before the first crossing may arm ascent.
            local = scene.entry.local(self.up.root_pos)
            self.approach = local[:np.flatnonzero(local[:, 0] >= 0)[0]]
        if scene.name != "up_only":
            self._bind_down()
            overlap = np.arange(WINDOWS["down"][0], WINDOWS["up"][1] + 1)
            self.candidates = overlap if prepare_frames is None else overlap[np.isin(overlap, list(prepare_frames))]

    def _bind_down(self):
        self.down = relocate(self.motion, self.scene, "down", mirror=self.mirror)
        self.foot_pos, self.foot_vel = _feet(self.down)

    def select_exit(self, side="straight", offset=0.):
        """Change only the target edge while walking on the platform. Lock it on descent."""
        if self.phase != "free" or self.scene.name == "up_only":
            raise ValueError("An exit can only be selected during free motion before descent.")
        self.scene = self.scene.with_exit(side, offset)
        self._bind_down()

    def _entry_frame(self, state, command):
        edge = self.scene.entry
        s, y, _ = edge.local(state.root_pos)
        lo, hi = self.limits.approach_m
        if not lo <= -s <= hi:
            self.reason = "outside_entry"
        elif command @ edge.forward[:2] <= self.limits.intent_mps:
            self.reason = "no_inward_intent"
        else:
            frame = int(np.argmin(abs(self.approach[:, 0] - s)))
            if abs(y - self.approach[frame, 1]) <= self.limits.entry_lateral_m:
                return frame
            self.reason = "outside_entry_lane"
        return None

    def exit_frame(self, state, command, supported, prepare_frames=None):
        """Match a target without starting its clock (e.g. for measured replay labels)."""
        edge, limit = self.scene.exit, self.limits
        ids = self.candidates
        if prepare_frames is not None:
            ids = ids[np.isin(ids, list(prepare_frames))]
        if not 0 <= -edge.local(state.root_pos)[0] <= limit.exit_m:
            self.reason = "outside_exit"
        elif np.asarray(command)[:2] @ edge.forward[:2] <= limit.intent_mps:
            self.reason = "no_outward_intent"
        elif not supported:
            self.reason = self.support.reason
        elif not ids.size:
            self.reason = "no_preparation_frames"
        else:
            # Normalize by physical tolerances. Root and feet are already in
            # the selected exit frame's world placement, including a side turn.
            xyz = (self.down.root_pos[ids] - state.root_pos) @ edge.basis
            dot = np.abs(self.down.root_quat[ids] @ state.root_quat)
            angle = 2. * np.arccos(np.minimum(dot, 1.))
            errors = {
                "pelvis_position": np.max(abs(xyz) / limit.pelvis_xyz_m, axis=1),
                "attitude": angle / limit.attitude_rad,
                "pelvis_velocity": np.linalg.norm(self.down.root_vel[ids] - state.root_vel, axis=1)
                                  / limit.pelvis_speed_mps,
                "foot_position": np.linalg.norm(self.foot_pos[ids] - state.foot_pos, axis=2).max(1)
                                 / limit.foot_position_m,
                "foot_velocity": np.linalg.norm(self.foot_vel[ids] - state.foot_vel, axis=2).max(1)
                                 / limit.foot_speed_mps,
            }
            matrix = np.stack(list(errors.values()), axis=1)
            feasible = (matrix <= 1.).all(axis=1)
            cost = (matrix ** 2).sum(axis=1)
            if feasible.any():
                self.reason = "matched"
                return int(ids[np.argmin(np.where(feasible, cost, np.inf))])
            self.reason = "incompatible_" + tuple(errors)[np.argmax(matrix[np.argmin(cost)])]
        return None

    def _start(self, part, frame):
        self.phase = part
        self.source_s = frame / self.fps
        self.reason = "start_" + part
        self.starts.append(dict(part=part, control_step=self.tick, wall_s=self.tick / self.control_hz,
                                source_frame=frame, source_s=self.source_s,
                                offset_s=self.source_s - self.tick / self.control_hz))

    def step(self, state, command_xy_w):
        """Consume one control tick and return its interpolated target, or None if tracking is off."""
        self.tick += 1
        command = np.asarray(command_xy_w)[:2]
        if self.phase == "approach":
            frame = self._entry_frame(state, command)
            if frame is None:
                return None
            self._start("up", frame)
        elif self.phase in ("up", "recover", "free"):
            supported = self.support.update(state.foot_fz_top, state.max_aux_force,
                                            state.root_pos[2] - self.scene.top, state.root_vel[2])
            if self.phase == "free":
                if self.scene.name == "up_only":
                    self.reason = "ascent_complete"
                    return None
                frame = self.exit_frame(state, command, supported)
                if frame is None:
                    return None
                self._start("down", frame)
            elif supported:
                self.phase, self.reason, self.source_s = "free", "released", None
                return None
            elif self.phase == "recover":
                self.reason = self.support.reason
                return None
        elif self.phase == "done":
            return None

        start = self.starts[-1]
        end_s = WINDOWS[self.phase][1] / self.fps
        # Use elapsed seconds, never round a control tick to an integer source frame.
        # Emit the inclusive endpoint once even when it falls between ticks.
        if self.tick != start["control_step"]:
            if self.source_s >= end_s:
                if self.phase == "up":
                    self.phase, self.reason = "recover", "up_ended_without_release"
                else:
                    self.phase, self.reason = "done", "down_reference_ended"
                self.source_s = None
                return None
            self.reason = "tracking"
            self.source_s = min(end_s, start["source_s"] + (self.tick - start["control_step"]) / self.control_hz)
        return sample_pose(self.up if self.phase == "up" else self.down, self.source_s)


def audit_clocks(motion, scenes):
    """Separate scripted fixtures, not a stitched rollout or empirical contact evidence."""
    up = ClimbClock(motion, scenes["up_only"])
    inward = up.scene.entry.forward[:2] * .5
    up_feet, up_vel = _feet(up.up)
    # Enter on an approach stride. Script foot loading only in the overlap.
    initial = 70
    for tick in range(200):
        t = initial / motion.fps + tick / up.control_hz
        fz = (140., 145.) if t >= WINDOWS["down"][0] / motion.fps else (0., 0.)
        state = ClockState(*(up.up.sample(v, t) for v in (
            up.up.root_pos, up.up.root_quat, up.up.root_vel, up_feet, up_vel)), fz, 0.)
        up.step(state, inward)
        if up.phase == "free":
            break
    if up.phase != "free":
        raise AssertionError("Scripted ascent failed to release")

    def waiting_state(clock, frame=255):
        return ClockState(clock.down.root_pos[frame], clock.down.root_quat[frame], np.zeros(3),
                          clock.foot_pos[frame], np.zeros((2, 3)), (140., 145.), 0.)

    trials = {}
    for key in ("down_only", "straight", "left", "right"):
        scene = scenes[key]
        runs = []
        for wait in (.5, 3.):
            clock = ClimbClock(motion, scene, start_on_top=(key != "down_only"))
            # Present the same stationary exit posture in each independent trial.
            state = waiting_state(clock)
            for _ in range(round(wait * clock.control_hz)):
                if clock.step(state, (0., 0.)) is not None:
                    raise AssertionError("Descent started during a stationary wait")
            target = clock.step(state, scene.exit.forward[:2] * .5)
            if target is None:
                raise AssertionError(clock.reason)
            runs.append({**clock.starts[0], "first_root_m": target["root_pos"].tolist()})
        if any(runs[0][k] != runs[1][k] for k in ("source_frame", "first_root_m")):
            raise AssertionError("Free time changed the initial descent sample")
        trials[key] = runs

    check = ClimbClock(motion, scenes["right"], start_on_top=True)
    state = waiting_state(check)
    out, along = check.scene.exit.basis[:2, :2].T * .5
    rejections = {}
    for label, cmd, obs in (
        ("stop", (0., 0.), state), ("along", along, state), ("retreat", -out, state),
        ("posture", out, replace(state, foot_pos=state.foot_pos + .3)),
        ("support", out, replace(state, foot_fz_top=(0., 285.))),
    ):
        if check.step(obs, cmd) is not None:
            raise AssertionError(f"Descent started on {label}")
        rejections[label] = check.reason
    return {
        "mode": "offline_scripted_loads", "control_hz": up.control_hz, "source_hz": motion.fps,
        "support_limits": asdict(up.support.limits), "triggers": asdict(up.limits),
        "up_start": up.starts[0], "scripted_release_step": up.tick,
        "descent_after_wait": trials, "rejected_on_right_exit": rejections,
    }
