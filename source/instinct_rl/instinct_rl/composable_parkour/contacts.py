"""Climb58 single-env diagnostics. Capture physics data online, label it offline."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .clock import ClimbClock, ClockState, SupportGate, SupportLimits
from .geometry import NEAR, PARTS, SIDES, SURFACES, event_rows, surface_gaps
from .reference import NPZ, WINDOWS, build_scenes, load_motion


# Keep both ankles first for SupportGate and ClockState. The robot and sensor
# do not necessarily report their bodies in the same order.
BODIES = tuple(f"{side}_{link}_link" for links in PARTS.values() for side in SIDES for link in links)


class ContactTrace:
    """Wrap the original termination call only during the opt-in single-env play.

    Isaac Lab calls it after scene.update and before auto-reset. At this point
    both the robot and sensor still belong to the episode that just finished.
    Copy each sample because CPU tensors may share buffers with the simulator.
    """

    def __init__(self, env, checkpoint, physics_hash):
        self.env = env
        self.compute = env.termination_manager.compute
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.robot_ids = [self.robot.body_names.index(b) for b in BODIES]
        self.sensor_ids = [self.sensor.body_names.index(b) for b in BODIES]
        self.reference = env.scene["motion_reference"]
        self.buffer, = self.reference.motion_buffers.values()
        self.info = dict(checkpoint=str(checkpoint), seed=env.cfg.seed, physics_hash=physics_hash,
                         bodies=BODIES, step_dt=env.step_dt, clip=NPZ.name)
        self.episode = 1
        self.samples = []

    def __call__(self):
        done = self.compute()
        env, robot = self.env, self.robot.data
        origin = env.scene.env_origins[0]
        step = int(env.episode_length_buf[0])
        start = float(self.buffer._motion_buffer_start_time_s[0])
        if step == 1:
            clip = Path(self.buffer.get_current_motion_identifiers()[0]).name
            if clip != NPZ.name or abs(start) > 1e-6:
                raise ValueError(f"Expected {NPZ.name} from frame zero, got {clip} at {start:g} s.")
        reason = ""
        if bool(done[0]):
            tm = env.termination_manager
            reason = ",".join(name for name in tm.active_terms if bool(tm.get_term(name)[0]))
        box = env.scene["vault_box"].data
        tensors = dict(
            root_pos=robot.root_link_pos_w[0] - origin, root_quat=robot.root_link_quat_w[0],
            root_vel=robot.root_link_lin_vel_w[0], foot_vel=robot.body_link_lin_vel_w[0, self.robot_ids[:2]],
            body_pos=robot.body_link_pos_w[0, self.robot_ids] - origin,
            body_quat=robot.body_link_quat_w[0, self.robot_ids],
            forces=self.sensor.data.net_forces_w[0, self.sensor_ids],
            box_pos=box.root_pos_w[0] - origin, box_quat=box.root_quat_w[0],
        )
        # The reference manager's clock is elapsed time since reset, unlike
        # the look-ahead targets in the policy observation.
        self.samples.append(dict(
            episode=self.episode, step=step, termination=reason, start_s=start,
            source_s=start + float(self.reference._timestamp[0]),
            valid=bool(self.reference.data.validity[0, self.reference.aiming_frame_idx[0]]),
            **{key: value.detach().cpu().numpy().copy() for key, value in tensors.items()},
        ))
        self.episode += int(bool(done[0]))
        return done

    def save(self, path):
        if not self.samples:
            raise RuntimeError("No physics steps captured.")
        with open(path, "xb") as f:
            np.savez_compressed(f, **self.info, **{k: [s[k] for s in self.samples] for k in self.samples[0]})


@dataclass(frozen=True)
class ContactLimits(SupportLimits):
    contact_n: float = 10.
    max_gap_m: float = .04


def infer_surface(force, gaps, limits):
    """Only net force is available. Do not assign a distant body to a face."""
    if force < limits.contact_n:
        return "none"
    face = min(gaps, key=gaps.get)
    return face if gaps[face] <= limits.max_gap_m else "unknown"


def _intervals(rows, flag):
    """Inclusive nearest source frames bounding each *control-step* run."""
    selected = np.asarray([r[flag] for r in rows], dtype=int)
    edges = np.diff(np.r_[0, selected, 0])
    return [[rows[a]["ref_frame"], rows[b - 1]["ref_frame"]]
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)]


def _overlap_probes(run):
    # 255 and 261 fall halfway between two 50 Hz measurements. Report both
    # neighbors rather than fabricating an interpolated contact force.
    times = np.array([r["source_frame_float"] for r in run])
    probes = {}
    for target in (254, 255, 261):
        after = int(np.searchsorted(times, target))
        if not 0 < after < len(run):
            continue
        probes[target] = [dict(
            step=r["step"], source_s=r["source_s"], ref_frame=r["ref_frame"],
            foot_fz_n=[float(r[f"{b}_fz_n"]) for b in BODIES[:2]],
            top_streak=r["top_streak"], preparation=r["preparation"],
        ) for r in run[after - 1:after + 1]]
    return probes


def _summarize(rows):
    episodes = []
    for episode in sorted({r["episode"] for r in rows}):
        run = [r for r in rows if r["episode"] == episode]
        episodes.append(run)
    reports = []
    for run in episodes:
        peak = max((r for r in run if 313 <= r["ref_frame"] <= 327),
                   key=lambda r: r["right_wrist_max_n"], default=None)
        reports.append(dict(
            episode=run[0]["episode"], last_frame=run[-1]["ref_frame"], start_s=run[0]["start_s"],
            release=_intervals(run, "release"), preparation=_intervals(run, "preparation"),
            overlap_probes=_overlap_probes(run),
            last_top_load=next((r["ref_frame"] for r in reversed(run) if r["top_load"]), None),
            first_ground_load=next((r["ref_frame"] for r in run if r["landing_load"]), None),
            recovery=_intervals(run, "recovered"),
            recovered_at_tail=bool(run[-1]["ref_frame"] >= WINDOWS["full"][1] - 1 and run[-1]["recovered"]),
            right_wrist_peak_313_327=None if peak is None else dict(
                frame=peak["ref_frame"], norm_n=peak["right_wrist_max_n"]),
        ))
    # Match the very same samples across repetitions, never pool forces
    # across episodes or fill in the 60 Hz frames a 50 Hz controller skips.
    consensus = []
    if len(episodes) == 3:
        for samples in zip(*episodes):
            frame = samples[0]["ref_frame"]
            aligned = all(s["ref_frame"] == frame for s in samples)
            consensus.append(dict(ref_frame=frame, **{
                name: aligned and all(s[name] for s in samples) for name in ("release", "preparation")
            }))
    release = _intervals(consensus, "release")
    prepare = [r["ref_frame"] for r in consensus if r["preparation"]]
    gaps = []
    if not release:
        gaps.append("retain full ascent through 270; PPO may need to stabilize and unload hands/knees")
    if not prepare:
        gaps.append("retain descent from 250; PPO may need to align feet and pelvis at exit")
    if len(episodes) != 3 or not all(r["recovered_at_tail"] for r in reports):
        gaps.append("recovery unconfirmed; retain landing tail, test post-landing stabilization with PPO")
    return dict(episodes=reports, earliest_release=release[0] if release else None,
                common_release=release, common_preparation=_intervals(consensus, "preparation"),
                prepare_frames=prepare, ppo_gaps=gaps)


def analyze(data, limits=ContactLimits()):
    """Pair each physical measurement with the corresponding nearest source frame."""
    motion = load_motion()
    scene = build_scenes(motion)["short"]
    if (tuple(data["bodies"]) != BODIES or str(data["clip"]) != NPZ.name
            or not np.allclose(data["box_pos"], scene.box_pos, atol=1e-4)
            or not np.allclose(abs(data["box_quat"] @ scene.box_quat), 1., atol=1e-4)):
        raise ValueError("Expected the original unmirrored clip_02 short box and Rev10 body order.")
    reference = event_rows(motion, scene)
    positions = {b: data["body_pos"][:, j] for j, b in enumerate(BODIES)}
    rotations = {b: data["body_quat"][:, j] for j, b in enumerate(BODIES)}
    gaps = surface_gaps(positions, rotations, scene)
    clock = ClimbClock(motion, scene, start_on_top=True)
    rows = []
    for i, time in enumerate(data["source_s"]):
        ep, step = int(data["episode"][i]), int(data["step"][i])
        if i == 0 or ep != int(data["episode"][i - 1]):
            top, ground = SupportGate(limits), SupportGate(limits)
            climbed = False
            landed = False
        elif (step != int(data["step"][i - 1]) + 1
              or abs(time - data["source_s"][i - 1] - data["step_dt"]) > 1e-4):
            raise ValueError("A missing physical sample breaks the support streak.")
        # The teacher pre-interpolates to 50 Hz: 6.02 s is valid, 6.04 s
        # is exhausted even though round(6.04 * 60) would give frame 362.
        if not data["valid"][i] or time > motion.end_time:
            continue
        frame = round(float(time) * motion.fps)
        p, v = data["root_pos"][i], data["root_vel"][i]
        force = data["forces"][i]
        norm = np.linalg.norm(force, axis=1)
        row = dict(
            episode=ep, step=step, start_s=float(data["start_s"][i]), source_s=float(time),
            source_frame_float=float(time) * motion.fps, x_m=p[0], y_m=p[1], z_m=p[2],
            vx_mps=v[0], vy_mps=v[1], vz_mps=v[2], height_above_top_m=p[2] - scene.top,
            speed_xy_mps=np.linalg.norm(v[:2]), exit_distance_m=-scene.exit.local(p)[0],
            **{f"ref_{k}": x for k, x in reference[frame].items()},
        )
        surfaces = []
        for j, body in enumerate(BODIES):
            face = infer_surface(norm[j], {s: gaps[body][s][i] for s in SURFACES}, limits)
            row[f"{body}_fz_n"] = force[j, 2]
            row[f"{body}_norm_n"] = norm[j]
            row[f"{body}_inferred_surface"] = face
            surfaces.append(face)
        row["right_wrist_max_n"] = float(max(n for n, b in zip(norm, BODIES) if b.startswith("right_wrist")))
        aux = float(norm[2:].max())
        foot_fz = np.maximum(force[:2, 2], 0.)
        on_top = foot_fz * (np.asarray(surfaces[:2]) == "top")
        on_ground = foot_fz * (np.asarray(surfaces[:2]) == "ground")
        supported = top.update(on_top, aux, p[2] - scene.top, v[2])
        top_load = bool(on_top.max() >= limits.min_foot_n)
        climbed |= top_load
        beyond = scene.exit.local(data["body_pos"][i, :2])[:, 0] > 0
        landing_load = climbed and bool(np.any(beyond & (on_ground >= limits.min_foot_n)))
        landed |= landing_load
        recovered = landed and ground.update(on_ground, aux, p[2], v[2])
        prep, reason = False, "outside_overlap"
        if WINDOWS["down"][0] <= frame <= WINDOWS["up"][1]:
            state = ClockState(p, data["root_quat"][i], v, data["body_pos"][i, :2],
                               data["foot_vel"][i], tuple(on_top), aux)
            # Probe posture under an outward intent; the original teacher
            # has no command input. This never changes its control.
            prep = supported and clock.exit_frame(state, .5 * scene.exit.forward[:2], True, [frame]) is not None
            reason = "compatible" if prep else (clock.reason if supported else top.reason)
        row.update(top_load=top_load, top_streak=top.streak, top_reason=top.reason,
                   release=supported and frame <= WINDOWS["up"][1], preparation=prep, preparation_reason=reason,
                   landing_load=landing_load, recovered=recovered, ground_streak=ground.streak,
                   ground_reason=ground.reason)
        rows.append(row)

    summary = _summarize(rows)
    summary.update(
        checkpoint=str(data["checkpoint"]), seed=int(data["seed"]), physics_hash=str(data["physics_hash"]),
        dt_s=float(data["step_dt"]), fps=float(motion.fps), limits=asdict(limits), pose_limits=asdict(clock.limits),
        end_reasons=[str(t) for t in data["termination"] if t],
        method="Measured world net forces. Faces inferred by nearest projected collision surface. "
               "Intervals are inclusive nearest source frames for consecutive control steps.",
        geometry_tolerance_m=NEAR, preparation_probe_mps=.5,
    )
    return rows, summary
