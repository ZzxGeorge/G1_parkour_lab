"""Deterministic, single-policy 995D MuJoCo comparisons. No training or rendering."""

import json

import mujoco as mj
import numpy as np

from instinct_rl.composable_parkour.clock import SupportLimits
from instinct_rl.composable_parkour.transition_sampling import TransitionSettings
from .robot import DT


SIZES = ((3., 3.), (6., 2.5), (2.5, 6.), (10., 10.), (3., 1.8), (1.8, 3.))
_LIMITS = SupportLimits()
_TASK = TransitionSettings()


def flat_cases():
    """Match test duration across straight lines and both first-turn signs."""
    for vx in (.8, 1., 1.2):
        yield f"straight_{vx:g}", [(8., (vx, 0., 0.))]
    for vx in (1., 1.2):
        for label, sign in (("left", 1.), ("right", -1.)):
            yield f"{label}_first_{vx:g}", [(2., (vx, 0., wz)) for wz in (0., sign, -sign, 0.)]


class _Contacts:
    """Read terrain loads at 50 Hz without modifying contact parameters or robot state."""

    def __init__(self, robot):
        m = robot.model
        self.feet = [m.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.aux = [i for i in range(m.nbody) if "wrist" in m.body(i).name or "knee" in m.body(i).name]
        self.forces = np.zeros((m.nbody, 3))
        self.local = np.empty(6)
        self.jac = np.empty((3, m.nv))
        self.loaded = np.zeros(2, dtype=bool)
        self.double = self.walking = 0
        self.recovered_s = self.exit_s = None

    def measure(self, robot):
        m, d = robot.model, robot.data
        self.forces.fill(0.)
        top_load = np.zeros(2)
        load, slip = np.zeros(2), np.zeros(2)
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if a in (robot.ground, robot.box):
                terrain, body, sign = a, m.geom_bodyid[b], 1.
            elif b in (robot.ground, robot.box):
                terrain, body, sign = b, m.geom_bodyid[a], -1.
            else:
                continue
            mj.mj_contactForce(m, d, i, self.local)
            force = sign * (self.local[:3] @ c.frame.reshape(3, 3))
            self.forces[body] += force
            # Ignore wall contacts. Measure actual contact-point speed, including
            # foot rotation, instead of treating ankle translation as sole slip.
            if body in self.feet and sign * c.frame[2] > .7 and force[2] > 0.:
                foot = self.feet.index(body)
                mj.mj_jac(m, d, self.jac, None, c.pos, body)
                load[foot] += force[2]
                slip[foot] += force[2] * np.linalg.norm(self.jac[:2] @ d.qvel)
                if terrain == robot.box:
                    top_load[foot] += force[2]
        # Same pelvis/torso force threshold as Stage 3. The flat player's tilt
        # heuristic alone would misclassify normal climbs.
        fallen = np.linalg.norm(self.forces[[robot.pelvis, robot.torso]], axis=1).max() >= _TASK.body_contact_n
        if robot.spawn == "ground":
            self._ascent(robot, top_load, fallen)
        supported = load >= _LIMITS.min_foot_n
        return bool(fallen), (slip[supported] / load[supported]).tolist()

    def _ascent(self, robot, top_load, fallen):
        center = robot.data.geom_xpos[robot.box]
        half = robot.model.geom_size[robot.box]
        inside = (np.abs(robot.position[:2] - center[:2]) <= half[:2]).all()
        if self.recovered_s is not None:
            if not inside and self.exit_s is None:
                self.exit_s = round(robot.data.time, 6)
            return
        loaded = top_load >= _LIMITS.min_foot_n
        self.loaded |= loaded
        height = robot.position[2] - center[2] - half[2]
        stable = (inside and not fallen and height >= _LIMITS.min_height_m and robot.rotation[2, 2] > .8
                  and np.linalg.norm(self.forces[self.aux], axis=1).max() <= _LIMITS.max_aux_n
                  and top_load.sum() >= _LIMITS.min_total_n and loaded.any()
                  and abs(robot.data.qvel[robot.root_v + 2]) <= _LIMITS.max_vz_mps)
        self.walking = self.walking + 1 if stable else 0
        self.double = self.double + 1 if stable and loaded.all() else 0
        if self.double >= _LIMITS.steps or (self.walking >= round(_TASK.walking_support_s / DT) and self.loaded.all()):
            self.recovered_s = round(robot.data.time, 6)


def run_case(robot, policy, name, segments, warmup):
    robot.reset()
    contacts = _Contacts(robot)
    row = dict(name=name, spawn=robot.spawn, start_xyz=robot.position.tolist(),
               commands=[dict(seconds=s, command=list(cmd)) for s, cmd in segments])
    if robot.box is not None:
        row["platform_size_xy"] = (2 * robot.model.geom_size[robot.box, :2]).tolist()
        row["platform_center_xy"] = robot.model.geom_pos[robot.box, :2].tolist()
    errors, slip, tilt = [], [], []
    fallen = False
    schedule = [(round(warmup / DT), (0., 0., 0.))]
    schedule.extend((max(1, round(s / DT)), cmd) for s, cmd in segments)
    for segment, (steps, cmd) in enumerate(schedule):
        target = np.asarray(cmd, dtype=np.float32)
        for _ in range(steps):
            robot.step(policy(robot.observe(target)))
            fallen, sliding = contacts.measure(robot)
            if segment:
                v = robot.velocity()
                errors.append((np.linalg.norm(v[:2] - target[:2]), abs(v[2] - target[2])))
                tilt.append(np.degrees(np.arccos(np.clip(robot.data.xmat[robot.torso, 8], -1., 1.))))
                slip.extend(sliding)
            if fallen:
                break
        if fallen:
            break
    xy, yaw = np.mean(errors, axis=0).tolist() if errors else (None, None)
    row.update(fallen=fallen, fall_time_s=round(robot.data.time, 6) if fallen else None,
               command_steps=len(errors), mean_xy_error_mps=xy, mean_yaw_error_radps=yaw,
               mean_torso_tilt_deg=float(np.mean(tilt)) if tilt else None,
               max_torso_tilt_deg=float(max(tilt)) if tilt else None,
               support_foot_samples=len(slip), mean_sole_slip_mps=float(np.mean(slip)) if slip else None)
    if robot.spawn == "ground":
        row.update(ascent_recovered=contacts.recovered_s is not None, ascent_recovery_s=contacts.recovered_s,
                   exited_after_recovery=contacts.exit_s is not None, exit_after_recovery_s=contacts.exit_s)
    return row


def evaluate(args, path, policy, make_robot, command, seconds, warmup):
    results = []
    if args.suite == "flat":
        if args.command is not None or args.seconds is not None:
            raise ValueError("The flat suite has fixed commands and durations. Omit --command and --seconds.")
        args.spawn = "flat"
        robot = make_robot(args)
        cases = ((robot, name, segments) for name, segments in flat_cases())
    elif args.suite == "platforms":
        if args.spawn == "flat":
            raise ValueError("The platforms suite requires --spawn ground or platform.")
        target = command.tolist() if args.command is not None else [.8, 0., 0.]
        cases = ((make_robot(args, size=size), f"{size[0]:g}x{size[1]:g}", [(seconds, target)]) for size in SIZES)
    else:
        cases = [(make_robot(args), "single", [(seconds, command.tolist())])]
    for robot, name, segments in cases:
        row = run_case(robot, policy, name, segments, warmup)
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if args.output:
        report = dict(checkpoint=str(path), suite=args.suite or "single", friction=args.friction,
                      spawn_yaw_deg=args.spawn_yaw_deg, control_dt=DT, warmup_s=warmup, trials=results)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0
