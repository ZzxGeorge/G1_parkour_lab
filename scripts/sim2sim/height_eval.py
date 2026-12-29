"""Deterministic, single-policy 995D MuJoCo comparisons. No training or rendering."""

import json

import mujoco as mj
import numpy as np

from instinct_rl.composable_parkour.contacts import ContactLimits
from instinct_rl.composable_parkour.transition_sampling import TransitionSettings
from .generalization_plan import NORMALS
from .robot import DT


SIZES = ((3., 3.), (6., 2.5), (2.5, 6.), (10., 10.), (3., 1.8), (1.8, 3.))
_LIMITS = ContactLimits()
_TASK = TransitionSettings()


class ExitEdge:
    """Positive x points out of the box. Local y runs along the selected face."""

    def __init__(self, robot, edge):
        axis = NORMALS[edge]
        self.normal = np.array(axis)
        self.tangent = np.array([-axis[1], axis[0]])
        center = robot.model.geom_pos[robot.box, :2]
        half = robot.model.geom_size[robot.box, :2]
        self.depth = 2. * (half @ np.abs(self.normal))
        self.width = 2. * (half @ np.abs(self.tangent))
        self.origin = center + .5 * self.depth * self.normal

    def project(self, xy):
        offset = xy - self.origin
        return offset @ self.normal, offset @ self.tangent


def flat_cases():
    """Match test duration across straight lines and both first-turn signs."""
    for vx in (.8, 1., 1.2):
        yield f"straight_{vx:g}", [(8., (vx, 0., 0.))]
    for vx in (1., 1.2):
        for label, sign in (("left", 1.), ("right", -1.)):
            yield f"{label}_first_{vx:g}", [(2., (vx, 0., wz)) for wz in (0., sign, -sign, 0.)]


class _Contacts:
    """Read terrain loads at 50 Hz without modifying contact parameters or robot state."""

    def __init__(self, robot, *, skills=False, exit_edge="+X"):
        m = robot.model
        self.feet = [m.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.aux = [i for i in range(m.nbody) if "wrist" in m.body(i).name or "knee" in m.body(i).name]
        self.forces = np.zeros((m.nbody, 3))
        self.local = np.empty(6)
        self.jac = np.empty((3, m.nv))
        self.exit_load = np.zeros(2)
        self.bearing = False
        self.exit_s = None
        self._reset_support()
        self.skills = skills
        if skills:
            self.edge = ExitEdge(robot, exit_edge)
            self.hands = [i for i in self.aux if "wrist" in m.body(i).name]
            self.right_knee = m.body("right_knee_link").id
            # The forward pair of collision spheres on each ankle are the toes.
            self.toes = [np.flatnonzero((m.geom_bodyid == foot) & (m.geom_contype > 0)
                                        & (m.geom_pos[:, 0] > 0.)) for foot in self.feet]
            self.hand_s = self.hand_to_knee_s = self.swing_s = self.land_s = None
            self.top_seen = self.crossed = self.controlled = self.jumped = False
            self.flight = 0
            self.exit_speed_mps = None

    def _reset_support(self):
        # Each destination must independently establish left/right loading.
        self.loaded = np.zeros(2, dtype=bool)
        self.double = self.walking = 0
        self.recovered_s = None

    def _forces(self, robot, *, measure_slip=False):
        m, d = robot.model, robot.data
        self.forces.fill(0.)
        self.exit_load.fill(0.)
        top_forces = np.zeros(m.nbody)
        load, slip = np.zeros(2), np.zeros(2)
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if a in robot.terrain_ids:
                terrain, body, sign = a, m.geom_bodyid[b], 1.
            elif b in robot.terrain_ids:
                terrain, body, sign = b, m.geom_bodyid[a], -1.
            else:
                continue
            mj.mj_contactForce(m, d, i, self.local)
            force = sign * (self.local[:3] @ c.frame.reshape(3, 3))
            self.forces[body] += force
            # Ignore wall contacts. Measure actual contact-point speed, including
            # foot rotation, instead of treating ankle translation as sole slip.
            if sign * c.frame[2] <= .7 or force[2] <= 0.:
                continue
            if terrain == robot.box:
                top_forces[body] += force[2]
            if body in self.feet:
                foot = self.feet.index(body)
                load[foot] += force[2]
                if terrain == robot.exit_ground:
                    self.exit_load[foot] += force[2]
                if measure_slip:
                    mj.mj_jac(m, d, self.jac, None, c.pos, body)
                    slip[foot] += force[2] * np.linalg.norm(self.jac[:2] @ d.qvel)
        # Same pelvis/torso force threshold as Stage 3. The flat player's tilt
        # heuristic alone would misclassify normal climbs.
        fallen = np.linalg.norm(self.forces[[robot.pelvis, robot.torso]], axis=1).max() >= _TASK.body_contact_n
        return top_forces, load, slip, bool(fallen)

    def measure(self, robot):
        top_forces, load, slip, fallen = self._forces(robot, measure_slip=True)
        d = robot.data
        top_load = top_forces[self.feet]
        if robot.spawn == "ground":
            if self.skills:
                if self.hand_s is None and top_forces[self.hands].max() >= _LIMITS.contact_n:
                    self.hand_s = round(d.time, 6)
                if (self.hand_s is not None and self.hand_to_knee_s is None
                        and top_forces[self.right_knee] >= _LIMITS.contact_n):
                    self.hand_to_knee_s = round(d.time, 6)
            self._ascent(robot, top_load, fallen)
        elif self.skills and robot.spawn == "platform" and self.recovered_s is None:
            self._descent(robot, top_load, self.exit_load, fallen, exit_z=robot.exit_z)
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
        height = robot.position[2] - center[2] - half[2]
        self._recovery(robot, top_load, height, inside and not fallen)

    def _descent(self, robot, top_load, ground_load, fallen, *, exit_z, active=True):
        """Project toe motion, lower foot loading and pelvis velocity into the same exit frame."""
        d = robot.data
        x, y = self.edge.project(robot.position[:2])
        foot_x, foot_y = self.edge.project(d.xpos[self.feet, :2])
        lane = np.abs(foot_y) <= self.edge.width * .5
        loaded = top_load >= _LIMITS.min_foot_n
        self.top_seen |= bool(loaded.any() and x <= 0.)
        if active and self.swing_s is None:
            toe_x = (d.geom_xpos[self.toes, :2] - self.edge.origin) @ self.edge.normal
            outward = (toe_x.max(axis=1) > 0.) & ~loaded & loaded[::-1] & lane
            if outward.any():
                self.swing_s = round(d.time, 6)
        lower = np.where(lane & (foot_x > 0.), ground_load, 0.)
        if active and self.top_seen and self.land_s is None and (lower >= _LIMITS.min_foot_n).any():
            self.land_s = round(d.time, 6)
        self.flight = self.flight + 1 if self.top_seen and not loaded.any() and self.land_s is None else 0
        self.jumped |= active and self.flight > round(_TASK.max_flight_s / DT)
        if self.top_seen and not self.crossed and x >= 0. and abs(y) <= self.edge.width * .5:
            self.crossed = True
            self.exit_speed_mps = float(d.qvel[robot.root_v:robot.root_v+2] @ self.edge.normal)
            self.controlled = bool(active and (self.swing_s is not None or loaded.any())
                                   and self.exit_speed_mps <= _TASK.max_exit_speed)
        self._recovery(robot, lower, robot.position[2] - exit_z, self.controlled and not self.jumped and not fallen)

    def _bearing(self, robot, load, height):
        return bool(height >= _LIMITS.min_height_m and robot.rotation[2, 2] > .8
                    and np.linalg.norm(self.forces[self.aux], axis=1).max() <= _LIMITS.max_aux_n
                    and load.sum() >= _LIMITS.min_total_n and load.max() >= _LIMITS.min_foot_n)

    def _recovery(self, robot, load, height, transfer):
        loaded = load >= _LIMITS.min_foot_n
        self.loaded |= loaded
        self.bearing = self._bearing(robot, load, height)
        stable = transfer and self.bearing and abs(robot.data.qvel[robot.root_v + 2]) <= _LIMITS.max_vz_mps
        self.walking = self.walking + 1 if stable else 0
        self.double = self.double + 1 if stable and loaded.all() else 0
        if self.recovered_s is None and (self.double >= _LIMITS.steps or
                                         (self.walking >= round(_TASK.walking_support_s / DT) and self.loaded.all())):
            self.recovered_s = round(robot.data.time, 6)


def run_case(robot, policy, name, segments, warmup, *, skill=None):
    if skill is None:
        robot.reset()
    else:
        skill.reset(robot)
    contacts = _Contacts(robot, skills=skill is not None)
    row = dict(name=name, spawn=robot.spawn, start_xyz=robot.position.tolist(),
               commands=[dict(seconds=s, command=list(cmd)) for s, cmd in segments])
    if robot.box is not None:
        row["platform_size_xy"] = (2 * robot.model.geom_size[robot.box, :2]).tolist()
        row["platform_center_xy"] = robot.model.geom_pos[robot.box, :2].tolist()
        row["platform_height_m"] = float(robot.top_z - robot.entry_z)
    errors, slip, tilt = [], [], []
    if skill is not None:
        row.update(commands=[], start_yaw_deg=float(np.degrees(skill.yaw)))
    fallen = False
    schedule = [(round(warmup / DT), (0., 0., 0.))]
    schedule.extend((max(1, round(s / DT)), cmd) for s, cmd in segments)
    for segment, (steps, cmd) in enumerate(schedule):
        target = np.asarray(cmd, dtype=np.float32)
        for _ in range(steps):
            if segment and skill is not None:
                cmd = skill.command(robot, contacts)
                if not row["commands"] or row["commands"][-1]["command"] != list(cmd):
                    row["commands"].append(dict(command=list(cmd), seconds=0.))
                row["commands"][-1]["seconds"] = round(row["commands"][-1]["seconds"] + DT, 6)
                target = np.asarray(cmd, dtype=np.float32)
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
    if skill is not None:
        row.update(response_metrics(errors, contacts.recovered_s, warmup), switch_s=skill.switch_s,
                   end_xyz=robot.position.tolist(), end_velocity=robot.velocity().tolist())
        if robot.spawn == "ground":
            row.update(hand_s=contacts.hand_s, right_knee_after_hand_s=contacts.hand_to_knee_s)
        else:
            row.update(swing_s=contacts.swing_s, landing_s=contacts.land_s, controlled=contacts.controlled,
                       jumped=contacts.jumped, descent_recovered=contacts.recovered_s is not None,
                       descent_recovery_s=contacts.recovered_s)
    return row


def response_metrics(errors, recovered_s, warmup):
    start = max(0, round((recovered_s - warmup) / DT)) if recovered_s is not None else len(errors)
    samples = errors[start:start + round(1. / DT)]
    xy, yaw = np.mean(samples, axis=0).tolist() if samples else (None, None)
    return dict(post_recovery_steps=len(samples), post_recovery_xy_error_mps=xy, post_recovery_yaw_error_radps=yaw)


def evaluate(args, path, policy, make_robot, command, seconds, warmup):
    results = []
    if args.suite == "flat":
        if args.command is not None or args.seconds is not None:
            raise ValueError("The flat suite has fixed commands and durations. Omit --command and --seconds.")
        args.spawn = "flat"
        robot = make_robot(args)
        cases = ((robot, name, segments, None) for name, segments in flat_cases())
    elif args.suite == "platforms":
        if args.spawn == "flat":
            raise ValueError("The platforms suite requires --spawn ground or platform.")
        target = command.tolist() if args.command is not None else [.8, 0., 0.]
        cases = ((make_robot(args, size=size), f"{size[0]:g}x{size[1]:g}", [(seconds, target)], None) for size in SIZES)
    elif args.suite == "skills":
        from .height_skills import skill_cases
        if args.spawn == "flat" or args.command is not None or args.spawn_yaw_deg != 0.:
            raise ValueError("Use --suite skills with --spawn ground or platform and omit --command and --spawn-yaw-deg.")
        robot = make_robot(args)
        cases = ((robot, case.name, [(seconds, case.approach)], case) for case in skill_cases())
    else:
        cases = [(make_robot(args), "single", [(seconds, command.tolist())], None)]
    for robot, name, segments, skill in cases:
        row = run_case(robot, policy, name, segments, warmup, skill=skill)
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if args.output:
        report = dict(checkpoint=str(path), suite=args.suite or "single", friction=args.friction,
                      spawn_yaw_deg=args.spawn_yaw_deg, control_dt=DT, warmup_s=warmup, trials=results)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0
