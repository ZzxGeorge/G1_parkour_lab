"""Plan determinism, continuous command execution, and persistent replay contracts."""

from collections import Counter
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim import eval_generalization as ev
from scripts.sim2sim.generalization_motion import Movement, Waypoints, platform_sequence
from scripts.sim2sim.generalization_plan import H0, NORMALS, Protocol, make_plan


class PlanTests(unittest.TestCase):
    def test_full_sweeps_and_paired_initial_conditions(self):
        full = make_plan(Protocol())
        self.assertEqual(Counter(c["experiment"] for c in full),
                         {1: 360, 2: 400, 3: 640, 4: 520, 5: 60, 6: 240, 7: 980})
        pairs = [c for c in full if c["experiment"] == 7]
        self.assertEqual(pairs, make_plan(Protocol(experiments=(7,))))
        self.assertEqual(len({(c["h_up"], c["h_down"]) for c in pairs}), 49)
        self.assertEqual(len({c["start_x"] for c in pairs}), 20)
        self.assertEqual(len({c["trial_id"] for c in full}), len(full))
        self.assertNotEqual(pairs[0], make_plan(Protocol(experiments=(7,), seed=43))[0])
        for c in full:
            down = c["direction"] == "DOWN"
            if down:
                self.assertLessEqual(abs(c["start_x"]), .5*c["length"] - .27)
                self.assertLessEqual(abs(c["start_y"]), .5*c["width"] - .27)
            if c["experiment"] == 4:
                self.assertEqual(c["angle_deg"], c["start_yaw_deg"])
                dx = (.5 if down else -.5)*c["length"] - c["start_x"]
                self.assertAlmostEqual(c["start_y"] + dx*math.tan(math.radians(c["angle_deg"])), c["lateral_m"])

    def test_stationary_and_wrong_way_do_not_pass_motion(self):
        for velocity in (np.zeros(3), np.array([-.8, 0., 0.])):
            motion = Movement(Protocol(), .02, [("fwd", 1., (.8, 0., 0.))], np.zeros(2), 0.)
            for tick in range(50):
                motion.record((tick+1)*.02*velocity[:2], 0., velocity, True)
            self.assertFalse(motion.segments[0]["passed"])
        case = dict(length=3., width=3.)
        for size in (3., 6., 10.):
            case.update(length=size, width=size)
            xy, yaw = np.array([.6-size/2, 0.]), 0.
            sequence = platform_sequence(case, .8, xy)
            motion = Movement(Protocol(), .02, sequence, xy, yaw)
            while not motion.done:
                v = motion.command
                c, s = math.cos(yaw), math.sin(yaw)
                xy += .02 * (np.array([[c, -s], [s, c]]) @ v[:2])
                yaw += .02*v[2]
                motion.record(xy, yaw, v, True)
                self.assertTrue((np.abs(xy) < size/2).all())
            self.assertTrue(all(seg["passed"] for seg in motion.segments))
            self.assertGreater(motion.result()["path_length_m"], motion.result()["displacement_m"])

    def test_waypoints_reach_each_requested_exit(self):
        for case in make_plan(Protocol(experiments=(6,), trials=1)):
            with self.subTest(condition=case["condition"]):
                xy, yaw = np.array([.60-case["length"]/2, -.12]), .15
                route = Waypoints(case, Protocol(), xy)
                for _ in range(2000):
                    vx, _, wz = route.command(xy, yaw)
                    xy += .02*vx*np.array([math.cos(yaw), math.sin(yaw)])
                    yaw += .02*wz
                    route.record(xy, yaw, True)
                    if np.max(np.abs(xy)) >= case["length"]/2:
                        break
                self.assertTrue(route.moved)
                self.assertGreaterEqual(xy @ NORMALS[case["exit_edge"]], case["length"]/2)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
class RunTests(unittest.TestCase):
    def test_bridge_is_one_episode_through_lower_surface_follow(self):
        # Script the external kinematics and loads, using the actual event detector
        # and scheduler. No teacher or reference clip is present in this fixture.
        from scripts.sim2sim.generalization_contacts import GeneralizationContacts
        from scripts.sim2sim.generalization_episode import run_trial
        from scripts.sim2sim.height_robot import HeightG1, build_height_model

        cfg = Protocol(experiments=(7,), trials=1, up_heights=(.45,), down_heights=(.7,), yaw_jitter_deg=0.)
        case, = make_plan(cfg)
        robot = HeightG1(build_height_model(length=6., height=.45, exit_height=.70))
        ticks = []

        def actor(obs):
            self.assertEqual(obs.shape, (995,))
            ticks.append(robot.data.time)
            return obs[527:530]

        def step(cmd):
            robot.data.time += .02
            robot.data.qvel[robot.root_v] = cmd[0]
            robot.position[0] += .02 * cmd[0]

        def loads(detector, r):
            top = np.zeros(r.model.nbody)
            feet = np.full(2, 120.)
            x = r.position[0]
            on_box = -2.85 <= x <= 3.05
            r.position[2] = .76 + (r.top_z if on_box else r.entry_z if x < 0. else r.exit_z)
            r.data.xpos[detector.feet, :2] = r.position[:2]
            top[detector.feet] = feet * on_box
            detector.exit_load[:] = feet * (x > 3.05)
            return top, feet, None, False

        with patch.object(GeneralizationContacts, "_forces", loads), patch.object(robot, "step", step), \
                patch.object(robot, "reset", wraps=robot.reset) as reset:
            row = run_trial(robot, actor, cfg, case)
            reset.assert_called_once()
        self.assertTrue(row["success"], row["failure"])
        self.assertFalse(row["hand"] or row["knee"])
        events = [row[key] for key in ("up_recovered_s", "platform_motion_s", "reached_exit_s",
                                       "down_recovered_s", "elapsed_s")]
        self.assertTrue((np.diff(events) > 0).all())
        np.testing.assert_allclose(np.diff(ticks), .02)

    def test_interrupt_resume_future_checkpoint_compare_and_replay(self):
        import torch
        from scripts.sim2sim.policy import EmpiricalNormalization, MlpModel, STUDENT_SCHEMA

        def interrupt(jobs, workers):
            yield ev.execute(jobs[0])
            raise KeyboardInterrupt

        original = ev.write_results

        def tables(out, rows, *, planned, **kwargs):
            original(out, rows, planned=planned, plots=False)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(ev, "write_results", tables):
            folder = Path(tmp)
            runs = folder / "runs"
            actor = MlpModel(995, [256, 128, 128], 29, torch.nn.ELU).model
            state = dict(stage_future_version=1, student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                         policy_normalizer_state_dict=EmpiricalNormalization(995).state_dict(),
                         model_state_dict={"actor." + k: torch.zeros_like(v) for k, v in actor.state_dict().items()})
            a, b = folder / "a.pt", folder / "b.pt"
            torch.save(state, a)
            torch.save(dict(state, iter=7), b)
            args = ["--checkpoint", str(a), "--output-dir", str(runs), "--scale", "quick",
                    "--experiments", "7", "--up-heights", ".45", "--down-heights", str(H0), ".7"]
            with patch.object(ev, "batches", interrupt):
                self.assertEqual(ev.main(args), 130)
            out, = runs.iterdir()
            first, = (out / "failures").glob("*.json")
            stamp = first.stat().st_mtime_ns
            self.assertEqual(ev.main(["--resume", str(out)]), 0)
            self.assertEqual(first.stat().st_mtime_ns, stamp)
            with (out / "trials.csv").open() as handle:
                rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2)
            with redirect_stdout(io.StringIO()) as log:
                self.assertEqual(ev.main(["--replay", str(first)]), 0)
                self.assertEqual(json.loads(log.getvalue()), ev.read_json(first))
            with self.assertRaisesRegex(ValueError, "Different checkpoint"):
                ev.prepare(ev.parse_args(["--resume", str(out), "--checkpoint", str(b)]))
            self.assertEqual(ev.main(["--cases-from", str(out), "--checkpoint", str(b),
                                      "--output-dir", str(runs)]), 0)
            other, = set(runs.iterdir()) - {out}
            with (other / "comparison.csv").open() as handle:
                paired = list(csv.DictReader(handle))
                self.assertEqual(len(paired), 2)
                self.assertTrue(all(r["paired_n"] == "1" and float(r["delta_percentage_points"]) == 0.
                                    for r in paired))
            self.assertEqual(ev.read_json(out / "plan.json"), ev.read_json(other / "plan.json"))
            self.assertNotEqual(ev.read_json(out / "config.json")["checkpoint"]["sha256"],
                                ev.read_json(other / "config.json")["checkpoint"]["sha256"])
