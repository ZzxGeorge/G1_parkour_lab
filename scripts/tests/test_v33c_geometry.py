"""C3 physical events on a one-metre box with scripted contact samples."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim.generalization_plan import Protocol, make_plan


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
class ShortPlatformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sim2sim.height_robot import HeightG1, build_height_model

        cls.cfg = Protocol(experiments=(1,), lengths=(1.,), trials=1, yaw_jitter_deg=0.)
        cls.cases = make_plan(cls.cfg)
        cls.robot = HeightG1(build_height_model(length=1.))

    def run_case(self, *, chain=True, down=False, fault=None):
        from scripts.sim2sim.generalization_episode import run_trial
        from scripts.sim2sim.height_eval import _Contacts
        from scripts.sim2sim.v33c_geometry import run_geometry_trial

        robot = self.robot
        case = dict(self.cases[int(down)], variant="length")
        if chain:
            case.update(direction="CHAIN", variant="short_chain")
        commands = []

        def step(cmd):
            commands.append(cmd.copy())
            robot.data.time += .02
            robot.data.qvel[robot.root_v] = cmd[0]
            robot.position[0] += .02 * cmd[0]
            if fault == "bypass" and robot.position[0] >= -.6:
                robot.position[1] = 1.6
            if fault == "fast" and robot.position[0] >= .5:
                robot.data.qvel[robot.root_v] = 1.66

        def loads(detector, r):
            x = r.position[0]
            top = np.zeros(r.model.nbody)
            on_box = -.4 <= x <= .55
            r.data.xpos[detector.feet, :2] = r.position[:2]
            r.position[2] = .76 + (r.top_z if on_box else 0.)
            if on_box:
                # A single support foot does not satisfy standard UP recovery.
                top[detector.feet] = [210., 0.] if chain else [110., 110.]
                if fault == "leap":
                    top[detector.feet] = [29., 0.]
                if fault == "side" and x > .25:
                    r.data.xpos[detector.feet[1], 1] = 1.6
                    detector.exit_load[:] = [0., 120.]
                else:
                    detector.exit_load[:] = 0.
            else:
                detector.exit_load[:] = 120.
            return top, top[detector.feet] + detector.exit_load, None, fault == "fall" and x > .7

        def policy(obs):
            self.assertEqual(obs.shape, (995,))
            return obs[527:530]

        with patch.object(_Contacts, "_forces", loads), patch.object(robot, "step", step), \
                patch.object(robot, "reset", wraps=robot.reset) as reset:
            row = run_geometry_trial(robot, policy, self.cfg, case)
            reset.assert_called_once()
            if chain:
                np.testing.assert_allclose(commands[:20], 0.)
                np.testing.assert_allclose(np.array(commands)[20:, 0], .8)
            else:
                baseline = run_trial(robot, policy, self.cfg, case)
                self.assertEqual({k: row[k] for k in baseline}, baseline)
        return row

    def test_early_descent_without_up_recovery(self):
        row = self.run_case()
        self.assertFalse(row["up_recovered"])
        self.assertTrue(row["forward_pass"] and row["valid_exit"] and row["down_recovered"])
        self.assertTrue(row["success"], row["failure"])
        self.assertGreater(row["top_load_steps"], 0)
        self.assertEqual(row["top_load_steps"], row["max_top_load_steps"])
        self.assertAlmostEqual(row["elapsed_s"] - row["down_recovered_s"], 1.2)

    def test_only_controlled_traversal_can_pass(self):
        for fault, reason in (("leap", "no_top_load"), ("fast", "uncontrolled_exit"),
                              ("bypass", "wrong_edge"), ("side", "wrong_edge"), ("fall", "fall")):
            with self.subTest(fault=fault):
                row = self.run_case(fault=fault)
                self.assertFalse(row["success"])
                self.assertEqual(row["failure"], reason)

    def test_probe_preserves_original_metrics(self):
        for down in (False, True):
            row = self.run_case(chain=False, down=down)
            self.assertTrue(row["success"], row["failure"])
            self.assertEqual(row["edge_s"], row["down_started_s" if down else "up_started_s"])
            self.assertAlmostEqual(row["edge_speed_mps"], .8)
            self.assertEqual(row["edge_support"], "both")
            self.assertAlmostEqual(row["edge_lateral_m"], row["lateral_m"])
