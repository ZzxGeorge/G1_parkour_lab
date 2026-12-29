"""Exercise command hand-off timing with scripted loads and the real 50 Hz event detector."""

import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim.generalization_plan import Protocol, make_plan
from scripts.sim2sim.v33c_commands import _state_hash, command_plan, run_command_trial


class CommandPlans(unittest.TestCase):
    def test_commands(self):
        def plan(suite, variant, direction="UP"):
            return command_plan(Protocol(), dict(suite=suite, variant=variant, direction=direction))

        self.assertEqual(plan("c1", "left")["command"], [0., 0., 1.])
        self.assertEqual(plan("c1", "right")["post_s"], 1.58)
        self.assertEqual(plan("c2", "right")["command"], [.8, 0., -1.])
        self.assertEqual(plan("c2", "arc_left")["margin_m"], .4)
        self.assertEqual(plan("c2", "early_stop", "DOWN")["margin_m"], .7)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
class CommandTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sim2sim.height_robot import HeightG1, build_height_model

        cls.cfg = Protocol(experiments=(1,), trials=1, lengths=(3.,), yaw_jitter_deg=0.)
        cls.cases = {c["direction"]: c for c in make_plan(cls.cfg)}
        cls.robot = HeightG1(build_height_model())

    def trial(self, suite, variant, direction="UP", *, coast=False, land_early=False, skip_hand=False):
        from scripts.sim2sim.generalization_contacts import GeneralizationContacts

        down = direction == "DOWN"
        edge = 1.5 if down else -1.5
        case = dict(self.cases[direction], suite=suite, variant=variant)
        robot, self.commands = self.robot, []

        def step(cmd):
            self.commands.append(cmd.tolist())
            robot.data.time += .02
            # Complete a started skill even under a stop command, unless this
            # is the adverse early-cancellation trace with residual velocity.
            margin = edge - robot.position[0]
            dx = .02 * cmd[0]
            if -.09 < margin <= (.10 if down else .20):
                dx = .016
            if coast and len(self.commands) > 20 and margin > (.10 if down else .20):
                dx = .016
            delta = robot.rotation[:2, 0]*dx
            robot.position[:2] += delta
            robot.data.qvel[:2] = delta/.02
            robot.data.qvel[5] = cmd[2]
            yaw = math.atan2(robot.rotation[1, 0], robot.rotation[0, 0]) + .02*cmd[2]
            c, s = math.cos(yaw), math.sin(yaw)
            robot.rotation[:2, :2] = [[c, -s], [s, c]]
            robot.last_action[:3] = cmd
            robot.history[-1][:-1] = robot.history[-1][1:]
            robot.history[-1][-1] = robot.last_action

        def loads(t, r):
            margin = edge - r.position[0]
            top = np.zeros(r.model.nbody)
            on_box = margin > -.05 if down else margin < -.05
            r.position[2] = .76 + (r.top_z if on_box else 0.)
            r.data.xpos[t.feet, :2] = r.position[:2]
            r.data.geom_xpos[t.toes, :2] = r.position[:2]
            top[t.feet] = 120. if on_box else 0.
            t.exit_load[:] = 0. if on_box else 120.
            if down and land_early == "before" and .10 < margin <= .16:
                # Lower support can precede the first valid outward toe swing.
                r.data.xpos[t.feet[0], 0] = edge + .1
                t.exit_load[0] = 120.
                top[t.feet[0]] = 0.
            elif down and -.05 < margin <= .10:
                top[t.feet[0]] = 0.
                r.data.xpos[t.feet[0], 0] = edge + .1
                r.data.geom_xpos[t.toes[0], 0] = edge + .1
                if land_early:
                    t.exit_load[0] = 120.
            elif not down and not skip_hand and (0. < margin <= .20 or .52 < margin < .54):
                # A transient hand touch before the approach trigger must not
                # cause a later switch on the spatial band alone.
                top[t.hands[0]] = 90.
            elif not down and skip_hand and margin < -.30:
                top[t.hands[0]] = 90.  # touch after recovery, outside the intervention window
            return top, top[t.feet] + t.exit_load, None, False

        with patch.object(GeneralizationContacts, "_forces", loads), patch.object(robot, "step", step):
            return run_command_trial(robot, lambda obs: obs[527:530], self.cfg, case)

    def test_fork_matches_baseline_and_waits_for_the_next_tick(self):
        baseline = self.trial("c1", "baseline")
        for name in ("forward", "stop", "left", "right"):
            row = self.trial("c1", name)
            self.assertTrue(row["success"], row["failure"])
            self.assertEqual(row["prefix_hash"], baseline["prefix_hash"])
            self.assertEqual(row["command_step"], row["trigger_step"] + 1)
            self.assertAlmostEqual(row["trigger_step"] * .02, row["up_recovered_s"])
            self.assertEqual(row["steps"] - row["trigger_step"], 79 if name in ("left", "right") else 60)
            if name == "forward":
                self.assertEqual(row["end_hash"], baseline["end_hash"])
            if name in ("left", "right"):
                self.assertTrue(row["turn_within_20"])
                self.assertLess(row["turn_error_deg"], 1.)

    def test_hash_includes_observation_history_and_last_action(self):
        from scripts.sim2sim.generalization_contacts import GeneralizationContacts

        robot = self.robot
        robot.reset()
        contact = GeneralizationContacts(robot)
        hashes = {_state_hash(robot, contact)}
        robot.history[0][0, 0] += .125
        hashes.add(_state_hash(robot, contact))
        robot.last_action[-1] += 1.
        hashes.add(_state_hash(robot, contact))
        self.assertEqual(len(hashes), 3)

    def test_physical_trigger_and_sustained_override(self):
        for direction in ("UP", "DOWN"):
            baseline = self.trial("c2", "baseline", direction)
            for name in ("stop", "left", "right"):
                row = self.trial("c2", name, direction)
                self.assertTrue(row["success"], row["failure"])
                self.assertEqual(row["prefix_hash"], baseline["prefix_hash"])
                self.assertEqual(row["trigger_step"] + 1, row["command_step"])
                t = row["trigger_step"]
                if direction == "UP":
                    self.assertGreater(t*.02, row["up_started_s"])
                    self.assertGreater(row["up_started_s"], row["hand_s"])
                else:
                    self.assertAlmostEqual(t*.02, row["swing_s"])
                    self.assertLess(row["swing_s"], row["landed_s"])
                np.testing.assert_allclose(self.commands[t-1], [.8, 0., 0.])
                np.testing.assert_allclose(self.commands[t], command_plan(self.cfg, row)["command"])
                self.assertTrue(all(c == self.commands[t] for c in self.commands[t:]))

    def test_early_cancellation_uses_true_support_without_intent(self):
        for direction in ("UP", "DOWN"):
            baseline = self.trial("c2", "baseline", direction)
            row = self.trial("c2", "early_stop", direction)
            self.assertTrue(row["success"], row["failure"])
            self.assertEqual(row["steps"] - row["trigger_step"], 75)
            self.assertEqual(row["prefix_hash"], baseline["early_hash"])
            self.assertGreater(row["min_margin_m"], .6)
            bad = self.trial("c2", "early_stop", direction, coast=True)
            self.assertFalse(bad["up_started"] or bad["down_started"])
            self.assertFalse(bad["success"])
            self.assertIsNotNone(bad["physical_start_s"])

    def test_same_tick_landing_and_no_hand_are_not_interventions(self):
        late = self.trial("c2", "stop", "DOWN", land_early=True)
        self.assertTrue(late["too_late"])
        self.assertEqual(late["swing_s"], late["landed_s"])
        prior = self.trial("c2", "left", "DOWN", land_early="before")
        self.assertTrue(prior["too_late"])
        self.assertLess(prior["landed_s"], prior["swing_s"])
        missed = self.trial("c2", "left", skip_hand=True)
        self.assertTrue(missed["up_recovered"] and missed["untriggered"])
        baseline = self.trial("c2", "baseline", skip_hand=True)
        self.assertTrue(baseline["recovered"])
        self.assertIsNone(baseline["trigger_step"])
        for row in (late, prior, missed):
            self.assertFalse(row["intervened"] or row["success"])
            self.assertIsNone(row["command_step"])


if __name__ == "__main__":
    unittest.main()
