"""C.2 MuJoCo evaluation uses legal starts and the exact same multi-model plan."""

from collections import Counter
import importlib.util
import math
import unittest

import numpy as np

from scripts.sim2sim.eval_v33c import parse_args
from scripts.sim2sim.generalization_plan import H0
from scripts.sim2sim.v33c_plan import SUITES, plan_cases, protocol
from scripts.sim2sim.v33c2_sizes import paired_tables, size_plan
from instinct_rl.composable_parkour.reference import NPZ


class SizeEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = protocol(20, 42)
        cls.plan = size_plan(cls.cfg, include_e7=True)
        with np.load(NPZ, allow_pickle=False) as motion:
            cls.w0, cls.l0, _ = map(float, motion["obstacle_size"])

    def test_grid_uses_real_axes_and_old_start_states(self):
        self.assertEqual(parse_args([]).suite, list(SUITES))
        args = parse_args(["--suite", "sizes", "e7", "heading", "--checkpoint", "C2.pt",
                           "--baseline-checkpoint", "B.pt"])
        self.assertEqual(args.suite, ["sizes", "e7", "heading"])
        self.assertEqual(len(self.plan), len({c["trial_id"] for c in self.plan}))
        sizes = [c for c in self.plan if c["suite"] == "sizes"]
        self.assertEqual(Counter(c["direction"] for c in sizes), dict(UP=180, DOWN=180, CHAIN=120))
        self.assertEqual({(c["length"], c["width"]) for c in sizes},
                         {(3., 3.), (1.5, 3.), (1., 3.), (3., 1.), (self.l0, 3.), (3., self.w0),
                          (self.l0, self.w0), (1., 1.2), (1.25, 1.35)})
        self.assertEqual(Counter(c["size_group"] for c in sizes), dict(grid=380, held_out=60, extrapolation=40))
        compare = lambda c: (c["direction"], c["length"], c["width"], c["repetition"])
        previous = plan_cases(self.cfg, ("c3", "e7"))
        old = {compare(c): c for c in previous if c["variant"] in ("length", "width", "short_chain")}
        for c in sizes:
            if compare(c) in old:
                for key in ("distance_m", "start_x", "start_y", "start_yaw_deg", "command_plan"):
                    self.assertEqual(c[key], old[compare(c)][key])
        e7 = [c for c in self.plan if c["suite"] == "e7"]
        self.assertEqual(e7, [c for c in previous if c["suite"] == "e7" and c["h_up"] in (.50, H0, .60)])
        self.assertEqual(len(e7), 60)

    def test_down_start_is_not_clipped_or_inside_the_trigger_band(self):
        shortest = [c for c in self.plan if c["direction"] == "DOWN" and c["length"] == self.l0]
        self.assertEqual(len({c["distance_m"] for c in shortest}), 20)
        u = np.random.default_rng(42).random((20, 3))[:, 0]
        for c in shortest:
            d = self.l0 / 2 - c["start_x"]
            self.assertAlmostEqual(d, .27 + u[c["repetition"]-1]*(self.l0 - .54))
            self.assertTrue(.27 <= d <= self.l0 - .27)
            self.assertLessEqual(abs(c["start_y"]), c["width"]/2 - .27)

    def test_paired_stop_metrics_exclude_partial_windows_and_mismatched_poses(self):
        plan = [c for c in self.plan if c["direction"] == "UP"][:2]
        baseline = [dict(c, up_recovered=True, recovered=True, success=True, fallen=False, wrong_edge=False,
                         unexpected_exit=False, segment_results=[dict(name="stop", duration_s=1.2)],
                         displacement_m=.15, heading_change_deg=3.) for c in plan]
        candidate = [dict(baseline[1], success=False, unexpected_exit=True, segment_results=[], displacement_m=3.),
                     dict(baseline[0], displacement_m=.05, heading_change_deg=-1.)]
        runs = {"B": baseline, "C2": candidate}
        pairs, (g,) = paired_tables(plan, runs)
        self.assertEqual(g["paired_stop_n"], 1)
        self.assertAlmostEqual(g["stop_displacement_m_delta"], -.10)
        self.assertEqual(g["stop_signed_yaw_deg_delta"], -4.)
        self.assertEqual(g["C2_unexpected_exit_rate"], .5)
        self.assertEqual(g["success_delta_pp"], -50.)
        self.assertIsNone(pairs[1]["C2_stop_displacement_m"])
        candidate[1]["start_x"] += .01
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            paired_tables(plan, runs)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
    def test_short_box_pose_scan_and_feet(self):
        from scripts.sim2sim.eval_generalization import scene_for
        from scripts.sim2sim.generalization_contacts import GeneralizationContacts
        robot = scene_for(.6, self.l0, self.w0, H0, None, .75)
        np.testing.assert_allclose(robot.model.geom_size[robot.box], (self.l0/2, self.w0/2, .375))
        self.assertAlmostEqual(robot.model.geom_pos[robot.box, 2], H0 - .375)
        contact = GeneralizationContacts(robot, down_only=True)
        for c in self.plan:
            if c["length"] == self.l0 and c["width"] == self.w0 and c["direction"] == "DOWN":
                robot.reset(spawn="platform", start_xy=(c["start_x"], c["start_y"]),
                            start_yaw=math.radians(c["start_yaw_deg"]))
                toes = robot.data.geom_xpos[contact.toes, :2]
                self.assertTrue((abs(toes) < (self.l0/2, self.w0/2)).all())
                scan = robot.height_scan()
                self.assertEqual(scan.shape, (527,))
                self.assertAlmostEqual(np.ptp(scan), H0, places=6)
