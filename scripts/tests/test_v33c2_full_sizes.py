"""Paired C.2 dimension sweep and event-aligned stop measurements."""

from collections import Counter
import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim.generalization_plan import H0
from scripts.sim2sim.v33c2_sizes import full_size_plan, size_plan
from scripts.sim2sim.v33c_plan import protocol
from instinct_rl.composable_parkour.mirror_terrain import box_geometry
from instinct_rl.composable_parkour.v33c2_size import SizeCfg


class FullSizePlanTests(unittest.TestCase):
    def test_full_grid_controls_and_directions(self):
        (l0, w0), _ = box_geometry()
        cfg = protocol(20, 42)
        plan = full_size_plan(cfg)
        by_id = {c["trial_id"]: c for c in plan}
        self.assertEqual(len(plan), 1080)
        self.assertEqual(len(by_id), len(plan))
        self.assertEqual(Counter(c["size_axis"] for c in plan), dict(standard=60, length=360, width=300, both=360))
        self.assertEqual(Counter(c["size_group"] for c in plan),
                         dict(grid=600, interpolation=240, held_out=180, extrapolation=60))
        sizes = {(3., 3.), (2., 3.), (1.5, 3.), (1.25, 3.), (1., 3.), (.85, 3.), (l0, 3.),
                 (3., 2.), (3., 1.5), (3., 1.2), (3., w0), (3., 1.), (1.5, 1.5), (1., 1.2),
                 (l0, w0), (1.25, 1.35), (.85, 1.15), (2.2, 1.3)}
        grid = SizeCfg().sizes
        for direction in ("UP", "DOWN", "CHAIN"):
            rows = [c for c in plan if c["direction"] == direction]
            self.assertEqual(Counter((c["length"], c["width"]) for c in rows), {s: 20 for s in sizes})
            for c in rows:
                self.assertEqual(c["size_group"] == "grid", (c["length"], c["width"]) in grid)
                self.assertEqual(c["size_in_range"], c["width"] >= w0)
                self.assertEqual((c["h_up"], c["h_down"], c["platform_thickness"]), (H0, H0, .75))
                self.assertEqual(c["command_plan"]["command"], [0. if direction == "UP" else .8, 0., 0.])
                if direction == "DOWN":
                    self.assertLessEqual(abs(c["start_x"]), c["length"]/2 - cfg.spawn_margin)
                if direction == "CHAIN":
                    self.assertEqual(c["variant"], "short_chain")
                    up = by_id[c["prefix_id"] + "-stop"]
                    for key in ("start_x", "start_y", "start_yaw_deg", "distance_m"):
                        self.assertEqual(up[key], c[key])
        for old in size_plan(cfg):
            self.assertEqual({key: by_id[old["trial_id"]][key] for key in old}, old)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
    def test_signed_stop_motion_and_truncated_window(self):
        from scripts.sim2sim.eval_generalization import scene_for
        from scripts.sim2sim.height_eval import _Contacts
        from scripts.sim2sim.v33c_geometry import run_geometry_trial

        cfg = protocol(1, 42)
        case = next(c for c in full_size_plan(cfg) if c["width"] == 1. and c["direction"] == "UP")
        robot = scene_for(.6, 3., 1., H0, None, .75)

        def step(cmd):
            nonlocal moving, stopping
            robot.data.time += .02
            if cmd[0] > 0:
                moving += 1
            elif moving:
                stopping += 1
            if not moving:
                return
            # Rotate right through -180 degrees. Platform lateral displacement
            # has the opposite sign to the body's own left axis here.
            angle = math.radians(3. if moving == 1 else -179. - .2 * stopping)
            c, s = math.cos(angle), math.sin(angle)
            robot.rotation[:] = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
            robot.position[:] = [-1.7 if moving == 1 else -1.2 + .003*stopping, -.004*stopping, .76 + H0]

        def loads(sensor, r):
            top = np.zeros(r.model.nbody)
            top[sensor.feet] = 120. if moving > 1 else 0.
            sensor.exit_load[:] = 0.
            return top, top[sensor.feet], None, truncate and stopping == 10

        for truncate in (False, True):
            moving = stopping = 0
            with patch.object(robot, "step", step), patch.object(_Contacts, "_forces", loads):
                row = run_geometry_trial(robot, lambda obs: obs[527:530], cfg, case)
            self.assertTrue(row["recovered"])
            self.assertAlmostEqual(row["edge_yaw_deg"], 3.)
            self.assertAlmostEqual(row["recovery_yaw_deg"], -179.)
            self.assertEqual(stopping, 10 if truncate else 60)
            for key, value in dict(stop_yaw_deg=169., stop_signed_yaw_deg=-12.,
                                   stop_displacement_m=.30, stop_lateral_m=-.24).items():
                if truncate:
                    self.assertIsNone(row[key])
                else:
                    self.assertAlmostEqual(row[key], value)
