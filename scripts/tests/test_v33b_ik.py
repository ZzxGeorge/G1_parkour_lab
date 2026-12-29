"""Numerical checks for real clip_02 retargeting. No cached output or Isaac runtime needed."""

import unittest

import numpy as np

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER
from instinct_rl.composable_parkour.v33b_ik import JOINTS, LINKS, Retargeter, _surface_gap


class RetargetTests(unittest.TestCase):
    def test_finite_platform_does_not_cover_approach_ground(self):
        points = np.array([[-.2, 0., -.55], [.2, 0., -.55], [.2, 1.55, -.55],
                           [3.2, 0., -.55], [.2, 0., .06], [-.01, 0., -.25]])
        gap = _surface_gap(points, .58, .07, .005)
        np.testing.assert_allclose(gap, [.025, -.205, .025, .025, -.015, .005])

    def test_solve_frame114_rebuild_fk_and_velocities(self):
        solver = Retargeter()
        self.assertEqual(JOINTS, G1_JOINT_ORDER)
        self.assertEqual((len(solver.heights), len(solver.frames)), (21, 226))
        self.assertEqual(solver.frames[95], 114.)
        dh = .65 - solver.h0
        correction = solver.solve(dh, np.zeros((solver.n, 32)))
        data, p, r = solver.reconstruct(dh, correction)
        report = solver.audit(dh, correction, p, r)
        focus = report["frame114"]
        self.assertGreater(focus["linear_knee_ankle_m"], .36)
        self.assertLess(focus["fk_knee_ankle_m"], .3176)
        for key in ("right_knee", "left_foot", "left_wrist"):
            self.assertLess(focus[key + "_error_mm"], 5.)
        low, high = solver.skeleton.limits
        self.assertTrue(((data["joint_pos"] >= low-1.e-10) & (data["joint_pos"] <= high+1.e-10)).all())
        np.testing.assert_array_equal(data["joint_pos"][[0, -1]], solver.q[[0, -1]])
        np.testing.assert_allclose(data["base_pos_w"][-1] - solver.base[-1], [0., 0., dh])
        for key, vel in (("link_pos_w", "link_lin_vel_w"), ("link_pos_b", "link_lin_vel_b"),
                         ("base_pos_w", "base_lin_vel_w"), ("joint_pos", "joint_vel")):
            np.testing.assert_allclose(data[vel][1:-1], (data[key][2:] - data[key][:-2]) * 25, atol=1.e-10)
        reference, _, _ = solver.reconstruct(0., np.zeros_like(correction))
        for key in reference:
            np.testing.assert_array_equal(reference[key], solver.raw[key])
        np.testing.assert_array_equal(data["link_pos_w"][:, LINKS.index("right_knee_link")], p["right_knee_link"])
