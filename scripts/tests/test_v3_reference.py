"""CPU checks for Stage 3 V3 targets against the actual Climb58 source cache."""

import math
from types import SimpleNamespace
import unittest

import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, build_cache
from instinct_rl.composable_parkour.v3_reference import V3Reference, V3ReferenceCfg


class V3ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)
        cls.groups = torch.tensor([0, 2])
        cls.dh = torch.tensor([.03, -.02])
        cls.ref = V3Reference(cls.cache, LINKS, V3ReferenceCfg(), cls.groups == 2)

    def pose(self, k):
        cache, g = self.cache, self.groups
        basis = cache.edge_basis[g]
        edge = cache.edge_origin[g].clone()
        edge[:, 2] += self.dh

        def corrected(name):
            v = cache.data[name][g, k]
            return v + self.dh.reshape(-1, *([1] * (v.ndim - 1))) * cache.height_delta[name][g, k]

        root = ((corrected("base_pos_w") - edge)[:, None] @ basis).squeeze(1)
        velocity = (corrected("base_lin_vel_w")[:, None] @ basis).squeeze(1)
        pos = (corrected("link_pos_w") - edge[:, None]) @ basis
        speed = corrected("link_lin_vel_w") @ basis
        w, x, y, z = cache.data["base_quat_w"][g, k].unbind(1)
        gravity = torch.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), dim=1)
        state = SimpleNamespace(root=root, velocity=velocity, gravity=gravity, feet=pos[:, 2:4],
                                foot_velocity=speed[:, 2:4], wrists=pos[:, 4:6], knees=pos[:, 6:8])
        return state, cache.data["joint_pos"][g, k]

    def test_original_windows_and_single_use_tail(self):
        ref = self.ref
        self.assertEqual(ref.start.tolist(), [75, 34])
        self.assertEqual(ref.end.tolist(), [208, 83])
        for k in (ref.start, ref.start + 1, ref.end):
            s, q = self.pose(k)
            self.assertTrue(ref.trusted(k, s.root, q, self.dh).all())
            sample = ref.evaluate(k, s, q, self.dh)
            self.assertTrue(sample.valid.all() and sample.trusted.all())
            torch.testing.assert_close(sample.errors, torch.zeros(2, 7))
            torch.testing.assert_close(sample.score, torch.ones(2))
        for k in (ref.start - 1, ref.end + 1, ref.end + 1000):
            sample = ref.evaluate(k, s, q, self.dh)
            self.assertFalse(sample.valid.any() or sample.trusted.any() or sample.score.any())

    def test_mismatch_only_blocks_bc(self):
        k = self.ref.start + 4
        s, q = self.pose(k)
        # Lateral translation changes 3D BC trust but not the x/z tracking term.
        for pos in (s.root, s.feet, s.wrists, s.knees):
            pos[0, ..., 1] += .36
        q[1] += .46
        self.assertFalse(self.ref.trusted(k, s.root, q, self.dh).any())
        sample = self.ref.evaluate(k, s, q, self.dh)
        self.assertTrue(sample.valid.all())
        self.assertFalse(sample.trusted.any())
        torch.testing.assert_close(sample.score, torch.tensor([1., .8 + .2 * math.exp(-(.46 / .45)**2)]))
        next_s, next_q = self.pose(k + 1)
        self.assertTrue(self.ref.trusted(k + 1, next_s.root, next_q, self.dh).all())

    def test_down_crossing_relaxes_horizontal_tracking_only_in_band(self):
        for tick, down_in_band in ((0, False), (16, True), (48, False)):
            k = self.ref.start + tick
            s, q = self.pose(k)
            for pos in (s.root, s.feet, s.wrists, s.knees):
                pos[..., 0] += .20
            s.velocity[:, 0] += .8
            score = self.ref.evaluate(k, s, q, self.dh).score
            standard = .80 + .20 * math.exp(-.5)
            relaxed = .85 + .15 * math.exp(-.2)
            torch.testing.assert_close(score, torch.tensor([standard, relaxed if down_in_band else standard]))


if __name__ == "__main__":
    unittest.main()
