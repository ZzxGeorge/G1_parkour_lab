"""V3.1 edge-frame geometry checked against the height-corrected real Climb58 cache."""

import math
from types import SimpleNamespace
import unittest

import torch

from scripts.tests import test_v3_reference as v3
from instinct_rl.composable_parkour.v31_reference import V31Reference


class V31ReferenceTests(unittest.TestCase):
    pose = v3.V3ReferenceTests.pose

    @classmethod
    def setUpClass(cls):
        cls.cache = v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS)
        cls.groups = torch.tensor([0, 2])
        cls.dh = torch.tensor([.05, -.03])
        cls.original = v3.V3Reference(cls.cache, v3.LINKS, v3.V3ReferenceCfg(), cls.groups == 2)

    def reference(self, alpha=.5, enabled=True):
        cfg = SimpleNamespace(**vars(v3.V3ReferenceCfg()), up_edge_tracking_enabled=enabled,
                              up_edge_tracking_alpha=alpha)
        return V31Reference(self.cache, v3.LINKS, cfg, self.groups == 2)

    def test_edge_coordinates_and_original_descent(self):
        ref = self.reference()
        # DOWN is in the special crossing interval, UP has a nonzero height correction.
        k = ref.start + 16
        s, q = self.pose(k)
        for value in (s.root, s.feet, s.wrists, s.knees):
            value[..., 1] += .40
        sample = ref.evaluate(k, s, q, self.dh)
        torch.testing.assert_close(sample.edge_errors, torch.zeros(2, 3), atol=1.e-6, rtol=0.)
        torch.testing.assert_close(sample.score, torch.ones(2))
        for value in (s.root, s.feet, s.wrists, s.knees):
            value[..., 0] += .20
        sample = ref.evaluate(k, s, q, self.dh)
        old = self.original.evaluate(k, s, q, self.dh)
        self.assertEqual(sample.score[1], old.score[1])
        torch.testing.assert_close(sample.errors, old.errors)
        torch.testing.assert_close(sample.edge_errors[0], torch.full((3,), .20 / math.sqrt(2)))
        expected = (.40 + .15 * math.exp(-.5) + .30 * math.exp(-.01 / .15**2)
                    + .15 * math.exp(-.01 / .20**2))
        self.assertAlmostEqual(float(sample.score[0]), expected, places=6)

    def test_bilateral_positions_and_right_knee_only(self):
        ref = self.reference()
        k = ref.start + 20
        s, q = self.pose(k)
        s.feet[0, 0, 2] += .10
        s.wrists[0, :, 0] += .20
        s.knees[0, 0, 2] += .30  # left affects only the old bilateral term
        s.knees[0, 1, 2] += .15
        sample = ref.evaluate(k, s, q, self.dh)
        edge = torch.tensor([.20 / math.sqrt(2), .15 / math.sqrt(2), .05])
        torch.testing.assert_close(sample.edge_errors[0], edge)
        old_mse = torch.tensor([.20**2 / 3, (.30**2 + .15**2) / 6, .10**2 / 6])
        exponent = .5 * (old_mse + edge.square()) / torch.tensor([.20, .15, .15]).square()
        expected = .55 + ((-exponent).exp() * torch.tensor([.15, .10, .20])).sum()
        torch.testing.assert_close(sample.score[0], expected)

    def test_disabled_matches_v3_and_exhaustion_is_zero(self):
        k = self.original.end
        s, q = self.pose(k)
        s.wrists[..., 1] += .22
        s.root[..., 2] += .15
        old = self.original.evaluate(k, s, q, self.dh)
        for ref in (self.reference(enabled=False), self.reference(alpha=0.)):
            self.assertTrue(torch.equal(ref.evaluate(k, s, q, self.dh).score, old.score))
        ended = self.reference().evaluate(k + 1, s, q, self.dh)
        self.assertFalse(ended.valid.any() or ended.score.any() or ended.edge_errors.any())

    def test_bc_still_uses_three_dimensions(self):
        ref = self.reference()
        k = ref.start
        s, q = self.pose(k)
        s.root[0, 1] += .36
        q[1] += .46
        trusted, root, joints = ref.bc_diagnostics(k, s.root, q, self.dh)
        torch.testing.assert_close(root, torch.tensor([.36, 0.]))
        torch.testing.assert_close(joints, torch.tensor([0., .46]))
        self.assertFalse(trusted.any())
        self.assertTrue(torch.equal(trusted, self.original.trusted(k, s.root, q, self.dh)))


if __name__ == "__main__":
    unittest.main()
