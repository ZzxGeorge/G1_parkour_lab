"""Exercise the Stage 2 time-bin sampler against the real Climb58 data on CPU."""

from types import SimpleNamespace
import unittest

import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, build_cache
from instinct_rl.composable_parkour.rsi_bins import RsiBins


class RsiBinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)
        cls.bins = RsiBins(cls.cache, SimpleNamespace(
            adaptive_bin_duration_s=.2, adaptive_kernel_size=3, adaptive_kernel_decay=.8,
            up_rsi_frames=(44, 235), down_rsi_frames=(250, 321),
        ))

    def test_legal_windows_and_uniform_fallback(self):
        bins = self.bins
        self.assertEqual(bins.steps_per_bin, 10)
        self.assertEqual(bins.bin_counts.tolist(), [23, 23, 10, 10])
        self.assertEqual(bins.first.tolist(), [37, 37, 0, 0])
        self.assertEqual(bins.stop.tolist(), [196, 196, 60, 60])
        self.assertEqual(bins.legal_counts.sum(1).tolist(), [159, 159, 60, 60])
        ema = torch.zeros_like(bins.uniform)
        ema[0, 0] = 1.    # earlier than all legal starts
        ema[3, 12] = 1.   # padding after descent
        torch.testing.assert_close(bins.probabilities(ema), bins.uniform)
        self.assertEqual(bins.legal_counts[0, [3, 19]].tolist(), [3, 6])

    def test_noncausal_direction_isolation_and_tail(self):
        bins = self.bins
        ema = torch.zeros_like(bins.uniform)
        ema[0, 10] = 1.
        ema[1, 22] = 1.
        ema[3, 9] = 1.
        probs = bins.probabilities(ema)
        expected = torch.zeros_like(probs)
        kernel = torch.tensor([.64, .8, 1.])
        expected[0, 8:11] = kernel
        expected[1, 17:20] = kernel * torch.tensor([1., 1., .6])
        expected[2] = bins.uniform[2]
        expected[3, 3:6] = kernel
        torch.testing.assert_close(probs, expected / expected.sum(1, keepdim=True))

    def test_mixed_draws(self):
        bins = self.bins
        group = torch.arange(4).repeat(4096)
        adaptive = torch.arange(group.numel()) % 8 >= 4
        probs = torch.zeros_like(bins.uniform)
        probs[:2, 19], probs[2:, 0] = 1., 1.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            starts = bins.sample(group, adaptive, probs)
        frames = self.cache.source_frame[group, starts]
        self.assertTrue(torch.where(group < 2, (frames >= 44) & (frames <= 235),
                                    (frames >= 250) & (frames <= 321)).all())
        self.assertEqual(starts[adaptive & (group == 0)].unique().tolist(), list(range(190, 196)))
        self.assertEqual(starts[adaptive & (group == 3)].unique().tolist(), list(range(10)))
        self.assertEqual(starts[~adaptive & (group == 2)].unique().tolist(), list(range(60)))


if __name__ == "__main__":
    unittest.main()
