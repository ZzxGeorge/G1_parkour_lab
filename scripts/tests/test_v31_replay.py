"""Warmup replay tests with asynchronous UP replicas and raw student states."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.v31_replay import SuccessfulMotionReplay


class SuccessfulReplayTests(unittest.TestCase):
    def setUp(self):
        self.up = torch.tensor([1, 4, 7])
        self.none = torch.zeros(9, dtype=torch.bool)
        self.pool = SuccessfulMotionReplay(128, self.up, 133)

    def mask(self, *ids):
        mask = self.none.clone()
        mask[list(ids)] = True
        return mask

    @staticmethod
    def add(pool, ids, tick):
        marker = (ids * 1000 + tick).float()
        raw = marker[:, None].expand(-1, 995).clone()
        label = (-marker[:, None]).expand(-1, 29).clone()
        pool.append(ids, raw, label, torch.full_like(ids, tick))
        raw.zero_()
        label.zero_()

    def test_only_recovered_up_ref_rows_survive_rollout_and_failure(self):
        p = self.pool
        # Two rollouts, one failed and one still pending when replica 1 recovers.
        for k in range(48):
            self.add(p, self.up if k < 23 else self.up[:2], k)
            p.finish(self.none, self.mask(7) if k == 22 else self.none)
        self.assertEqual(p.size, 0)
        p.finish(self.mask(1, 7), self.none)
        self.assertEqual((p.size, p.successful_episodes), (48, 1))
        p.finish(self.mask(1), self.mask(1))  # no double counting on post-command failure
        self.add(p, self.up[1:2], 48)
        p.finish(self.mask(4), self.none)
        self.assertEqual((p.size, p.successful_episodes), (97, 2))
        raw, action, tick = p.sample(97)
        self.assertEqual((raw.shape, action.shape), ((97, 995), (97, 29)))
        torch.testing.assert_close(raw[:, 527], -action[:, 0])
        torch.testing.assert_close(raw[:, 0].long() % 1000, tick)
        self.assertEqual(set((raw[:, 0].long() // 1000).tolist()), {1, 4})

    def test_time_coverage_overflow_and_frozen_checkpoint(self):
        p = SuccessfulMotionReplay(12, self.up, 133)
        for k in range(133):
            self.add(p, self.up, k)
        p.finish(self.mask(1, 4, 7), self.none)
        self.assertEqual((p.size, p.successful_episodes), (12, 3))
        p.freeze()
        self.assertIsNone(p._pending)
        saved = p.state_dict()
        self.add(p, self.up, 0)
        p.finish(self.mask(1, 4), self.none)
        torch.testing.assert_close(p.state_dict(), saved)
        restored = SuccessfulMotionReplay(12, self.up, 133)
        restored.load_state_dict(saved)
        self.assertTrue(restored.frozen)
        torch.testing.assert_close(restored.state_dict(), saved)
        obs, labels, ticks = restored.sample(256)
        torch.testing.assert_close(obs[:, 0], -labels[:, 0])
        self.assertTrue((ticks < 25).any() and ((ticks >= 25) & (ticks < 75)).any() and (ticks >= 75).any())
        fractions = [v for k, v in restored.metrics().items() if "distribution" in k]
        self.assertTrue(all(v > 0 for v in fractions))
        self.assertAlmostEqual(float(sum(fractions)), 1.)

    def test_resume_resets_scratch_and_preserves_ring_cursor(self):
        p = SuccessfulMotionReplay(4, self.up, 133)
        for k in range(3):
            self.add(p, self.up, k)
        p.finish(self.mask(4), self.none)
        checkpoint = p.state_dict()
        self.assertEqual(checkpoint["data"].shape, (3, 1024))
        p.load_state_dict(checkpoint)
        p.finish(self.mask(1, 7), self.none)
        self.assertEqual(p.successful_episodes, 1)
        for k in range(2):
            self.add(p, self.up[:1], k)
        p.finish(self.mask(1), self.none)
        self.assertEqual((p.size, p.cursor, p.successful_episodes), (4, 1, 2))
        self.assertEqual(p.data[:, 0].tolist(), [1001., 4001., 4002., 1000.])


if __name__ == "__main__":
    unittest.main()
