"""CPU checks for Stage 2 failure attribution, source accounting and ablations."""

from types import SimpleNamespace as NS
import unittest

import torch

from scripts.tests.test_height_995_env import task_module, _load_buffer
from instinct_rl.composable_parkour.adaptive_rsi import AdaptiveRsi
from instinct_rl.composable_parkour.height_stage2 import supervision_end


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = task_module(_load_buffer()[1]).HeightBufferCfg
        # The separate bin tests check these clocks against the actual NPZ.
        source = torch.arange(226) * 1.2
        cls.cache = NS(source_frame=torch.stack((source, source, 250 + source, 250 + source)).clamp_max(362),
                       end=torch.tensor([225, 225, 94, 94]))

    def test_schedule_fallback_resume_and_ablation(self):
        sampler = AdaptiveRsi(self.cache, self.cfg(), 8)
        group = torch.arange(4).repeat_interleave(8192)
        ordinal = torch.arange(1, 8193).repeat(4)
        sampler.finish_rollout(2000)
        _, source = sampler.sample(group, ordinal)
        self.assertEqual(source.bincount().tolist(), [16384, 16384])
        sampler.visits[:, 5] = 10
        sampler.failures[:, 5] = 1
        sampler.ema[:, 5] = .1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            for it, expected in [(0, 0.), (1000, 0.), (1500, .125), (2000, .25), (3000, .25)]:
                sampler.finish_rollout(it)
                self.assertEqual(sampler.target_ratio, expected)
                ticks, source = sampler.sample(group, ordinal)
                self.assertEqual((source == 0).sum(), 16384)
                self.assertEqual(ticks[source == 0].reshape(4, -1).unique(dim=1).flatten().tolist(), [37, 37, 0, 0])
                ratios = (source == 2).float().reshape(4, -1).mean(-1)
                self.assertTrue(((ratios - expected).abs() < .018).all())
                self.assertTrue(((ticks[source == 2] >= 30) & (ticks[source == 2] < 60)).all())
        for enabled in (True, False):
            branch = AdaptiveRsi(self.cache, self.cfg(adaptive_rsi_enabled=enabled), 8)
            branch.restore(sampler.state_dict(), 3000)
            self.assertEqual(branch.target_ratio, .25 if enabled else 0.)
            torch.testing.assert_close(branch.ema, sampler.ema)
            torch.testing.assert_close(branch.probability, sampler.probability)
            if not enabled:
                _, source = branch.sample(group, ordinal)
                self.assertEqual(source.bincount().tolist(), [16384, 16384])

    def test_rollout_attribution_and_no_visit(self):
        sampler = AdaptiveRsi(self.cache, self.cfg(adaptive_min_visits=2), 8)
        ids = torch.arange(8)
        # The first six rows start at the same tick, including the Uniform RSI draw at row 3.
        row = dict(group=torch.tensor([1, 1, 1, 1, 1, 2, 0, 3]), start_index=(ids < 6).long() * 37,
                   start_source=(ids == 3).long(), tracking_lost=ids < 0,
                   physical_failure=ids < 0, completed=ids < 0)
        # 0 fails on a student step, 1 succeeds. 2 is teacher dominated,
        # 3 starts from RSI, 4 tracks poorly, 5 has no valid label, 6 is loco.
        for t in range(10):
            if t == 5:
                sampler.finish_rollout(1)  # do not clear the recent roll-in window
                self.assertFalse(sampler.visits.any())
            done = (ids >= 0) & (t == 9)
            row.update(episode_step=ids * 0 + t + 1, cache_index=ids * 0 + 60 + t,
                       physical_failure=done & (ids != 1) & (ids != 4),
                       completed=done & (ids == 1), tracking_lost=done & (ids == 4))
            teacher = ((ids == 2) & (t < 6)) | ((ids == 0) & (t < 3))
            sampler.record(row, done, ids != 5, teacher, ids.float())
        sampler.finish_rollout(2)
        self.assertEqual(sampler.visits[:, 6].tolist(), [2., 0., 1., 0.])
        self.assertEqual(sampler.failures[:, 6].tolist(), [1., 0., 1., 0.])
        self.assertEqual(sampler.tracking[0, 6], 1.)
        self.assertAlmostEqual(sampler.ema[0, 6].item(), .025)
        self.assertEqual(sampler.ready.tolist(), [True, False, False, False])
        self.assertFalse(sampler._recent.any())
        prior = sampler.ema.clone()
        sampler.finish_rollout(50)
        torch.testing.assert_close(prior, sampler.ema)
        diag = sampler.diagnostics()
        self.assertEqual(len(diag["down_original"]["failure_rate"]), 10)
        self.assertEqual(diag["up_original"]["action_mse"][6], 2.)
        self.assertEqual(sampler.metrics()["Distill/up_original/hardest_bin"], 6)

    def test_physical_window_and_censored_failures(self):
        # Up event, down event, late airborne RSI, wrong edge, missed endpoint,
        # fall, illegal fall, pure loss, ordinary reset and a loco timeout.
        i = torch.arange(10)
        score = dict(recovered=i <= 3, top_supported=i < 2, landed=i == 1, beyond_exit=i >= 1)
        reason, success, failed = supervision_end(
            torch.tensor([1, 3, 4, 4, 2, 1, 2, 3, 1, 0]), (i == 2) | (i == 3),
            score, torch.tensor([-1, -1, -1, -1, 0, 1, 1, 2, -1, 0]), i != 3, i == 6,
        )
        self.assertEqual(success.nonzero().flatten().tolist(), [0, 1, 2])
        self.assertEqual(failed.nonzero().flatten().tolist(), [4, 5])
        self.assertEqual(reason.tolist(), [0, 0, 0, -1, 0, 1, 3, 2, -1, 0])


if __name__ == "__main__":
    unittest.main()
