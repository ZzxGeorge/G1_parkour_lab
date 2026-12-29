"""V3.3-B reset and promotion checks using real V3.2.1 outgoing event snapshots."""

import unittest

import torch

from scripts.tests import test_v321_metrics as v321
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, NATURAL, NEAR, REF, UP
from instinct_rl.composable_parkour.v33b_height import HeightCfg, HeightCurriculum, V33BMetrics


H0 = .585843026638031
TAILS = (0., 0., 1., 0.)


class HeightTests(unittest.TestCase):
    def test_draws_preserve_loco_classify_actual_tails_and_keep_other_rows(self):
        torch.manual_seed(333)
        ids = torch.arange(120000)
        group = ids % 3
        heights = HeightCurriculum(HeightCfg(fixed_levels=(2, -1)), group, H0, initial_levels=(1, 1))
        z = heights.sample(ids)
        self.assertEqual(heights.levels, [2, 1])
        self.assertTrue((z[group == LOCO] == H0).all())
        for g, a, b in ((UP, .47, .66), (DOWN, .48, .66)):
            sample, categories, bands = (t[group == g] for t in (z, heights.category, heights.band))
            self.assertTrue(((sample >= a) & (sample <= b)).all())
            self.assertTrue((sample[categories == 0] == H0).all())
            for labels, expected in ((categories, (.30, .50, .10, .10)), (bands, (.30, .20, .30, .20))):
                torch.testing.assert_close(labels.bincount() / len(sample), torch.tensor(expected), rtol=0., atol=.012)
            self.assertTrue((sample[bands == 1] <= a + .2*(b-a) + 1.e-6).all())
            self.assertTrue((sample[bands == 3] >= b - .2*(b-a) - 1.e-6).all())
        heights.sample(ids[:10])
        self.assertTrue(torch.equal(z[10:], heights.height[10:]))

    def test_windows_thresholds_dwell_resume_and_fixed_level(self):
        opt = HeightCfg(promotion_window=20, min_iterations=4, fixed_levels=(-1, 1))
        group = torch.tensor([UP, DOWN])
        h = HeightCurriculum(opt, group, H0)

        def trials(count):
            return torch.arange(20) < count

        h._advance(0, torch.cat([trials(11), trials(10), trials(11), trials(11)[:5]]))
        self.assertEqual((h.streak[0], h.windows[0], h.attempts[0], h.successes[0]), (1, 3, 5, 5))
        restored = HeightCurriculum(opt, group, H0)
        restored.load_state_dict(h.state_dict())
        self.assertEqual(restored.state_dict(), h.state_dict())
        restored._advance(0, trials(11)[5:])
        self.assertEqual((restored.streak[0], restored.dwell[0], restored.levels[0]), (2, 2, 0))
        for _ in range(2):
            restored._advance(0, torch.empty(0))
        self.assertEqual((restored.levels[0], restored.streak[0], restored.dwell[0]), (1, 0, 0))
        for successes in (12, 11, 12, 12):
            restored._advance(0, trials(successes))
        self.assertEqual(restored.levels, [2, 1])
        for _ in range(5):
            restored._advance(0, trials(20))
            restored._advance(1, trials(20))
        self.assertEqual(restored.active.tolist(), [2, 1])
        self.assertEqual(restored.windows[1], 5)

    def make(self, groups, sources=None):
        trial = v321.OutcomeTests()
        s, physical = trial.batch(groups, sources)
        s.stats = V33BMetrics("cpu", s.cfg, s.dt)
        config = HeightCfg(promotion_window=2, required_windows=1, min_iterations=1, probabilities=TAILS)
        h = s.stats.heights = HeightCurriculum(config, s.group, H0)
        h.sample(trial.a.ids)
        h.sample(trial.a.ids)
        return trial, s, physical, h

    @torch.inference_mode()
    def test_before_reset_cohorts_and_stale_rows(self):
        trial, s, physical, h = self.make(
            [UP]*7 + [DOWN]*2 + [LOCO],
            [NATURAL, NATURAL, NATURAL, NATURAL, NEAR, REF, NATURAL, NATURAL, NATURAL, NATURAL])
        s.done.fill_(True)
        s.done[6] = False  # finishes later at old UP level 0
        s.commands.requires_cross[3] = False
        h.category[2] = h.band[2] = 0
        h.height[2] = H0
        s.level[:2] = 2  # entrance level must not affect height promotion
        s.started[7] = False  # timeout without starting still counts
        trial.timeout[7] = True
        s.core_timeout[2] = True
        physical.hand_top[:, 0] = physical.knee_top[:, 1] = True
        physical.top_load.fill_(200.)
        s.keep[:, 1] = 1.
        s.recovered[[0, 1, 8]] = True
        trial.success[[0, 1]] = True
        trial.record(s.entry_command)
        h.sample(torch.tensor([2]))  # overwrites H0 live label, not the outgoing snapshot
        stats = trial.collect(s)
        self.assertEqual(h.levels, [1, 0])
        self.assertEqual(stats["V33B/up/reset/count"], 7)
        self.assertEqual(stats["V33B/up/all/attempts"], 3)
        self.assertEqual(stats["V33B/up/eligible_attempts"], 2)
        self.assertEqual(stats["V33B/up/h0/core_timeout_rate"], 1.)
        self.assertEqual(stats["V33B/up/h0/hand_to_knee_rate"], 1.)
        self.assertEqual(stats["V33B/up/h0/knee_to_foot_rate"], 1.)
        self.assertEqual(stats["V33B/up/h0/skill_bc_valid_fraction"], 1.)
        self.assertEqual(stats["V33B/down/low/start_rate"], .5)
        self.assertEqual(stats["V33B/down/low/recovery_rate"], .5)
        self.assertEqual(stats["V33B/down/low/success_rate"], 0.)
        self.assertEqual(stats["V33B/down/low/timeout_rate"], .5)
        self.assertEqual(stats["V33B/down/low/post_response_failure_given_recovery_rate"], 1.)
        self.assertNotIn("V33B/down/high/attempts", stats)
        self.assertIn("V321/up/approach/straight/samples", stats)
        self.assertEqual(h.episode_level[6], 0)
        h.sample(torch.tensor([0]))
        self.assertEqual(h.episode_level[0], 1)
        s.done.zero_()
        s.done[[0, 6]] = True
        s.recovered[6] = trial.success[6] = True
        trial.record(s.entry_command)
        result = trial.collect(s)
        self.assertEqual(result["V33B/up/eligible_attempts"], 1)
        saved = s.stats.state_dict()
        self.assertEqual(saved["height"]["attempts"], [1, 0])
        self.assertEqual(saved["height"]["levels"], [1, 0])
        self.assertEqual(saved["levels"].tolist(), [0, 0])
