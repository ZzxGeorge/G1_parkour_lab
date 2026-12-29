"""Clip_02 footprint, conditional sampling, size promotion and pre-reset metrics on CPU."""

import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.tests import test_v321_metrics as v321
from instinct_rl.composable_parkour.reference import NPZ
from instinct_rl.composable_parkour.transition_sampling import DOWN, GROUND, LOCO, NATURAL, NEAR, REF, UP
from instinct_rl.composable_parkour.v33b_height import HeightCfg, HeightCurriculum
from instinct_rl.composable_parkour.v33c2_size import SizeCfg, SizeCurriculum, V33C2Metrics


class SizeTests(unittest.TestCase):
    def test_real_dimensions_and_sampling_at_every_level(self):
        torch.manual_seed(3302)
        cfg = SizeCfg()
        with np.load(NPZ, allow_pickle=False) as clip:
            width, length, _ = clip["obstacle_size"].tolist()
            h0 = float(clip["obstacle_pos"][2] + .5*clip["obstacle_size"][2])
        self.assertEqual((length, width), (.712833046913147, 1.043843150138855))
        self.assertEqual(cfg.sizes, tuple((x, y) for x in (3., 1.5, 1., length) for y in (3., 1.5, 1.2, width)))
        ids = torch.arange(120000)
        group = ids % 3
        for k, distribution in enumerate(cfg.probabilities):
            sizes = SizeCurriculum(cfg, group, (k, k))
            slots = sizes.sample(ids)
            for direction in (LOCO, UP, DOWN):
                subset = group == direction
                observed = sizes.category[subset].bincount() / subset.sum()
                torch.testing.assert_close(observed, torch.tensor(distribution), atol=.012, rtol=0.)
            cells = slots.bincount(minlength=16).view(4, 4) / len(ids)
            expected = torch.zeros_like(cells)
            expected[0, 0] = distribution[0]
            expected[1:k+2, 0] = distribution[1]/(k+1)
            expected[0, 1:k+2] = distribution[2]/(k+1)
            expected[1:k+2, 1:k+2] = distribution[3]/(k+1)**2
            torch.testing.assert_close(cells, expected, atol=.006, rtol=0.)
        # Original sizes are still subject to the full B height distribution.
        z = HeightCurriculum(HeightCfg(), group, h0, (2, 2)).sample(ids)
        for direction, lo, hi in ((UP, .47, .66), (DOWN, .45, .70)):
            sample = z[(group == direction) & (slots == 15)]
            self.assertLess(float(sample.min()), lo + .002)
            self.assertGreater(float(sample.max()), hi - .002)
            self.assertTrue((sample == h0).any())

    def test_shared_loco_level_partial_resets_and_resume(self):
        ids = torch.arange(3000)
        group = ids % 3
        opt = SizeCfg(fixed_levels=(2, -1), promotion_window=4, min_iterations=3)
        sizes = SizeCurriculum(opt, group, (0, 1))
        slots = sizes.sample(ids)
        self.assertEqual(sizes.episode_level[:3].tolist(), [1, 2, 1])
        self.assertFalse((slots[group != UP] == 15).any())
        self.assertTrue((slots[group == UP] == 15).any())
        sizes._advance(1, torch.tensor([1, 1, 0, 1, 0, 1]))
        restored = SizeCurriculum(opt, group)
        restored.load_state_dict(sizes.state_dict())
        self.assertEqual(restored.state_dict(), sizes.state_dict())
        for course in (sizes, restored):
            course._advance(1, torch.tensor([1, 1]))
            self.assertEqual(course.levels, [2, 1])  # dwell requirement not yet met
            course._advance(1, torch.empty(0))
            self.assertEqual(course.levels, [2, 2])
        sizes.down_limited.fill_(True)
        sizes.sample(ids[::2])
        torch.testing.assert_close(sizes.slot[1::2], slots[1::2])
        self.assertTrue(sizes.down_limited[1::2].all() and not sizes.down_limited[::2].any())
        self.assertEqual(sizes.episode_level[:6].tolist(), [2, 2, 2, 1, 2, 1])

    @staticmethod
    def _fixture(groups, sources=None):
        trial = v321.OutcomeTests()
        s, physical = trial.batch(groups, sources)
        s.post_length = torch.full_like(s.tick, 60)
        s.stats = V33C2Metrics("cpu", s.cfg, s.dt)
        s.stats.heights = HeightCurriculum(HeightCfg(), s.group, .585843026638031, (2, 2))
        s.stats.heights.sample(trial.a.ids)
        opt = SizeCfg(promotion_window=2, required_windows=1, min_iterations=1)
        sizes = s.stats.sizes = SizeCurriculum(opt, s.group)
        sizes.sample(trial.a.ids)
        return trial, s, physical, sizes

    @torch.inference_mode()
    def test_outgoing_labels_count_nonstarts_and_preserve_inflight_levels(self):
        trial, s, _, sizes = self._fixture([UP]*7 + [DOWN]*2 + [LOCO]*2,
                                          [NATURAL]*3 + [NEAR, REF] + [NATURAL]*6)
        sizes.category[:9] = torch.tensor([1, 1, 0, 2, 3, 3, 2, 1, 3])
        sizes.slot[:9] = torch.tensor([4, 4, 0, 1, 5, 5, 1, 4, 5])
        s.loco_type[-1] = GROUND
        sizes.down_limited[8] = sizes.loco_adjusted[9] = True
        s.commands.requires_cross[5] = False
        s.level[:2] = 2  # Entry and height levels are independent of size.
        s.done.fill_(True)
        s.done[6] = False
        s.started[7] = False
        trial.timeout[7] = True
        s.recovered[[0, 1, 8]] = trial.success[[0, 1, 8]] = True
        trial.record(s.entry_command)
        sizes.sample(trial.a.ids[:2])
        sizes.category[:2] = 0  # Simulate auto-reset before metrics are consumed.
        log = trial.collect(s)
        self.assertEqual(sizes.levels, [1, 0])
        self.assertEqual(s.stats.heights.levels, [2, 2])
        self.assertEqual(log["V33C2/up/reset/count"], 7)
        self.assertEqual(log["V33C2/up/length/attempts"], 2)
        self.assertEqual(log["V33C2/up/eligible_attempts"], 2)
        self.assertEqual(log["V33C2/down/eligible_attempts"], 2)
        self.assertEqual(log["V33C2/down/last_window_success"], .5)
        self.assertEqual(log["V33C2/down/start_limited_fraction"], .5)
        self.assertEqual(log["V33C2/loco/reset/count"], 1)
        self.assertEqual(log["V33C2/loco/adjusted_fraction"], 1.)
        self.assertIn("V33B/up/height_level", log)
        s.done.zero_()
        s.done[6] = True
        trial.record(s.entry_command)
        log = trial.collect(s)
        self.assertEqual(log["V33C2/up/previous/attempts"], 1)
        self.assertEqual(log["V33C2/up/eligible_attempts"], 0)
        self.assertEqual(s.stats.state_dict()["size"]["levels"], [1, 0])

    @torch.inference_mode()
    def test_stop_motion_signed_yaw_and_unexpected_exit(self):
        trial, s, physical, sizes = self._fixture([UP]*3)
        z = trial.a.z
        no = z.bool()
        ref = SimpleNamespace(edge_errors=torch.zeros_like(s.entry_command))
        s.recovered.fill_(True)
        s.heading.fill_(math.radians(179))
        s.tick += 1
        s.stats.record_up(s, physical, s.up, no, ref, s.up, no, no, no, no, no)
        s.stats.record(s, s.up, no, no, z.new_zeros(3, 7), no, no, no, no, no, s.entry_command, z, z, no, z)
        trial.collect(s)
        s.post_ticks[:] = torch.tensor([60, 60, 10])
        s.heading.fill_(math.radians(-178))
        s.xy[0] += torch.tensor([.3, .4])
        s.done.fill_(True)
        wrong = torch.tensor([False, False, True])
        cmd = torch.zeros_like(s.entry_command)
        cmd[1, 2] = .5
        s.stats.record_up(s, physical, no, no, ref, no, ~wrong, ~wrong, no, wrong, no)
        s.stats.record(s, no, s.up, no, z.new_zeros(3, 7), ~wrong, no, wrong, no, no, cmd, z, z, no, z)
        sizes.sample(trial.a.ids)
        log = trial.collect(s)
        self.assertEqual(log["V33C2/up/post/stop_count"], 1)
        self.assertAlmostEqual(float(log["V33C2/up/post/stop_displacement_m"]), .5, places=5)
        self.assertAlmostEqual(float(log["V33C2/up/post/stop_signed_yaw_deg"]), 3., places=4)
        self.assertAlmostEqual(float(log["V33C2/up/post/unexpected_exit_rate"]), 1/3)
