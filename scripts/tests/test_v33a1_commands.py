"""V3.3-A.1 Ground opening distributions and timing on Isaac's CPU command shim."""

import importlib.util
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v32_commands as v32
from instinct_rl.composable_parkour.transition_sampling import DOWN, EDGE, GROUND, LOCO, PLATFORM, UP
from instinct_rl.composable_parkour.v33a1_commands import LongStraightCfg


class GroundStartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = v32.command_module()
        path = v32.v3.ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/composable_v33a1_velocity.py"
        spec = importlib.util.spec_from_file_location("stage3.composable_v33a1_velocity", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"stage3.composable_v32_velocity": cls.base,
                                      "isaaclab.utils": NS(configclass=lambda x: x)}):
            spec.loader.exec_module(module)
        cls.module = NS(V32CommandsCfg=module.V33A1CommandsCfg)

    def setUp(self):
        torch.manual_seed(331)

    def make(self, n, cfg, **options):
        stage = v32.make_term(self.base, n, **options).stage
        stage.v3.long_straight = cfg
        stage.segment_changed = torch.zeros_like(stage.loco)
        return v32.make_term(self.module, n, stage)

    def test_ground_draws_velocities_and_consumed_counts(self):
        opt = LongStraightCfg()
        term = self.make(100000, opt)
        s = term.stage
        term.reset()  # the first wrapper draw is never consumed
        special = (term.sequence < 0) & (term.segment >= 0)
        turn = special & (term.segment == 0)
        pure = special & ~turn
        x, y, w = term.vel_command_b.unbind(1)
        self.assertTrue((y[special] == 0).all() and (w[pure] == 0).all())
        self.assertTrue(((x[pure] >= .4) & (x[pure] <= 1.2)).all())
        self.assertTrue(((w[turn].abs() >= .3) & (w[turn].abs() <= 1.57)).all())
        self.assertGreater(w[turn].max(), 1.56)
        self.assertLess(w[turn].min(), -1.56)
        self.assertAlmostEqual((w[turn] > 0).float().mean().item(), .5, delta=.02)
        self.assertAlmostEqual((x[turn] > 0).float().mean().item(), .5, delta=.02)
        for speed in opt.anchors:
            self.assertAlmostEqual((x[pure] == speed).float().mean().item(), .125, delta=.01)
        for mask, lo, hi in ((pure, 300, 600), (turn, 50, 100)):
            count = term.duration_steps[mask]
            self.assertTrue(((count >= lo) & (count <= hi)).all())
        self.assertAlmostEqual((term.sequence[~special] >= 0).float().mean().item(), .25, delta=.01)
        s.tick.add_(1)
        s.command_stats.record_step(s.done, s.done)
        stats = s.command_stats.rollout_metrics()
        self.assertEqual(stats["V33A1/ground_start_count"], 100000)
        self.assertAlmostEqual(stats["V33A1/long_straight_sample_fraction"].item(), .2, delta=.005)
        self.assertAlmostEqual(stats["V33A1/turn_to_straight_sample_fraction"].item(), .1, delta=.005)
        self.assertEqual(stats["V32/commands/ordinary_count"], (term.segment < 0).sum())
        self.assertEqual(s.command_stats.rollout_metrics()["V33A1/ground_start_count"], 0)
        self.assertEqual(stats["V32/commands/sent_count"], 100000)

    def test_timing_and_repeated_old_sequences(self):
        cfg = LongStraightCfg(probabilities=(0., 0., 1.), turn_s=(.04, .04), duration_s=(.08, .08),
                              forward_turn_fraction=1.)
        term = self.make(5, cfg, sequence_fraction=1., repeat_fraction=1.,
                         sequence_probabilities=(0., 0., 0., 1., 0.), turn_segment_s=(.04, .04))
        s = term.stage
        s.deadline.fill_(20)
        initial = term.vel_command_b.clone()
        for i in range(19):
            if i < 2:
                torch.testing.assert_close(term.vel_command_b, initial)
                self.assertTrue((term.group == 8).all())
            elif i < 6:
                torch.testing.assert_close(term.vel_command_b[:, 0], initial[:, 0])
                self.assertFalse(term.vel_command_b[:, 1:].any())
            elif i < 18:
                self.assertTrue((term.sequence == 3).all())
                self.assertTrue((term.segment == ((i-6)//2) % 3).all())
            else:
                self.assertTrue((term.segment == -1).all())
            self.assertTrue((s.segment_changed == (i in (0, 2, 6, 8, 10, 12, 14, 16, 18))).all())
            s.segment_changed.zero_()
            term._publish(slice(None))
            self.assertFalse(s.segment_changed.any())
            s.tick.add_(1)
            term._env.common_step_counter += 1
            term.compute(.02)

    def test_surface_isolation_and_remaining_time(self):
        cfg = LongStraightCfg(probabilities=(0., 0., 1.))
        term = self.make(8, cfg, sequence_fraction=0., repeat_fraction=0.)
        s = term.stage
        s.loco_type[:3] = torch.tensor([PLATFORM, EDGE, GROUND])
        s.group[3:5] = torch.tensor([UP, DOWN])
        s.loco.copy_(s.group == LOCO)
        s.deadline[5:] = torch.tensor([349, 350, 410])
        s.segment_changed.zero_()
        term._env.common_step_counter += 1
        ids = torch.tensor([0, 1, 3, 4, 5, 6, 7])
        term.reset(ids)
        term.compute(.02)
        self.assertEqual(term.segment.tolist(), [-1, -1, 0, -1, -1, -1, 0, 0])
        self.assertEqual(term.age_steps.tolist(), [0, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(s.segment_changed.tolist(), [True, True, False, False, False, True, True, True])
        self.assertTrue(((term.time_left[:2] >= .8) & (term.time_left[:2] <= 1.3)).all())
        torch.testing.assert_close(term.vel_command_b[3:5], s.skill_command()[3:5])
        self.assertEqual(term.duration_steps[6], 50)
        self.assertEqual(term._next_ticks[6], 300)
        self.assertLessEqual(term.duration_steps[7] + term._next_ticks[7], s.deadline[7])
