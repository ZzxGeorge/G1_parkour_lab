"""CPU tests for compound skill commands, physical entry and frozen replay augmentation."""

import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch

from scripts.tests import test_v3_stage3 as v3
from instinct_rl.algorithms import ComposableV321PPO
from instinct_rl.algorithms.composable_v3_ppo import COMMAND
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, REF, UP, StartSampler, TransitionSettings
from instinct_rl.composable_parkour.v3_commands import MULTI, RESTART
from instinct_rl.composable_parkour.v31_replay import SuccessfulMotionReplay
from instinct_rl.composable_parkour.v321_arc import approach_geometry, arc_displacement
from instinct_rl.composable_parkour.v321_commands import (
    FORWARD_TURN, MIXED, PLAN_NAMES, V321CommandCfg, V321Commands, sample_yaw,
)
from instinct_rl.composable_parkour.v321_stage3 import V321Settings, V321State


class CompoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS)

    def setUp(self):
        torch.manual_seed(321)

    def test_tables_saturation_and_multi(self):
        n, cfg = 60000, V321CommandCfg()
        ids = torch.arange(n)
        up = ids % 2 == 0
        starts = StartSampler(TransitionSettings(), "cpu", .02).sample(
            torch.where(up, UP, DOWN), torch.tensor([2, 2]))
        s = NS(dt=.02, up=up, loco=torch.zeros_like(up), tick=ids*0, vx=starts.vx,
               core_duration=torch.where(up, 133, 50), trigger_distance=torch.where(up, .4, .2),
               start_distance=starts.distance, entry_command=torch.zeros(n, 3))
        p = V321Commands(cfg, s)
        planned = p.draw(ids, starts)
        p.reset(ids)
        for codes, expected in ((p.approach, cfg.approach_probs), (p.method[p.requires_cross], cfg.method_probs),
                                (p.kind[p.requires_cross], tuple(cfg.core_probs[k] for k in PLAN_NAMES))):
            torch.testing.assert_close(codes.bincount() / len(codes), torch.tensor(expected), atol=.008, rtol=0.)
        self.assertFalse(p.method[~p.requires_cross].any())
        self.assertTrue(p.method[p.approach == RESTART].any())
        torch.testing.assert_close(planned.yaw[starts.source == REF], starts.yaw[starts.source == REF])
        self.assertLessEqual(planned.lateral.abs().max(), cfg.path_half_width_m)
        self.assertTrue((planned.yaw.abs() < math.radians(51.)).all())
        self.assertTrue((p.switch_step < s.core_duration).all())
        multi = p.kind == MULTI
        self.assertTrue((p.switch_step[multi] < p.second_step[multi]).all())
        self.assertEqual(p.multi_kind[multi].unique().tolist(), [0, 1, 2, 3])
        for mode in (1, 2):
            rows = multi & (p.multi_kind == mode)
            torch.testing.assert_close(p.change[rows, :2], p.composite[rows, :2])
            torch.testing.assert_close(p.change[rows, 2], p.composite[rows, 2] * (1-mode))
        for values in (p.composite[p.method >= 2, 2], p.change[(p.kind == FORWARD_TURN) | (p.kind == MIXED), 2]):
            self.check_yaw(values)
        self.assertTrue((p.draw_counts[:, 1:] > 0).all())
        self.assertTrue((sample_yaw(torch.tensor([.4999, .5001]), cfg).abs() < .001).all())

    def check_yaw(self, values):
        for sign in (-1, 1):
            self.assertAlmostEqual((values == sign*1.57).float().mean().item(), .025, delta=.008)
        inner = values[values.abs() < 1.57]
        self.assertAlmostEqual(inner.abs().mean().item(), 1.57/2, delta=.04)

    def test_full_scale_probability_is_shared_between_signs(self):
        cfg = V321CommandCfg()
        self.assertEqual(cfg.yaw_full_scale_probability, .05)
        u = (torch.arange(10000) + .5) / 10000
        for p in (.05, .2, 0., 1.):
            cfg.yaw_full_scale_probability = p
            yaw = sample_yaw(u, cfg)
            for sign in (-1, 1):
                self.assertEqual((yaw == sign * cfg.yaw_limit).sum().item(), int(p * len(u) / 2))

    def test_inverse_arc_with_lateral_motion_prefix_and_shortening(self):
        cfg = V321CommandCfg()
        goal = torch.tensor([.05, -.1, .1, 0., -.15])
        cmd = torch.tensor([[.75, .2, 0.], [.8, .2, 1.57], [.8, -.2, -1.57],
                            [1.2, 0., 1.57], [.4, -.2, 1.57]])
        trigger = torch.full_like(goal, .20)
        starts = StartSampler(TransitionSettings(), "cpu", .02).sample(
            torch.full((5,), DOWN), torch.tensor([2, 2]))._replace(
                distance=torch.tensor([.7, .45, .45, 1.25, 1.8]), yaw=goal, lateral=goal*0)
        pose, join, shorter = approach_geometry(starts, trigger, cmd, torch.ones_like(goal, dtype=torch.bool),
                                                cfg, torch.full_like(goal, .5))
        self.assertTrue(shorter[-1])
        self.assertTrue((join[3:] > -pose.distance[3:]).all())
        torch.testing.assert_close(join[:3], -pose.distance[:3])
        vx, vy, w = cmd.T
        duration = (goal - pose.yaw) / w
        duration[0] = .5 / (vx[0]*goal[0].cos() - vy[0]*goal[0].sin())
        self.assertTrue((duration > 0.).all())
        y = pose.lateral + (join + pose.distance)*pose.yaw.tan()
        t = duration * torch.linspace(0., 1., 101)[:, None]
        x_arc, y_arc = arc_displacement(vx, vy, w, pose.yaw + w*t, t)
        self.assertTrue((x_arc.diff(dim=0) > 0).all())
        self.assertTrue(((y + y_arc).abs() <= cfg.path_half_width_m).all())
        torch.testing.assert_close(join + x_arc[-1], -trigger)
        torch.testing.assert_close(y + y_arc[-1], starts.lateral)

    def scene(self, perturb=False):
        a = v3.Trial([UP, DOWN, UP, LOCO])
        a.s.knees = a.s.wrists = a.s.feet
        cfg = v3.settings(v3=V321Settings(perturbation_enabled=perturb, perturbation_probability=1.),
                          entry_match_enabled=False)
        opt = cfg.v3.commands
        opt.approach_probs = (1., 0., 0., 0.)
        opt.method_probs = (0., 0., 1., 0.)
        opt.core_probs = {name: float(name == "hold") for name in PLAN_NAMES}
        data = NS(heading_w=torch.tensor([math.pi/2, 0., 0., 0.]), root_com_vel_w=torch.randn(4, 6))
        buf = NS(sample_group=a.task.group, cache=self.cache, link_of_interests=v3.LINKS,
                 terrain=NS(top=a.top, delta_h=a.z))
        t = a.task = V321State(buf, cfg, .02, a.task.limits, a.z, data, v3.environment_options(cfg))
        t.write_velocity = Mock()
        t.walk = lambda z, first, valid, **kw: (valid * 2., v3.rates(z, first, valid)[1])
        ref = t.reference
        data.joint_pos = ref.joints[ref.direction, ref.start].clone()
        a.s.root.copy_(ref.root[ref.direction, ref.start])
        a.s.root[:, 0] = -t.trigger_distance
        t.reset(a.ids, t.draw(a.ids), a.s.root, a.yaw)
        t.tick.fill_(50)
        return a

    @torch.inference_mode()
    def test_straight_prefix_arc_and_restart_share_one_plan(self):
        a = self.scene()
        t, p = a.task, a.task.commands
        p.cfg.approach_probs = (0., 0., 1., 0.)
        t.commands = p = V321Commands(p.cfg, t)
        t.sampler.starts.fill_(1.)  # NATURAL cumulative distribution
        starts = t.draw(a.ids)
        a.s.root[:, 0] = -starts.distance
        a.s.root[:, 1] = starts.lateral
        t.reset(a.ids, starts, a.s.root, starts.yaw)
        plan = p.composite.clone()
        self.assertFalse(t.skill_command()[0].any())
        t.tick.copy_(t.wait)
        self.assertGreater(t.skill_command()[0, 0], 0.)
        self.assertEqual(t.skill_command()[0, 2], 0.)
        a.s.root[0, 0] = torch.maximum(p.join_x[0], -p.cancel_distance[0])
        v3.V3StageTests.advance(a, t.skill_command())
        self.assertFalse(t.skill_command()[0].any())
        t.tick[0] = p.cancel_tick[0] + p.pause[0] - 1
        v3.V3StageTests.advance(a, t.skill_command())
        self.assertFalse(t.started[0])
        torch.testing.assert_close(t.skill_command()[0], plan[0])
        a.s.root[0, 0] = -t.trigger_distance[0]
        v3.V3StageTests.advance(a, t.skill_command())
        t.begin_action(t.skill_command())
        torch.testing.assert_close(t.entry_command[0], plan[0])

    @torch.inference_mode()
    def test_hold_partial_reset_and_one_world_velocity_write(self):
        for perturb in (False, True):
            a = self.scene(perturb)
            t = a.task
            rows = torch.tensor([0, 1, 3])
            if perturb:
                t.kick[:, 1:] = torch.tensor([.75, 0.])
            cmd = t.skill_command()
            self.assertTrue((cmd[:3, 2] != 0).all())
            t.begin_action(cmd, rows)
            t.begin_action(cmd, rows)
            if perturb:
                t.write_velocity.assert_called_once()
                args, kw = t.write_velocity.call_args
                self.assertEqual(kw["env_ids"].tolist(), [0, 1])
                delta = args[0] - t.robot_data.root_com_vel_w[:2]
                torch.testing.assert_close(delta, torch.tensor([[-.1, 0., 0., 0., 0., -.3],
                                                               [0., .1, 0., 0., 0., -.3]]))
            else:
                t.write_velocity.assert_not_called()
            torch.testing.assert_close(t.entry_motion[0, 1], -t.robot_data.root_com_vel_w[0, 0])
            t.core_ticks[:2] = 36
            reset = torch.tensor([2])
            t.reset(reset, t.draw(reset), a.s.root[reset], a.yaw[reset])
            torch.testing.assert_close(t.skill_command()[:2], cmd[:2])
            self.assertEqual(t.core_ticks.tolist(), [36, 36, 0, 0])
            self.assertEqual(t.core.tolist(), [True, True, False, False])

    @torch.inference_mode()
    def test_hand_then_turn_and_follow_last_issued_command(self):
        a = self.scene()
        t, p = a.task, a.task.commands
        p.composite[0, 2] = 0.
        p.method[0] = 0
        p.at_hand[0] = True
        p.kind[0] = FORWARD_TURN
        p.switch_step[0] = 40
        p.change[0] = torch.tensor([.8, 0., -1.57])
        a.s.hand_top[0, 0] = True
        v3.V3StageTests.advance(a, t.skill_command())
        self.assertEqual(t.entry_command[0, 2], 0.)
        self.assertEqual(p.switch_step[0], 1)
        torch.testing.assert_close(t.skill_command()[0], p.change[0])
        t.core_ticks[0], t.recovered[0] = 2, True
        p.second_step[0], p.change_after[0] = 2, 28
        torch.testing.assert_close(t.skill_command()[0], p.change[0])
        t.post_ticks[0] = 28
        self.assertFalse(t.skill_command()[0].any())

    def test_frozen_replay_tick_mask_and_command_only(self):
        alg = object.__new__(ComposableV321PPO)
        alg.stage = NS(v3=V321Settings(), dt=.02)
        alg.replay_counts = torch.zeros(4, dtype=torch.long)
        n = alg.replay_batch_size = 16384
        pool = alg.replay = SuccessfulMotionReplay(n, torch.tensor([0]), 134, frozen=True)
        pool.size = n
        pool.data.normal_()
        pool.data[:, COMMAND] = 0.
        pool.ticks.copy_(torch.arange(n) % 20 + 5)
        # Compare against the exact same stratified draw, including its float rounding.
        with torch.random.fork_rng(devices=[]):
            original, target, ticks = pool.sample(n)
        raw, labels = alg._replay_batch()
        augmented = raw[:, COMMAND].abs().sum(1) > 0
        eligible = ticks >= 10
        self.assertFalse(augmented[~eligible].any())
        self.assertTrue(augmented[ticks == 10].any())
        self.assertAlmostEqual(augmented[eligible].float().mean().item(), .5, delta=.02)
        self.check_yaw(raw[augmented, 529])
        self.assertFalse(pool.data[:, COMMAND].any())
        raw[:, COMMAND] = 0.
        torch.testing.assert_close(raw, original)
        torch.testing.assert_close(labels, target)
        alg.stage.v3.replay_augmentation_enabled = False
        self.assertFalse(alg._replay_batch()[0][:, COMMAND].any())
        self.assertEqual(alg.replay_counts[1], augmented.sum())
