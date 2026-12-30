"""Stage 5A decision boundaries, C.2 rewards and LOCO impulses, without Isaac Sim."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests import test_v33c2_training as c2
from instinct_rl.composable_parkour.depth_stage5a import DepthStage5AState, LocoPush, PushCfg, platform_clearance
from instinct_rl.composable_parkour.transition_sampling import DOWN, EDGE, GROUND, LOCO, PLATFORM, UP


class PushTests(unittest.TestCase):
    def test_four_sides_and_short_platform(self):
        xy = torch.tensor([[-.1, 0.], [-1.3, 0.], [-.7, .3], [-.7, -.2],
                           [-.7, .7], [-.36, 0.]])
        depth = torch.tensor([1.5] * 5 + [.713])
        span = torch.full_like(depth, 1.2)
        torch.testing.assert_close(platform_clearance(xy, depth, span), torch.tensor([.1, .2, .3, .4, -.1, .353]))

    def test_only_real_pushes_open_the_next_25_decisions(self):
        torch.manual_seed(8)
        tick = torch.zeros(8, dtype=torch.long)
        velocity = torch.randn(8, 6)
        stage = NS(
            tick=tick, group=torch.tensor([LOCO] * 6 + [UP, DOWN]),
            loco_type=torch.tensor([GROUND, PLATFORM, PLATFORM, PLATFORM, PLATFORM, EDGE, GROUND, PLATFORM]),
            depth=torch.tensor([3., 1., 1., .713, 3., 3., 3., 3.]), span=torch.ones(8) * 1.2,
            xy=torch.tensor([[1., 5.], [-.4, 0.], [-.39, 0.], [-.36, 0.],
                             [-.5, .3], [-.5, 0.], [-.5, 0.], [-.5, 0.]]),
            robot_data=NS(root_com_vel_w=velocity.clone()),
        )
        push = LocoPush(PushCfg(first_s=(2., 2.), interval_s=(5., 5.)), tick, .02)
        push.reset(torch.arange(8))
        writer = Mock()
        tick.fill_(99)
        push.before_physics(stage, writer)
        writer.assert_not_called()
        tick.add_(1)
        push.before_physics(stage, writer)
        writer.assert_called_once()
        self.assertEqual(writer.call_args.kwargs["env_ids"].tolist(), [0, 1])
        delta = writer.call_args.args[0] - velocity[:2]
        self.assertTrue((delta[:, :2].abs() <= torch.tensor([[.2], [.1]])).all())
        self.assertTrue(delta[:, :2].ne(0.).all())
        self.assertFalse(delta[:, 2:].any())
        torch.testing.assert_close(velocity, stage.robot_data.root_com_vel_w)
        self.assertFalse(push.exempt(tick).any())
        self.assertTrue((push.next_tick == 350).all())
        stage.xy[2, 0] = -.5  # Leaving the edge does not release a queued impulse.
        for k in range(1, 27):
            tick.add_(1)
            self.assertEqual(push.exempt(tick).tolist(), [k <= 25] * 2 + [False] * 6)
            push.before_physics(stage, writer)
        writer.assert_called_once()
        logs = push.metrics()
        self.assertEqual(logs["Stage5A/push/count"], 2)
        self.assertAlmostEqual(float(logs["Stage5A/push/masked_fraction"]), 50 / (28 * 8))
        self.assertEqual(push.metrics()["Stage5A/push/count"], 0)

    def test_independent_deadlines_and_partial_reset(self):
        tick = torch.zeros(256, dtype=torch.long)
        push = LocoPush(PushCfg(), tick, .02)
        ids = torch.arange(len(tick))
        push.reset(ids)
        self.assertTrue(((push.next_tick >= 100) & (push.next_tick <= 200)).all())
        self.assertGreater(push.next_tick.unique().numel(), 20)
        tick.copy_(push.next_tick)
        stage = NS(tick=tick, group=tick * LOCO, loco_type=tick * GROUND,
                   depth=torch.ones(256), span=torch.ones(256), xy=torch.zeros(256, 2),
                   robot_data=NS(root_com_vel_w=torch.zeros(256, 6)))
        push.before_physics(stage, Mock())
        delay = push.next_tick - tick
        self.assertTrue(((delay >= 250) & (delay <= 400)).all())
        self.assertGreater(delay.unique().numel(), 20)
        old = push.next_tick.clone()
        tick.add_(1)
        tick[::2] = 0
        push.reset(ids[::2])
        self.assertTrue((push.next_tick[::2] <= 200).all())
        self.assertTrue((push.last_tick[::2] == -1).all())
        self.assertTrue(push.exempt(tick)[1::2].all())
        torch.testing.assert_close(push.next_tick[1::2], old[1::2])
        disabled = LocoPush(PushCfg(enabled=False), tick, .02)
        disabled.reset(ids)
        writer = Mock()
        disabled.before_physics(stage, writer)
        writer.assert_not_called()
        self.assertFalse(disabled.exempt(tick).any())


class Stage5AStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c2.TrainingTests.setUpClass()

    @torch.inference_mode()
    def test_decision_snapshot_and_full_c2_reward_path(self):
        # Use C.2's real Climb58 motion buffer, command plans, terrain slots, tracking and event code.
        settings = c2.base.settings
        with patch.object(c2, "V33C2State", DepthStage5AState), patch.object(
            c2.base, "settings", side_effect=lambda **opts: settings(push=PushCfg(), **opts)
        ):
            s, buf, ids, _ = c2.TrainingTests().scene(20)
        self.assertEqual(s.group.bincount().tolist(), [8, 6, 6])
        self.assertEqual(s.stats.levels.tolist(), [2, 2])
        self.assertEqual(s.heights.levels, [2, 2])
        self.assertEqual(s.sizes.levels, [2, 2])
        self.assertEqual(len(s.v3.size.sizes), 16)
        a = c2.base.Trial(s.group.tolist())
        a.s.knees = a.s.wrists = a.s.feet
        a.s.unloaded.fill_(True)
        a.s.root[:, 0] = -s.trigger_distance
        a.s.top_load[s.down] = 150.
        starts = s.draw(ids)
        starts = starts._replace(loco_type=starts.loco_type.masked_fill(s.loco, GROUND))
        s.reset(ids, starts, a.s.root, a.yaw)
        s.walk = Mock(side_effect=lambda z, first, valid, **kw: c2.base.rates(z, first, valid))
        cmd = torch.zeros_like(s.entry_command)
        s.begin_action(cmd)
        approach = s.keep_context()
        self.assertFalse(approach[:, 1:].any())
        cmd[:, 0] = .8
        with patch.object(s.reference, "bc_diagnostics", side_effect=AssertionError("old BC was evaluated")):
            s.begin_action(cmd)
        trigger = s.keep_context()
        self.assertEqual(trigger.shape, (20, 4))
        torch.testing.assert_close(trigger[:, 0], s.group.float())
        torch.testing.assert_close(trigger[:, 1].bool(), ~s.loco)
        self.assertFalse(approach[:, 1].any())
        self.assertFalse(s.amp_gate[~s.loco].any())
        self.assertFalse(s.keep[:, 1].any())
        s.push.next_tick[s.loco] = 0  # Force a push after the trigger decision has been sampled.
        s.push.before_physics(s, Mock())
        self.assertFalse(s.keep_context()[:, 3].any())
        s.advance(a.s, buf.terrain.top, a.yaw, cmd, cmd, (a.z,) * 3)
        s.begin_action(cmd)
        recovery = s.keep_context()
        torch.testing.assert_close(recovery[:, 3].bool(), s.loco)
        a.s.root[s.up] = torch.tensor([.38, 0., .76])
        a.s.root[s.down] = torch.tensor([.25, 0., .17])
        a.s.feet[s.down, :, 0] = .25
        a.s.top_load[s.up] = 150.
        a.s.ground_load[s.down] = 150.
        s.double[~s.loco] = s.limits.steps - 1
        s.advance(a.s, buf.terrain.top, a.yaw, cmd, cmd, (a.z,) * 3)
        self.assertTrue(s.just_recovered[~s.loco].all())
        self.assertTrue((s.reward[~s.loco] >= 1.).all())
        self.assertEqual(s.walk.call_count, 2)
        self.assertTrue((s.tick == 2).all() and (s.core_ticks[~s.loco] == 2).all())
        s.begin_action(cmd)
        follow = s.keep_context()
        torch.testing.assert_close(recovery[:, :3], trigger[:, :3])
        self.assertFalse(follow[:, 1].any())
        torch.testing.assert_close(follow[:, 2].bool(), ~s.loco)
        s.sensor_metrics = lambda: {"Depth/alpha": .25}
        logs = s.metrics()
        self.assertAlmostEqual(float(logs["Transition/reward/recover"]), 12 / 40)
        self.assertGreater(float(logs["Transition/reward/tracking"]), 0.)
        self.assertEqual(logs["Depth/alpha"], .25)
        self.assertEqual(logs["Stage5A/push/count"], 8)
        reset = ids[s.loco][:1]
        s.reset(reset, s.draw(reset), a.s.root[reset], a.yaw[reset])
        self.assertEqual(s.keep_context()[:, 3].sum(), 7)
        self.assertEqual(follow[:, 3].sum(), 8)


if __name__ == "__main__":
    unittest.main()
