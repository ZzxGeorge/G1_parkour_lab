"""CPU transitions. Scripted physical samples stand in for outgoing simulation steps."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.transition_match import EdgeState
from instinct_rl.composable_parkour.transition_sampling import (
    DOWN, EDGE, LEFT, LOCO, NATURAL, REF, RIGHT, STOP, UP, WALK, TransitionSettings,
    fixed_groups, platform_command,
)
from instinct_rl.composable_parkour.transition_stage3 import TransitionState


class Trial:
    def __init__(self, groups, post=None, source=None):
        n = len(groups)
        self.task = task = TransitionState(torch.tensor(groups), TransitionSettings(), .02)
        self.ids = torch.arange(n)
        self.start = task.draw(self.ids)._replace(
            post=torch.tensor(post or [WALK]*n), wait=torch.zeros(n, dtype=torch.long),
            vx=torch.full((n,), .8), source=torch.tensor(source or [NATURAL]*n),
            loco_type=torch.full((n,), EDGE))
        self.z = torch.zeros(n)
        self.top = self.z + .585843
        self.yaw = self.z.clone()
        root = torch.zeros(n, 3)
        root[:, 0] = torch.where(task.up, -2., -1.5)
        root[:, 2] = .7585 - task.up * self.top
        feet = torch.zeros(n, 2, 3)
        f = torch.zeros(n, 2)
        self.s = EdgeState(root, torch.zeros_like(root), feet, torch.zeros_like(feet),
                           torch.tensor([[0., 0., -1.]]).repeat(n, 1), self.z + .7585,
                           f - 1, f.clone(), f.clone(), f.bool(), f.bool(), ~task.loco, self.z.clone())
        task.reset(self.ids, self.start, root, self.yaw)

    def step(self, score=0.):
        t = self.task
        cmd = t.skill_command().masked_fill(t.loco[:, None], 0.)
        t.advance(self.s, self.top, self.yaw, cmd, cmd, self.z + score,
                  ~t.loco, (self.z, self.z, self.z))
        return cmd


class TransitionTests(unittest.TestCase):
    def test_distribution_and_safe_tangent(self):
        ids = torch.arange(2000)
        groups = fixed_groups(ids, (.20, .35, .45))
        self.assertEqual(groups.bincount().tolist(), [400, 700, 900])
        t = TransitionState(groups, TransitionSettings(fixed_levels=(1, 2)), .02)
        draw = t.draw(ids)
        natural = (draw.source == NATURAL) & ~t.loco
        self.assertTrue((draw.level[t.down] == 2).all() and (draw.level[t.up] == 1).all())
        self.assertTrue(((draw.wait[natural] >= 15) & (draw.wait[natural] <= 30)).all())
        self.assertEqual(draw.wait[~natural].sum(), 0)
        yaw = torch.linspace(-math.pi, math.pi, 101)
        plan = torch.tensor([[1., .6, 0.]]).repeat(len(yaw), 1)
        xy = torch.tensor([[-.48, .96]]).repeat(len(yaw), 1)
        vx, vy, _ = platform_command(plan, xy, yaw, torch.ones_like(yaw), .34, yaw > 0.).unbind(1)
        nx, ny = vx*yaw.cos() - vy*yaw.sin(), vy*yaw.cos() + vx*yaw.sin()
        self.assertLess(float(nx[yaw > 0].abs().max()), 1e-6)
        self.assertLessEqual(float(nx.max()), .14001)
        self.assertLessEqual(float(ny.max()), .20001)

    @torch.inference_mode()
    def test_reentry_and_partial_reset(self):
        a = Trial([UP, UP, LOCO], source=[NATURAL, REF, NATURAL])
        t, s = a.task, a.s
        s.root[:, 0] = -.84
        a.step(.2)
        self.assertEqual(t.entered.tolist(), [True, True, False])
        self.assertFalse(t.keep.any())
        self.assertAlmostEqual(float(t.metrics()["Transition/reward/match"]), 0.)
        a.step(.5)
        self.assertAlmostEqual(float(t.metrics()["Transition/reward/match"]), .30, places=5)
        s.root[:, 0] = -1.3
        a.step(.8)
        s.root[:, 0] = -.84
        a.step(.5)
        self.assertEqual(t.metrics()["Transition/reward/match"], 0.)
        s.hand_top[:, 0] = True
        s.unloaded.fill_(False)
        a.step()
        a.step()
        self.assertEqual(t.keep.tolist(), [[0., 0.], [0., 1.], [0., 0.]])
        self.assertAlmostEqual(float(t.metrics()["Transition/reward/touch"]), 1./6, places=6)
        t.reset(a.ids[1:], type(a.start)(*(x[1:] for x in a.start)), s.root[1:], a.yaw[1:])
        self.assertEqual(t.tick.tolist(), [6, 0, 0])
        self.assertEqual(t.touched.tolist(), [True, False, False])
        self.assertAlmostEqual(t.best_match[0].item(), .5)
        self.assertAlmostEqual(t.skill_command()[0, 0].item(), .8)

    @torch.inference_mode()
    def test_ascent_commands_and_failure_priority(self):
        a = Trial([UP]*4, post=[STOP, LEFT, RIGHT, WALK])
        t, s = a.task, a.s
        s.root[:, 0] = .4
        s.root[:, 2] = .76
        s.top_load.fill_(150.)
        t.tick.copy_(t.deadline - 3)
        for _ in range(3):
            self.assertTrue((a.step()[:, 0] == .8).all())
        self.assertFalse(t.done.any())
        self.assertTrue(t.recovered.all())
        torch.testing.assert_close(t.skill_command(), torch.tensor([[0., 0., 0.], [0., 0., 1.],
                                                                   [0., 0., -1.], [.8, 0., 0.]]))
        self.assertAlmostEqual(t.metrics()["Transition/reward/recover"].item(), 1.)
        for i in range(90):
            a.yaw += t.skill_command()[:, 2] * .02
            s.root[3, 0] += .016
            if i == 59:
                s.body_force[3] = 100.
            a.step()
            if i == 59:
                self.assertEqual(t.done.tolist(), [True, False, False, True])
                self.assertGreater(t.reward[0], 4.)
                self.assertLess(t.reward[3], -4.)
                # Replace only the two finished episodes, as the simulator would.
                ids = torch.tensor([0, 3])
                s.body_force.zero_()
                s.top_load[ids] = 0.
                t.reset(ids, type(a.start)(*(x[ids] for x in a.start)), s.root[ids], a.yaw[ids])
        stats = t.metrics()
        self.assertEqual(stats["Transition/up/natural/attempts"], 4)
        self.assertEqual(stats["Transition/up/natural/success_rate"], .75)
        self.assertEqual(stats["Transition/post/right/turn_90_rate"], 1)
        self.assertEqual(stats["Transition/post/left/success_rate"], 1)

    @torch.inference_mode()
    def test_descent_requires_support_exit_and_recovery(self):
        a = Trial([DOWN]*3)
        t, s = a.task, a.s
        s.root[:, 0] = -.5
        s.top_load[:2, 1] = 220.
        a.step()
        s.toe_x[:, 0] = .1
        a.step()
        s.root[:, 0] = .1
        a.step()
        s.top_load.zero_()
        s.root[:, 2] = .17
        s.feet[..., 0] = .18
        for i in range(68):
            s.root[:, 0] += .016
            s.ground_load.zero_()
            s.ground_load[0, i % 2] = 200.
            if i >= 20:
                s.ground_load[1:] = 140.
            a.step()
        self.assertEqual(t.jumped.tolist(), [False, True, False])
        self.assertEqual(t.recovered.tolist(), [True, False, False])
        self.assertEqual(t.done.tolist(), [True, False, False])
        stats = t.metrics()
        self.assertEqual(stats["Transition/down/natural/success_rate"], 1.)
        self.assertAlmostEqual(stats["Transition/down/natural/landing_to_load_s"].item(), .14)
        self.assertAlmostEqual(t.skill_command()[0, 0].item(), .8)


if __name__ == "__main__":
    unittest.main()
