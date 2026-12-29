"""CPU checks of the actual 50 Hz clock, world coordinates and V3.2.1 mode gates."""

import math
from types import SimpleNamespace as NS
import unittest

import torch

from scripts.tests import test_v3_stage3 as v3
from instinct_rl.composable_parkour.transition_sampling import EDGE, GROUND, LOCO, PLATFORM, UP, DOWN
from instinct_rl.composable_parkour.v33a1_drift import DriftCfg, HeadingDrift
from instinct_rl.composable_parkour.v33a1_stage3 import V33A1Settings, V33A1State


def forward(n):
    return torch.tensor([[.8, 0., 0.]]).repeat(n, 1)


class HeadingTests(unittest.TestCase):
    def test_wrap_both_directions_and_first_eligible_steps_across_rollouts(self):
        sign = torch.tensor([1., -1.])
        d = HeadingDrift(DriftCfg(), .02, sign)
        xy = torch.zeros(2, 2)
        walk = sign.bool()
        d.reset(torch.arange(2), sign * math.radians(179), xy)
        for k in range(1, 101):
            yaw = sign * math.radians((179 + .1*k + 180) % 360 - 180)
            p = d.step(forward(2), walk, ~walk, yaw, xy, sign * math.radians(5))
            if k < 50:
                self.assertFalse(p.any())
            else:
                torch.testing.assert_close(p[0], torch.full((2,), -.25*.02*(1-math.exp(-1))))
            if k < 100:
                self.assertFalse(p[1].any())
            if k in (24, 48):
                self.assertEqual(d.metrics()["V33A1/heading_drift_1s_samples"], 0)
        torch.testing.assert_close(p[1], torch.full((2,), -.005*(1-math.exp(-(10/8)**2))))
        m = d.metrics()
        self.assertEqual(m["V33A1/heading_drift_1s_samples"], 102)
        self.assertEqual(m["V33A1/heading_drift_2s_samples"], 2)
        self.assertNotIn("V33A1/heading_drift_5s_deg", m)
        self.assertAlmostEqual(m["V33A1/heading_drift_2s_deg"], 10., places=3)
        self.assertAlmostEqual(m["V33A1/signed_heading_drift_deg"], 0.)
        self.assertAlmostEqual(m["V33A1/mean_signed_yaw_rate"], 0.)
        self.assertAlmostEqual(m["V33A1/mean_abs_yaw_rate"], math.radians(5), places=6)

    def test_resample_even_same_speed_partial_reset_and_thresholds(self):
        cmd = torch.tensor([[.3, .05, 0.], [1., -.05, 0.], [.5, 0., 0.], [.5, 0., 0.],
                            [.299, 0., 0.], [.8, .051, 0.], [.8, 0., -1.e-6], [.8, 0., 1.e-6],
                            [-.3, 0., 0.], [0., 0., 0.]])
        n = len(cmd)
        d = HeadingDrift(DriftCfg(windows_s=(.04, .08)), .02, torch.zeros(n))
        xy = torch.zeros(n, 2)
        walk = torch.ones(n, dtype=torch.bool)
        changed = ~walk
        for i in range(1, 5):
            if i == 4:
                changed[0] = True
                d.reset([1], torch.tensor([-2.]), xy[:1])
                walk[2] = False
            p = d.step(cmd, walk, changed, torch.full((n,), i*.01), xy, torch.ones(n))
        self.assertEqual(d.age.tolist(), [1, 1, 0, 4, 0, 0, 0, 0, 0, 0])
        self.assertEqual((p < 0).sum(1).tolist(), [1, 1])
        d.cfg.enabled = False
        self.assertFalse(d.step(cmd, walk, ~walk, torch.ones(n), xy, torch.ones(n)).any())

    def test_long_unwrapped_diagnostics_actual_distance_interpolation_and_no_recount(self):
        d = HeadingDrift(DriftCfg(), .02, torch.zeros(1))
        angle = torch.tensor([math.pi/2])
        d.reset([0], angle, torch.tensor([[10., -1.]]))
        valid = torch.tensor([True])
        for i in range(1, 502):
            x = [6., 11., 2., 12.][min(i-1, 3)]
            yaw = angle + (i % 50) * math.tau / 50
            p = d.step(forward(1), valid, ~valid, yaw, torch.tensor([[10.-x*.1, -1.+x]]), torch.tensor([math.tau]))
        self.assertLess(p.abs().max().item(), 1.e-7)
        m = d.metrics()
        self.assertEqual(m["V33A1/heading_drift_10s_samples"], 2)
        self.assertAlmostEqual(m["V33A1/heading_drift_10s_deg"], 3600., delta=.05)
        for x in (5, 10):
            self.assertEqual(m[f"V33A1/lateral_deviation_{x}m_samples"], 1)
            self.assertAlmostEqual(m[f"V33A1/signed_lateral_deviation_{x}m"], x*.1, places=5)

    @torch.inference_mode()
    def test_actual_stage_reward_ground_platform_edge_approach_core_and_post(self):
        a = v3.Trial([LOCO, LOCO, LOCO, UP, UP, DOWN, UP])
        n = len(a.ids)
        a.s.unloaded.fill_(True)
        a.s.knees = a.s.wrists = a.s.feet
        cfg = v3.settings(v3=V33A1Settings(drift=DriftCfg(windows_s=(.02, .04))), entry_match_enabled=False)
        buf = NS(sample_group=a.task.group, cache=v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS),
                 link_of_interests=v3.LINKS, terrain=NS(top=a.top, delta_h=a.z))
        data = NS(heading_w=a.z.clone(), root_link_pos_w=torch.zeros(n, 3), root_com_vel_w=torch.zeros(n, 6))
        t = a.task = V33A1State(buf, cfg, .02, a.task.limits, a.z, data, v3.environment_options(cfg))
        t.walk = lambda z, first, valid, **kw: (valid * 2., v3.rates(z, first, valid)[1])
        ref = t.reference
        data.joint_pos = ref.joints[ref.direction, ref.start].clone()
        a.s.root.copy_(ref.root[ref.direction, ref.start])
        a.s.root[:, 0] = -1.
        a.s.root[4:6, 0] = -t.trigger_distance[4:6]
        t.reset(a.ids, t.draw(a.ids), a.s.root, a.yaw)
        t.loco_type[:3] = torch.tensor([GROUND, PLATFORM, EDGE])
        t.started[6] = t.recovered[6] = True
        cmd = forward(n)
        for i in range(2):
            cmd[:2, 0] += .01  # ground change vs. platform reprojection
            data.heading_w.add_(math.radians(5))  # edge-relative test heading stays zero
            v3.V3StageTests.advance(a, cmd)
        self.assertEqual(t.drift.age.tolist(), [1, 2, 0, 2, 0, 0, 2])
        baseline = .7 * .02 * 2.
        self.assertAlmostEqual(t.reward[2].item(), baseline)
        self.assertAlmostEqual(t.reward[0].item(), baseline - .005*(1-math.exp(-1)))
        self.assertLess(t.reward[1].item(), t.reward[0].item())
        self.assertEqual(t.metrics()["V33A1/heading_drift_0.04s_samples"], 3)
