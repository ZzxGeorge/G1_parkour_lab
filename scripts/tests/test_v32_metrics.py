"""Outgoing command exposure, turn windows and descent recovery for V3.2."""

from types import SimpleNamespace as NS
import unittest

import torch

from scripts.tests import test_v31_metrics as v31
from instinct_rl.composable_parkour.transition_sampling import EDGE, GROUND, PLATFORM, NATURAL, REF, TransitionSettings
from instinct_rl.composable_parkour.v32_metrics import V32Metrics


class V32MetricTests(unittest.TestCase):
    def setUp(self):
        self.stats = V32Metrics("cpu", TransitionSettings(), .02)
        self.stage = NS(loco=torch.tensor([True, True, True, True, False]),
                        loco_type=torch.tensor([GROUND, GROUND, PLATFORM, EDGE, GROUND]),
                        tick=torch.zeros(5, dtype=torch.long), done=torch.zeros(5, dtype=torch.bool),
                        v3=NS(walk_bc=NS(fast_vx=1., turn_vx=.4, turn_wz=.35)))
        self.cmd = torch.tensor([[.8, 0., 0.], [1., 0., 0.], [1., 0., 1.], [1., 0., 1.], [1., 0., 1.]])
        self.signals = dict(loaded=torch.ones(5, dtype=torch.bool), tilt=torch.full((5,), 12.),
                            slide=torch.full((5,), .12))
        self.fall = torch.zeros(5, dtype=torch.bool)

    def step(self):
        self.stage.tick += 1
        self.stats.record_locomotion(self.stage, self.cmd, torch.full((5,), .1), torch.full((5,), .2),
                                     self.signals, self.fall)

    def finish(self):
        self.stats.finish_rollout(False)
        return self.stats.metrics()

    def test_exposure_successive_mixed_resets_and_fall_denominators(self):
        self.stage.tick[:] = torch.tensor([799, 21, 399, 141, 333])
        self.stage.done.fill_(True)
        self.fall[[1, 3, 4]] = True
        self.step()
        self.stats.reset(slice(None))
        self.stage.loco_type[0] = PLATFORM
        self.stage.tick.zero_()
        self.stage.done.zero_()
        self.fall.zero_()
        self.step()
        logs = self.finish()
        self.assertEqual(logs["V32/loco/ground/steps"], 3.)
        self.assertEqual(logs["V32/loco/ground/episode_s"], (16. + .44) / 2)
        self.assertEqual(logs["V32/loco/platform/episode_s"], 8.)
        self.assertEqual(logs["V32/loco/platform/step_fraction"], 3/8)
        self.assertEqual(logs["V32/loco/edge/step_fraction"], 1/4)
        self.assertEqual(logs["V32/stability/turn/samples"], 0.)
        self.assertEqual(logs["V32/stability/forward/samples"], 1.)
        prefix = "V32/stability/fast_forward/"
        self.assertEqual(logs[prefix + "samples"], 2.)
        self.assertEqual(logs[prefix + "falls"], 1.)
        self.assertEqual(logs[prefix + "falls_per_1000s"], 1000 / .04)
        self.assertEqual(logs[prefix + "tilt_deg"], 12.)
        self.assertAlmostEqual(logs[prefix + "error_xy_mps"], .1)
        self.assertAlmostEqual(logs[prefix + "error_yaw_rad_s"], .2)

    def test_entry_reversal_partial_reset_and_rollout_boundary(self):
        self.step()
        self.cmd[:2] = torch.tensor([.4, 0., .35])
        for _ in range(24):
            self.step()
        first = self.finish()
        self.assertEqual(first["V32/stability/turn_entry/samples"], 48.)
        self.assertEqual(first["V32/loco/ground/turn_switches_per_1000_steps"], 40.)
        self.cmd[:2, 2] = 1.  # same direction on the 25th step
        self.step()
        self.stats.reset(torch.tensor([0]))
        self.stage.tick[0] = 0
        self.signals["loaded"][1] = False
        self.step()  # first row reset, second sustained
        self.cmd[1, 2] = -1.
        self.step()  # second row reverses
        logs = self.finish()
        self.assertEqual(logs["V32/stability/turn_entry/samples"], 5.)
        self.assertEqual(logs["V32/stability/turn_sustained/samples"], 1.)
        self.assertEqual(logs["V32/stability/turn/samples"], 6.)
        self.assertNotIn("V32/stability/turn_sustained/slide_mps", logs)
        self.assertAlmostEqual(logs["V32/stability/turn/slide_mps"], .12)
        self.assertEqual(logs["V32/loco/ground/turn_switches_per_1000_steps"], 1000/6)

    def test_down_uses_same_post_failures_as_up(self):
        fixture = v31.AscentMetricsTests()
        s, _ = fixture.batch([NATURAL] * 7 + [REF])
        fixture.stats = self.stats
        s.down = torch.tensor([True] * 6 + [False, True])
        s.up = ~s.down
        s.done.fill_(True)
        s.recovered[:7] = True
        fixture.flags["finish"][:4] = True
        fixture.flags["completed"][0] = True
        fixture.flags["fall"][4] = True
        fixture.flags["wrong"][4:6] = True
        s.valid_tail[:4] = torch.tensor([13, 12, 13, 12])
        s.response_ticks[:4] = torch.tensor([13, 13, 12, 12])
        fixture.record()
        logs = self.finish()
        self.assertEqual(logs["V31/up/natural/post_episodes"], 1.)
        self.assertEqual(logs["V32/down/ref/post_episodes"], 0.)
        prefix = "V32/down/natural/"
        self.assertEqual(logs[prefix + "post_episodes"], 6.)
        self.assertEqual(logs[prefix + "post_support_failure_rate"], 2/6)
        self.assertEqual(logs[prefix + "post_response_failure_rate"], 2/6)
        self.assertEqual(logs[prefix + "post_both_failure_rate"], 1/6)
        self.assertEqual(logs[prefix + "post_fall_rate"], 1/6)
        self.assertEqual(logs[prefix + "post_wrong_edge_rate"], 1/6)


if __name__ == "__main__":
    unittest.main()
