"""CPU-only Stage 3A curriculum and outgoing-snapshot accounting."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.transition_metrics import TransitionMetrics


def samples(groups, successes):
    group = torch.tensor(groups)
    success = torch.tensor(successes, dtype=torch.bool)
    zeros = torch.zeros_like(group)
    row = dict(group=group, completed=success, reached=success, recovered=success, crossed=success, touched=success,
               entry_support=torch.stack((success, ~success), dim=1), entered=group > 0,
               error_xy=zeros.float() + .2, error_yaw=zeros.float() + .1, entry_vx=zeros.float() + .8,
               entry_distance=zeros.float() + .86, yaw_delta=zeros.float())
    row.update({key: zeros.clone() for key in ("level", "source", "post", "loco_type", "lead")})
    row.update({key: zeros.bool() for key in ("fall", "wrong_edge", "timeout", "hand", "knee", "released", "jumped")})
    row.update(delay_to_load=zeros.float(), post_active=success)
    return row, group >= 0


class TransitionMetricsTests(unittest.TestCase):
    def test_warmup_sources_partial_window_and_resume(self):
        meter = TransitionMetrics("cpu", window=4)
        row, done = samples([1, 1, 1, 1, 2, 2, 2, 2, 0], [1] * 9)
        meter.record(row, done)
        meter.finish_rollout(warmup=True)
        self.assertEqual(meter.windows, [0, 0])
        row["source"][6:8] = torch.tensor([1, 2])
        meter.record(row, done)
        # Auto-reset replaces the outgoing labels before the PPO update.
        row["source"].fill_(2)
        meter.finish_rollout(warmup=False)
        self.assertEqual(meter.levels.tolist(), [1, 0])
        self.assertEqual(meter.attempts, [0, 2])
        self.assertIsNone(meter.selection())
        self.assertEqual(meter.metrics()["Transition/down/natural/attempts"], 2)
        self.assertEqual(meter.metrics()["Transition/down/ref/attempts"], 1)

        resumed = TransitionMetrics("cpu", window=4)
        resumed.load_state_dict(meter.state_dict())
        # Four late level-0 ascents cannot promote level 1. A fall at the
        # completion tick and an early timeout both count as failed descents.
        row, done = samples([1, 1, 1, 1, 2, 2, 0], [1, 1, 1, 1, 1, 0, 0])
        row["fall"][4], row["timeout"][5] = True, True
        row["error_xy"][-1] = .4
        resumed.record(row, done)
        resumed.finish_rollout(warmup=False)
        self.assertEqual(resumed.levels.tolist(), [1, 1])
        up, down, flat = resumed.selection()
        self.assertEqual((up, down), (1., .5))
        self.assertAlmostEqual(flat, .3)
        stats = resumed.metrics()
        self.assertEqual(stats["Transition/down/natural/success_rate"], 0.)
        self.assertEqual(stats["Transition/down/natural/refusal_rate"], .5)
        self.assertEqual(stats["Transition/down/natural/fall_rate"], .5)

    def test_window_boundaries_fixed_levels_and_published_turns(self):
        meter = TransitionMetrics("cpu", window=2, fixed=(-1, 2))
        row, done = samples([1, 1, 1, 1, 2, 2, 0], [0, 0, 1, 1, 1, 1, 0])
        row["level"][4:6] = 2
        row["post"][:4] = torch.tensor([2, 3, 2, 3])
        row["yaw_delta"][:4] = torch.tensor([0., 0., math.pi / 2, -math.pi / 3])
        meter.record(row, done)
        meter.finish_rollout(warmup=False)
        self.assertEqual(meter.windows, [2, 1])
        self.assertEqual(meter.levels.tolist(), [1, 2])
        self.assertEqual(meter.selection()[:2], (1., 1.))
        stats = meter.metrics()
        self.assertEqual(stats["Transition/up/natural/success_rate"], .5)
        self.assertEqual(stats["Transition/post/left/attempts"], 1)
        self.assertEqual(stats["Transition/post/left/turn_90_rate"], 1)
        self.assertEqual(stats["Transition/post/right/turn_90_rate"], 0)
        self.assertAlmostEqual(float(stats["Transition/post/right/yaw_deg"]), -60., places=4)

        # A new final-level window keeps updating without another promotion.
        done[:4] = False
        meter.record(row, done)
        meter.finish_rollout(warmup=False)
        self.assertEqual(meter.windows, [2, 2])
        self.assertIsNone(meter.selection())
        self.assertEqual(meter.metrics()["Transition/up/natural/attempts"], 0)


if __name__ == "__main__":
    unittest.main()
