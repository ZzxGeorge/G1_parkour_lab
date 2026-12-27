"""Synthetic outgoing contacts and post-recovery windows for Stage 3 V3.1."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.transition_sampling import NATURAL, NEAR, REF, TransitionSettings
from instinct_rl.composable_parkour.v31_metrics import V31Metrics


class AscentMetricsTests(unittest.TestCase):
    def batch(self, sources):
        n = len(sources)
        z = torch.zeros(n, dtype=torch.bool)
        self.stats = V31Metrics("cpu", TransitionSettings(), .02)
        self.stage = NS(source=torch.tensor(sources), up=~z, started=~z, done=z.clone(), recovered=z.clone(),
                        tick=z.long(), limits=NS(min_foot_n=50.), commands=NS(requires_cross=~z),
                        tail=25, valid_tail=z.long(), response_ticks=z.long())
        self.state = NS(hand_top=torch.zeros(n, 2, dtype=torch.bool),
                        knee_top=torch.zeros(n, 2, dtype=torch.bool), top_load=torch.zeros(n, 2))
        self.ref = NS(edge_errors=torch.zeros(n, 3))
        self.flags = {key: z.clone() for key in ("tracked", "recover", "finish", "completed",
                                                "fall", "wrong", "core_timeout")}
        return self.stage, self.state

    def record(self):
        s = self.stage
        s.tick += 1
        self.stats.record_up(s, self.state, s.started & ~s.recovered, ref=self.ref, **self.flags)

    def finish(self):
        self.stats.finish_rollout(warmup=False)
        return self.stats.metrics()

    def test_contacts_require_order_and_survive_rollout_but_not_reset(self):
        s, p = self.batch([NATURAL, NATURAL, NEAR, REF, REF, REF, REF])
        s.up[4], s.started[5], s.commands.requires_cross[6] = False, False, False
        p.hand_top[[0, 2, 3], 0] = True
        p.knee_top[1, 1] = True
        p.top_load[0, 1] = 49.
        self.flags["tracked"][[0, 1, 4]] = True
        self.ref.edge_errors[0] = torch.tensor([.2, .4, .6])
        self.ref.edge_errors[4] = torch.nan  # DOWN is excluded
        self.record()
        logs = self.finish()
        self.assertAlmostEqual(logs["V31/up/tracking/edge_wrist_error"], .1)
        self.assertAlmostEqual(logs["V31/up/tracking/edge_right_knee_error"], .2)
        self.assertAlmostEqual(logs["V31/up/tracking/edge_ankle_error"], .3)
        self.assertEqual(logs["V31/up/natural/core_episodes"], 0)

        self.stats.reset(torch.tensor([3]))
        self.flags["tracked"].zero_()
        p.hand_top.zero_()
        p.hand_top[1, 0] = True  # knee first, then hand
        p.knee_top[0, 1] = True
        p.knee_top[2, 0] = True  # left knee is not the intended right knee
        p.top_load[0, 1] = 50.
        self.flags["core_timeout"][1] = True
        s.done.fill_(True)
        self.record()
        self.stats.reset(slice(None))  # auto-reset immediately after the outgoing snapshot
        logs = self.finish()
        prefix = "V31/up/natural/"
        self.assertEqual(logs[prefix + "hand_contact_rate"], 1.)
        self.assertEqual(logs[prefix + "hand_to_knee_rate"], .5)
        self.assertEqual(logs[prefix + "knee_to_foot_rate"], .5)
        self.assertEqual(logs[prefix + "foot_on_platform_rate"], .5)
        self.assertEqual(logs[prefix + "core_timeout_rate"], .5)
        self.assertEqual(logs["V31/up/ref/core_episodes"], 1.)
        self.assertEqual(logs["V31/up/ref/hand_contact_rate"], 0.)
        self.assertEqual(logs["V31/up/near/right_knee_contact_rate"], 0.)
        self.assertNotIn("V31/up/near/knee_to_foot_rate", logs)
        self.assertNotIn("V31/up/tracking/edge_wrist_error", logs)

    def test_recovery_is_distinct_from_post_command_failure(self):
        s, p = self.batch([REF] * 6)
        p.top_load[:, 1] = 90.
        self.flags["recover"].fill_(True)
        self.record()
        self.flags["recover"].zero_()
        s.recovered.fill_(True)
        s.done.fill_(True)
        self.flags["finish"][:4] = True
        self.flags["completed"][0] = True
        self.flags["fall"][4] = True
        self.flags["wrong"][4:] = True
        s.valid_tail[:4] = torch.tensor([13, 12, 13, 12])
        s.response_ticks[:4] = torch.tensor([13, 13, 12, 12])
        self.record()
        logs, prefix = self.finish(), "V31/up/ref/"
        self.assertEqual(logs[prefix + "post_episodes"], 6.)
        self.assertEqual(logs[prefix + "foot_to_recovery_rate"], 1.)
        self.assertEqual(logs[prefix + "post_support_failure_rate"], 2/6)
        self.assertEqual(logs[prefix + "post_response_failure_rate"], 2/6)
        self.assertEqual(logs[prefix + "post_both_failure_rate"], 1/6)
        self.assertEqual(logs[prefix + "post_fall_rate"], 1/6)
        self.assertEqual(logs[prefix + "post_wrong_edge_rate"], 1/6)


if __name__ == "__main__":
    unittest.main()
