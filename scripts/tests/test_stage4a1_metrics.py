"""Exercise the seven decision labels and the physical completion counters without Isaac."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.stage4a1_metrics import Stage4A1Metrics
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, NATURAL, NEAR, REF, UP


def events(groups):
    group = torch.tensor(groups)
    row = {key: torch.zeros_like(group, dtype=torch.bool)
           for key in ("recovered", "success", "timeout", "core_timeout")}
    return dict(row, group=group, phase=(group != LOCO).long(), requires_cross=group != LOCO,
                source=torch.full_like(group, NATURAL))


class Stage4A1MetricsTests(unittest.TestCase):
    def test_decision_time_phase_means_and_reset(self):
        metrics = Stage4A1Metrics("cpu")
        row = events([LOCO, LOCO, LOCO, UP, DOWN, UP, DOWN, UP, DOWN])
        row["phase"][5:] = torch.tensor([2, 2, 3, 3])
        row["recovered"][5:] = True  # Including the actions which first recovered.
        cmd = torch.zeros(9, 3)
        cmd[1, 0] = 1.
        cmd[2] = torch.tensor([.4, 0., -.35])
        errors = torch.arange(1., 10., requires_grad=True)
        metrics.record(row, torch.zeros(9, dtype=torch.bool), cmd, errors)
        logs = metrics.summary()
        expected = {"loco": (1, 1.), "fast_turn": (2, 2.5), "approach": (2, 4.5), "up_core": (1, 6.),
                    "down_core": (1, 7.), "up_follow": (1, 8.), "down_follow": (1, 9.)}
        for name, (count, mse) in expected.items():
            prefix = f"Distill/phase/{name}/"
            self.assertEqual(logs[prefix + "samples"], count)
            self.assertEqual(logs[prefix + "mse"], mse)
            self.assertAlmostEqual(float(logs[prefix + "fraction"]), count / 9)
        self.assertTrue(all(v.ndim == 0 and not v.requires_grad for v in logs.values()))
        self.assertTrue(all(v == 0 for v in metrics.summary().values()))

    def test_exact_natural_windows_and_resume(self):
        metrics = Stage4A1Metrics("cpu", window=2)
        row = events([UP, UP, UP, UP, DOWN, DOWN, DOWN, DOWN])
        row["source"][[1, 2, 6]] = torch.tensor([REF, NEAR, REF])
        row["requires_cross"][3] = False
        row["success"][[0, 3, 4, 7]] = True
        row["recovered"][[0, 3, 4, 6, 7]] = True
        row["core_timeout"][1] = True
        row["timeout"][[2, 5]] = True
        done = torch.ones(8, dtype=torch.bool)
        done[7] = False
        metrics.record(row, done, torch.zeros(8, 3), torch.ones(8))
        logs = metrics.summary()
        self.assertAlmostEqual(float(logs["Distill/up/timeout_rate"]), 2/3)
        self.assertAlmostEqual(float(logs["Distill/up/core_timeout_rate"]), 1/3)
        self.assertAlmostEqual(float(logs["Distill/up/success_rate"]), 1/3)
        self.assertAlmostEqual(float(logs["Distill/down/recovery_rate"]), 2/3)
        self.assertEqual(logs["Distill/up/window_attempts"], 1)
        self.assertEqual(logs["Distill/down/last_window_success"], .5)
        resumed = Stage4A1Metrics("cpu", window=2)
        resumed.load_state_dict(metrics.state_dict())
        row = events([UP] * 4)
        row["success"][:] = torch.tensor([False, True, True, False])
        resumed.record(row, torch.ones(4, dtype=torch.bool), torch.zeros(4, 3), torch.ones(4))
        logs = resumed.summary()
        self.assertEqual(logs["Distill/up/windows"], 2)
        self.assertEqual(logs["Distill/up/window_attempts"], 1)
        self.assertEqual(logs["Distill/up/last_window_success"], 1.)
        self.assertEqual(logs["Distill/down/last_window_success"], .5)
        self.assertEqual(resumed.levels.tolist(), [2, 2])


if __name__ == "__main__":
    unittest.main()
