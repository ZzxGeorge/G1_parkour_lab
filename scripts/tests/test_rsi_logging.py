"""CPU check of the optional per-bin TensorBoard scalar stream."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

import torch

from scripts.tests.test_omni_loco_amp import OnPolicyRunner


class RsiLoggingTests(unittest.TestCase):
    def test_interval_and_unequal_skill_windows(self):
        bins = {
            "up_original": {"failure_rate": torch.tensor([.25, .5, .75])},
            "down_mirror": {"failure_rate": torch.tensor([0., .125]), "probability": torch.tensor([.5, .5])},
        }
        runner = SimpleNamespace(
            alg=SimpleNamespace(adaptive_rsi_bins=Mock(side_effect=[None, bins])),
            current_learning_iteration=1500, writer=Mock(),
        )
        OnPolicyRunner._log_adaptive_rsi_bins(runner)
        runner.writer.add_scalar.assert_not_called()
        OnPolicyRunner._log_adaptive_rsi_bins(runner)
        self.assertEqual(runner.writer.add_scalar.call_count, 7)
        runner.writer.add_scalar.assert_has_calls([
            call("Distill/up_original/bins/failure_rate/02", .75, 1500),
            call("Distill/down_mirror/bins/failure_rate/00", 0., 1500),
            call("Distill/down_mirror/bins/failure_rate/01", .125, 1500),
            call("Distill/down_mirror/bins/probability/00", .5, 1500),
        ])
