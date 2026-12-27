"""CPU checks for the V3 training input sequence, independent of Isaac."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.transition_sampling import UP, DOWN, TransitionSettings
from instinct_rl.composable_parkour.transition_stage3 import TransitionState
from instinct_rl.composable_parkour.v3_commands import (
    BACKWARD, FORWARD, HOLD, MULTI, RELEASE, RESTART, SIDE, STOP, TURN, WITHDRAW, V3CommandCfg, V3Commands,
)


class V3CommandsTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.arange(2048)
        s = self.stage = TransitionState(torch.where(self.ids % 2 == 0, UP, DOWN), TransitionSettings(), .02)
        s.started = torch.zeros_like(s.up)
        s.core_ticks = torch.zeros_like(s.tick)
        s.core_duration = torch.where(s.up, 133, 50)
        s.trigger_distance = torch.where(s.up, .4, .2)
        s.start_distance.copy_(torch.where(s.up, 2.2, .33))  # include the short DOWN REF approach
        s.xy[:, 0] = -s.start_distance
        s.vx.fill_(.8)
        s.entry_command = torch.zeros(len(self.ids), 3)
        self.plan = V3Commands(V3CommandCfg(), s)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            self.plan.reset(self.ids)

    def test_cancel_before_trigger_restart_and_partial_reset(self):
        p, s = self.plan, self.stage
        s.wait.fill_(10)
        s.heading.uniform_(-1., 1.)
        p.update()
        self.assertFalse(p.command().any())
        s.tick.fill_(11)
        p.update()
        self.assertTrue((p.command()[:, 0] == s.vx).all())
        self.assertTrue(((s.trigger_distance < p.cancel_distance) & (p.cancel_distance < s.start_distance)).all())
        s.xy[:, 0] = -p.cancel_distance
        s.tick.add_(5)
        p.update()
        self.assertTrue(torch.equal(p.requires_cross, (p.approach == FORWARD) | (p.approach == RESTART)))
        self.assertTrue(torch.equal(p.cancelled, p.approach != FORWARD))
        cmd = p.command()
        self.assertFalse(cmd[(p.approach == STOP) | (p.approach == RESTART)].any())
        normal = cmd[:, 0] * s.heading.cos() - cmd[:, 1] * s.heading.sin()
        withdraw = p.approach == WITHDRAW
        self.assertTrue((normal[withdraw] < 1.e-5).all())
        self.assertEqual(sorted(p.withdraw_kind[withdraw].unique().tolist()), [BACKWARD, SIDE, TURN])
        # Drift backwards must not cancel a stop or re-arm an existing pause.
        s.xy[:, 0] = -s.start_distance
        s.tick.add_(p.pause)
        p.update()
        self.assertTrue((p.command()[p.requires_cross, 0] == .8).all())
        torch.testing.assert_close(p.command()[~p.requires_cross], cmd[~p.requires_cross])
        kept = p.command()[5:]
        p.reset(self.ids[:5])
        self.assertTrue((p.cancel_tick[:5] == -1).all())
        torch.testing.assert_close(p.command()[5:], kept)

    def test_live_core_switches_and_recovery(self):
        p, s = self.plan, self.stage
        s.started.fill_(True)
        s.entry_command[:, 0] = .7
        torch.testing.assert_close(p.command(), s.entry_command)
        self.assertTrue((p.switch_step[p.kind != HOLD] >= 1).all())
        self.assertTrue((p.switch_step < s.core_duration).all())
        s.core_ticks.copy_(p.switch_step.clamp_min(0))
        cmd = p.command()
        self.assertFalse(cmd[p.kind == RELEASE].any())
        self.assertTrue((cmd[p.kind == BACKWARD, 0] < 0.).all())
        self.assertTrue((cmd[p.kind == SIDE, 1].abs() > 0.).all())
        self.assertTrue((cmd[p.kind == TURN, 2].abs() > 0.).all())
        torch.testing.assert_close(cmd[p.kind == HOLD], s.entry_command[p.kind == HOLD])
        multi = p.kind == MULTI
        self.assertTrue((cmd[multi, 0] < 0.).all())
        s.core_ticks[multi] = p.second_step[multi]
        last = p.command()
        self.assertFalse(last[multi].any())
        s.core_ticks.add_(1)
        s.recovered.fill_(True)
        torch.testing.assert_close(p.command(), last)
        s.post_ticks.copy_(p.back_hold)
        self.assertFalse(p.command()[p.kind == BACKWARD].any())
        # Early recovery cannot execute a planned but unissued switch.
        s.post_ticks.zero_()
        s.core_ticks.copy_(p.switch_step.clamp_min(1))
        torch.testing.assert_close(p.command(), s.entry_command)


if __name__ == "__main__":
    unittest.main()
