"""V3.2.1 outcome attribution on pre-reset command and contact snapshots."""

from types import SimpleNamespace as NS
import unittest

import torch

from scripts.tests.test_transition_stage3 import DOWN, LOCO, NATURAL, REF, UP, Trial
from instinct_rl.composable_parkour.v321_commands import FORWARD_TURN, MIXED, V321CommandCfg, V321Commands
from instinct_rl.composable_parkour.v321_metrics import V321Metrics


class OutcomeTests(unittest.TestCase):
    def batch(self, groups, sources=None):
        a = self.a = Trial(groups, source=sources)
        s = a.task
        s.stats = V321Metrics("cpu", s.cfg, s.dt)
        s.started = ~s.loco
        s.core_ticks, s.response_ticks = s.tick.clone(), s.tick.clone()
        s.core_duration = s.tick + 100
        s.cross_speed = s.landing_vz = a.z
        s.core_timeout, s.exhausted = s.done.clone(), s.done.clone()
        s.entry_command = torch.stack((s.vx, a.z, a.z), 1)
        s.entry_motion = torch.zeros_like(s.entry_command)
        s.commands = V321Commands(V321CommandCfg(), s)
        s.commands.requires_cross.copy_(~s.loco)
        self.success, self.timeout = s.done.clone(), s.done.clone()
        return s, a.s

    def record(self, command):
        s, z = self.a.task, self.a.z
        core, post = s.started & ~s.recovered, s.recovered
        s.tick += 1
        s.core_ticks += core
        no = z.bool()
        s.stats.record_up(s, self.a.s, core, core, NS(edge_errors=torch.zeros_like(command)),
                          no, post & s.done, self.success, no, no, s.core_timeout)
        s.stats.record(s, core, post, core, z.new_zeros(len(z), 7), self.success, no, no, self.timeout,
                       no, command, z, z, no, z)

    @staticmethod
    def collect(s):
        s.stats.finish_rollout(False)
        return s.stats.metrics()

    def test_approach_includes_nonstarts_and_unissued_switch_stays_hold(self):
        s, _ = self.batch([UP, UP, UP, DOWN], [NATURAL, NATURAL, REF, NATURAL])
        s.commands.method[:3] = 2
        s.commands.arc_fallback[0] = True
        s.entry_command[:3, 2] = .1
        s.entry_motion[:3] = torch.tensor([torch.pi / 6, -.2, .7])
        s.started[0] = False
        self.timeout[0] = True
        s.commands.kind[1] = MIXED
        s.commands.switch_step[1] = 5
        self.record(s.entry_command)
        s.recovered[1:] = self.success[1:] = True
        s.done.fill_(True)
        self.record(torch.zeros_like(s.entry_command))  # post-recovery release
        logs = self.collect(s)
        prefix = "V321/up/approach/forward_turn/"
        self.assertEqual(logs[prefix + "samples"], 2)
        self.assertEqual(logs[prefix + "start_rate"], .5)
        self.assertEqual(logs[prefix + "success_rate"], .5)
        self.assertEqual(logs[prefix + "recovery_rate"], 1.)
        self.assertEqual(logs["V321/up/ref_approach/forward_turn/samples"], 1)
        self.assertEqual(logs["V321/up/arc_fallback_rate"], .5)
        self.assertAlmostEqual(float(logs["V321/up/entry/heading_error_deg"]), 30., places=4)
        self.assertAlmostEqual(float(logs["V321/up/entry/vy"]), -.2)
        self.assertEqual(logs["V321/up/core/hold_turn/samples"], 2)
        self.assertNotIn("V321/up/core/mixed/samples", logs)
        self.assertEqual(logs["V3/up/command/mixed/issued_rate"], 0.)
        self.assertEqual(logs["V321/down/core/hold_straight/samples"], 1)

    def test_hand_conversion_and_recovery_failures_across_rollout(self):
        s, p = self.batch([UP] * 6)
        s.entry_command[1:3, 2] = .9
        s.commands.kind[3:5] = FORWARD_TURN
        s.commands.kind[5] = MIXED
        s.commands.switch_step[3:] = 1
        p.hand_top[:, 0] = True
        p.knee_top[0, 1] = True
        self.record(s.entry_command)
        self.collect(s)
        p.hand_top.zero_()
        p.knee_top[[2, 3], 1] = True
        command = s.entry_command.clone()
        command[3:, 2] = -1.57
        command[5, 1] = .2  # three-axis switch is distinct from adding only yaw
        s.core_timeout[0] = s.done[0] = True
        self.record(command)
        s.done[0] = False
        s.recovered[1:] = s.done[1:] = True
        s.valid_tail[2:] = s.tail
        s.response_ticks[1:3] = s.tail
        self.success[2] = True
        self.record(command)
        s.stats.reset(slice(None))
        logs = self.collect(s)
        self.assertEqual(logs["V321/up/straight/hand_to_knee_rate"], 1.)
        self.assertEqual(logs["V321/up/straight/core_timeout_rate"], 1.)
        self.assertEqual(logs["V321/up/sustained_turn/hand_to_knee_rate"], .5)
        self.assertEqual(logs["V321/up/sustained_turn/post_unstable_rate"], .5)
        self.assertEqual(logs["V321/up/turn_after_hand/hand_to_knee_rate"], .5)
        self.assertEqual(logs["V321/up/turn_after_hand/post_response_failure_rate"], 1.)
        self.assertEqual(logs["V321/up/core/forward_turn/samples"], 2)
        self.assertEqual(logs["V321/up/core/mixed/samples"], 1)

    def test_yaw_counts_segments_across_trigger_and_partial_reset(self):
        s, _ = self.batch([DOWN, UP, LOCO])
        s.started.zero_()
        command = s.entry_command.clone()
        command[:, 2] = 1.57
        self.record(command)
        s.started[:2] = True
        s.entry_command.copy_(command)
        self.record(command)
        logs = self.collect(s)
        self.assertEqual(logs["V321/yaw/approach/positive_executed"], 2)
        self.assertEqual(logs["V321/yaw/core/positive_executed"], 0)
        s.stats.reset(torch.tensor([0]))
        s.started[0] = False
        command[1, 2] = -1.57
        self.record(command)
        self.record(command)
        logs = self.collect(s)
        self.assertEqual(logs["V321/yaw/approach/positive_executed"], 1)
        self.assertEqual(logs["V321/yaw/core/negative_executed"], 1)
