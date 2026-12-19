"""CPU checks for the matched G1 teacher comparison and support-state selection."""

import json
import unittest

import numpy as np

from scripts.instinct_rl import amp_eval_utils as ev


def case(name, replicas=2):
    commands, _ = ev.protocol(replicas, 42)
    commands = commands[:, ev.case_slice(name, replicas)]
    shape = commands.shape[:2]
    trace = {
        "velocity": commands.copy(), "pose": np.cumsum(commands * ev.DT, axis=0),
        "force_z": np.full((*shape, 2), 100.0), "foot_speed": np.zeros((*shape, 2)),
        "reward": np.ones(shape), "delta_sq": np.zeros(shape),
        **{key: np.zeros(shape, dtype=bool) for key in ("invalid", "done", "timeout")},
    }
    return trace, commands


class TestAmpEval(unittest.TestCase):
    def test_protocol_is_seeded_and_in_bounds(self):
        commands, kicks = ev.protocol(8, 42)
        np.testing.assert_array_equal(kicks, ev.protocol(8, 42)[1])
        self.assertFalse(np.array_equal(kicks, ev.protocol(8, 43)[1]))
        np.testing.assert_allclose(np.linalg.norm(kicks, axis=1), 0.5)
        self.assertTrue((commands >= [-0.5, -0.5, -1.5]).all())
        self.assertTrue((commands <= [1, 0.5, 1.5]).all())
        for index, name in enumerate(ev.CASES):
            cmd = commands[:, ev.case_slice(name, 8)]
            np.testing.assert_allclose(cmd[[0, ev.CHANGE, ev.RESUME], 7], ev.CASES[name])
            np.testing.assert_array_equal(cmd[:, 0], commands[:, 8 * index + 6])

    def test_timeout_fall_and_nonfinite_are_distinct(self):
        trace, commands = case("stand", 3)
        trace["done"][10, :2] = True
        trace["timeout"][10, 1] = True
        trace["invalid"][10, 2] = True
        trace["velocity"][10:] = np.nan  # Auto-reset states must not affect metrics.
        trace["done"][20:, :] = True
        report, valid = ev.summarize("stand", trace, commands)
        self.assertFalse(valid[10:].any())
        for key in ("fall_rate", "timeout_rate", "nonfinite_rate"):
            self.assertAlmostEqual(report[key], 1 / 3)
        self.assertEqual(report["task_return"], 11)  # Includes the terminal reward.
        self.assertEqual(report["full"]["vxy_rmse"], 0)
        self.assertIsNone(report["steady"]["vxy_rmse"])
        json.dumps(report, allow_nan=False)

    def test_slip_only_counts_loaded_feet(self):
        trace, commands = case("strafe_left")
        trace["force_z"][..., 1] = 0
        trace["foot_speed"][:] = [0.1, 3]
        trace["delta_sq"][:] = 0.04
        steady = ev.summarize("strafe_left", trace, commands)[0]["steady"]
        self.assertAlmostEqual(steady["slip_mps"], 0.1)
        self.assertEqual(steady["single_support_fraction"], 1)
        self.assertAlmostEqual(steady["action_delta_rms"], 0.2)
        self.assertAlmostEqual(steady["action_rate_rms_per_s"], 10)

    def test_braking_and_restart_require_prior_motion_and_sustained_tracking(self):
        trace, commands = case("stop_restart")
        trace["velocity"][ev.CHANGE:ev.CHANGE + 5, 0, 0] = 1
        trace["velocity"][:ev.CHANGE, 1, 0] = 0  # Never walked.
        trace["pose"] = np.cumsum(trace["velocity"] * ev.DT, axis=0)
        report, _ = ev.summarize("stop_restart", trace, commands)
        self.assertEqual(report["stop"]["success_rate"], 0.5)
        self.assertAlmostEqual(report["stop"]["braking_distance_m"], 0.1, places=5)
        self.assertAlmostEqual(report["stop"]["time_s"], 0.3)
        self.assertEqual(report["restart"]["success_rate"], 0.5)

    def test_turn_wrap_and_recovery(self):
        for name in ("turn_left_90", "turn_right_90"):
            trace, commands = case(name)
            heading = trace["pose"][..., 2] + [3.0, -3.0]
            trace["pose"][..., 2] = (heading + np.pi) % (2 * np.pi) - np.pi
            report, _ = ev.summarize(name, trace, commands)
            self.assertLess(report["turn_end_mae_deg"], 0.001)
            self.assertLess(report["final_mae_deg"], 0.001)
        trace, commands = case("push")
        trace["velocity"][ev.CHANGE + 9, 0, 1] = 0.5
        trace["done"][-1, 1] = True
        recovery = ev.summarize("push", trace, commands)[0]["recovery"]
        self.assertEqual(recovery["success_rate"], 0.5)
        self.assertAlmostEqual(recovery["time_s"], 0.4)

    def test_support_samples_filter_unstable_and_failed_runs(self):
        trace, commands = case("forward")
        trace["done"][-1, 1] = True
        trace["force_z"][:] = 0
        trace["force_z"][50:55, 0] = [[100, 0], [0, 100], [50, 50], [50, 50], [50, 50]]
        trace["velocity"][53, 0, 0] = 0.3
        states = {"gravity_z": -np.ones_like(trace["reward"])}
        states["gravity_z"][54, 0] = -0.8
        trace["force_z"][:, 1] = 100
        _, valid = ev.summarize("forward", trace, commands)
        samples = ev.walking_samples(states, trace, commands, valid)
        np.testing.assert_array_equal(samples["support"], [1, 2, 3])
        np.testing.assert_array_equal(samples["step"], [51, 52, 53])
        np.testing.assert_array_equal(samples["replica"], [0, 0, 0])
