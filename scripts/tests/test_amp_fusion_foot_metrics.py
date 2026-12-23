"""Same-protocol foot diagnostics. Synthetic post-step trajectories on CPU."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.instinct_rl import amp_fusion_eval as m
from scripts.instinct_rl import eval_amp_fusion as ev
from scripts.tests.test_amp_fusion_eval import fixture, ideal


def instrument(trace):
    trace.update(foot_omega_z=np.zeros_like(trace["force_z"]), site_z=np.zeros_like(trace["force_z"]))
    return trace


def diagnostic(case, trace, initial, index=1):
    report, _ = m.summarize(case, trace, initial)
    json.dumps(report, allow_nan=False)
    return report["segments"][index]["foot_diagnostics"]


def lift(trace, first, foot, height, duration=3, replica=0):
    # Two confirmations shift both edges by one frame.
    trace["force_z"][first - 1:first - 1 + duration, replica, foot] = 10.
    trace["site_z"][first, replica, foot] += height


class FusionFootMetricsTests(unittest.TestCase):
    def test_saved_json_and_npz_use_same_mask_and_foot_screen(self):
        commands, lengths = m.protocol(1)
        trace = instrument(ideal(commands))
        initial = np.zeros((commands.shape[1], 3))
        trace["site_z"][:] = .05
        trace["foot_omega_z"][:] = -.4
        k = m.case_slice("turn_left", 1).start
        trace["done"][173, k] = True
        trace["foot_omega_z"][173:, k] = 100.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = SimpleNamespace(output=Path(tmp) / "score.json", trace=Path(tmp) / "trace.npz",
                                   task=ev.FUSION, checkpoint="model_22.pt", seed=42, replicas=1,
                                   baseline_report=None, screen=m.Screen(), foot_diagnostics=True)
            ev.write_results(args, {}, [], "dynamics", "digest", commands, lengths, initial, trace)
            report = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertEqual(report["foot_screen"], m.FOOT_SCREEN)
            d = report["cases"]["turn_left"]["segments"][1]["foot_diagnostics"]["all"]
            self.assertEqual(d["valid_steps"], 73)
            self.assertAlmostEqual(d["contact_spin_mean_rad_s"], .4)
            self.assertIsNone(d["spin_per_rad"])
            with np.load(args.trace, allow_pickle=False) as data:
                self.assertTrue(data["done"][173, k])
                for key in ("foot_omega_z", "site_z"):
                    self.assertEqual(data[key].shape, (*commands.shape[:2], 2))
                    self.assertTrue(data[key][172, k].all())
                    self.assertFalse(data[key][~data["valid"]].any())

    def test_no_new_channels_is_missing_not_zero_and_old_scores_are_unchanged(self):
        commands, lengths = m.protocol(2)
        trace = ideal(commands)
        initial = np.zeros((commands.shape[1], 3))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = SimpleNamespace(output=Path(tmp) / "old.json", trace=Path(tmp) / "old.npz",
                                   task=ev.FUSION, checkpoint="model_20.pt", seed=42, replicas=2,
                                   baseline_report=None, screen=m.Screen())
            ev.write_results(args, {}, [], "dynamics", "digest", commands, lengths, initial, trace)
            self.assertNotIn("foot_screen", json.loads(args.output.read_text(encoding="utf-8")))
            with np.load(args.trace, allow_pickle=False) as data:
                self.assertNotIn("foot_omega_z", data.files)
                self.assertNotIn("site_z", data.files)
                legacy = {key: data[key] for key in trace}
                old, valid = ev.summarize_cases(legacy, data["initial_pose"], 2, data["lengths"])
        instrument(trace)
        trace["foot_omega_z"][~valid] = 1e6  # Simulator padding must not contaminate metrics.
        new, valid_now = ev.summarize_cases(trace, initial, 2, lengths)
        np.testing.assert_array_equal(valid, valid_now)
        for case in m.CASES:
            for a, b in zip(old[case]["segments"], new[case]["segments"]):
                self.assertIsNone(a.pop("foot_diagnostics"))
                values = b.pop("foot_diagnostics")["all"]
                self.assertEqual(values["contact_spin_mean_rad_s"], 0)
                self.assertIsNone(values["reward_signals"])
                self.assertEqual(values["slip_mps"], a["naturalness"]["slip_mps"])
            self.assertEqual(old[case], new[case])
        trace["site_z"] = trace["site_z"][..., :1]
        with self.assertRaisesRegex(ValueError, "site_z"):
            ev.summarize_cases(trace, initial, 2, lengths)

    def test_yaw_unwrap_direction_threshold_reset_and_mean_of_replica_ratios(self):
        for case, sign in (("turn_left", 1), ("turn_right", -1)):
            trace, initial = fixture(case, 6)
            instrument(trace)
            initial[:, 2] = 3. * sign
            rates = np.array([1., .70, .699, -1., 0., 1.])
            heading = trace["pose"][..., 2] * rates + initial[:, 2]
            trace["pose"][..., 2] = (heading + np.pi) % (2 * np.pi) - np.pi
            trace["velocity"][100:, :, 2] *= rates
            trace["foot_omega_z"][100:, 0] = [-.1, .3]
            trace["foot_omega_z"][100:, 1] = [1.4, 0]
            trace["foot_omega_z"][100:, 2:] = 25.  # Outside eligible turns.
            trace["done"][399, -1] = True
            d = diagnostic(case, trace, initial)
            for window in d.values():
                self.assertEqual(window["turn_successes"], 2)
                self.assertEqual(window["turn_failures"], 4)
                self.assertEqual(window["turn_incomplete"], 1)
                self.assertAlmostEqual(window["spin_per_rad"], (.4 + 1.4/.7) / 2)
                self.assertAlmostEqual(window["signed_wz_rad_s"], sign * window["mean_wz_rad_s"])
            self.assertAlmostEqual(d["all"]["heading_change_rad"], sign * 6 * rates[:-1].mean())
            self.assertEqual(d["all"]["fall_rate"], 1 / 6)
            trace["pose"][..., 2] = initial[:, 2]
            failed = diagnostic(case, trace, initial)["all"]
            self.assertIsNone(failed["spin_per_rad"])
            self.assertEqual(failed["turn_failures"], 6)

    def test_first_second_and_steady_have_separate_integrals_and_drift(self):
        trace, initial = fixture("turn_right", 1)
        instrument(trace)
        trace["velocity"][100:150, :, 2] = -.5
        trace["pose"] = np.cumsum(trace["velocity"].astype(float) * m.DT, axis=0)
        trace["pose"][100:, 0, 0] = .25
        trace["foot_omega_z"][100:150] = 1.
        trace["foot_omega_z"][150:] = [-.1, .4]
        d = diagnostic("turn_right", trace, initial)
        first, steady = d["first_second"], d["steady"]
        self.assertIsNone(first["spin_per_rad"])
        self.assertEqual(first["wz_rmse"], .5)
        self.assertEqual(first["planar_drift_m"], .25)
        self.assertEqual(steady["planar_drift_m"], 0)
        self.assertAlmostEqual(steady["spin_per_rad"], .5)
        self.assertAlmostEqual(d["all"]["spin_per_rad"], (2 + 5 * .5) / 5.5)
        self.assertAlmostEqual(steady["heading_change_rad"], -5.)
        self.assertEqual(steady["signed_wz_rad_s"], 1.)
        self.assertEqual(steady["mean_wz_rad_s"], -1.)

    def test_conditional_spin_uses_debounced_contact_and_no_training_deadband(self):
        trace, initial = fixture("right_0.45", 1)
        instrument(trace)
        trace["force_z"][149:, 0, 0] = 10.
        trace["force_z"][163, 0, 0] = 20.  # One spike, no return to contact.
        trace["foot_omega_z"][100:] = [-.05, -.45]
        trace["foot_omega_z"][150:, 0, 0] = 20.
        d = diagnostic("right_0.45", trace, initial)
        self.assertAlmostEqual(d["all"]["contact_spin_mean_rad_s"], (50*.05 + 300*.45) / 350)
        self.assertAlmostEqual(d["all"]["contact_spin_left_mean_rad_s"], .05)
        self.assertAlmostEqual(d["all"]["contact_spin_p90_rad_s"], .45)
        self.assertIsNone(d["steady"]["contact_spin_left_p90_rad_s"])
        self.assertEqual(d["steady"]["single_support_fraction"], 1.)
        self.assertAlmostEqual(d["steady"]["signed_speed_mps"], .45)
        self.assertAlmostEqual(d["steady"]["mean_vy_mps"], -.45)
        self.assertIsNone(d["all"]["spin_per_rad"])

    def test_complete_steps_alternation_and_synchronized_breaks(self):
        trace, initial = fixture("left_0.3", 2)
        instrument(trace)
        trace["site_z"] += .1  # Relative height, not altitude.
        lift(trace, 110, 0, .02)
        lift(trace, 148, 1, .04, duration=5)  # Crosses 1 s. Count once on touchdown.
        lift(trace, 160, 1, .06)
        lift(trace, 180, 0, .1)
        lift(trace, 180, 1, .01)
        lift(trace, 200, 0, .03)
        lift(trace, 300, 1, .03, replica=1)  # Never pair events across replicas.
        d = diagnostic("left_0.3", trace, initial)
        self.assertEqual(d["all"]["effective_landings_left"], 2)
        self.assertEqual(d["all"]["effective_landings_right"], 3)
        self.assertEqual(d["all"]["both_feet_landed_replicas"], 1)
        self.assertEqual(d["first_second"]["effective_landings_right"], 0)
        self.assertEqual(d["steady"]["effective_landings_right"], 3)
        self.assertAlmostEqual(d["all"]["peak_height_median_m"], .03)
        self.assertEqual(d["all"]["alternation_fraction"], .5)
        self.assertEqual(d["all"]["synchronous_landings"], 1)
        self.assertEqual(d["steady"]["alternation_fraction"], 0.)

    def test_exclude_partial_short_unsupported_and_low_lifts(self):
        trace, initial = fixture("left_to_right", 1)
        instrument(trace)
        lift(trace, 113, 0, .10, duration=2)
        lift(trace, 120, 1, .0199)
        lift(trace, 130, 0, .04, duration=10)
        lift(trace, 135, 1, .06, duration=2)
        lift(trace, 298, 0, .04, duration=8)  # Straddles direction change.
        trace["force_z"][490:, 0, 1] = 0
        trace["site_z"][490:, 0, 1] = .15
        for index in (1, 2):
            d = diagnostic("left_to_right", trace, initial, index)["all"]
            self.assertEqual(d["effective_landings_left"] + d["effective_landings_right"], 0)
            self.assertIsNone(d["peak_height_median_m"])
            self.assertIsNone(d["alternation_fraction"])

    def test_reward_diagnostics_only_count_valid_samples(self):
        trace, initial = fixture("turn_left", 3)
        instrument(trace)
        for key in ("loaded_foot_spin", "moving_swing_clearance", "turn_flight", "spin_unclipped"):
            trace[key] = np.zeros_like(trace["done"], dtype=float)
        trace["valid_swing"] = np.zeros_like(trace["site_z"], dtype=bool)
        trace["valid_swing"][100:104, 0, 0] = True
        trace["valid_swing"][100:104, 1, 1] = True
        trace["moving_swing_clearance"][101:104, 0] = .8
        trace["loaded_foot_spin"][100] = 1.6
        trace["spin_unclipped"][100] = 10.
        trace["done"][104, 0] = True
        trace["site_z"][102, 1, 1] = np.nan
        trace["timeout"][100, 2] = True
        trace["foot_omega_z"][104:, 0] = 100.
        trace["spin_unclipped"][102:, 1] = 1e6
        d = diagnostic("turn_left", trace, initial)
        self.assertEqual(d["all"]["valid_steps"], 6)
        self.assertEqual(d["all"]["contact_spin_mean_rad_s"], 0.)
        self.assertEqual(d["all"]["invalid_rate"], 1 / 3)
        self.assertEqual(d["all"]["fall_rate"], 1 / 3)
        self.assertIsNone(d["steady"]["contact_spin_mean_rad_s"])
        self.assertIsNone(d["steady"]["reward_signals"]["loaded_foot_spin"]["mean"])
        stats = d["all"]["reward_signals"]
        self.assertEqual(stats["valid_swing_fraction"], 1.)
        self.assertEqual(stats["valid_swing_left_s"], .08)
        self.assertEqual(stats["valid_swing_right_s"], .04)
        self.assertEqual(stats["spin_unclipped"]["max"], 10.)
        self.assertEqual(stats["moving_swing_clearance"]["positive_fraction"], .5)
        self.assertAlmostEqual(stats["moving_swing_clearance"]["mean"], .4)
        self.assertEqual(stats["turn_flight"]["positive_fraction"], 0.)
