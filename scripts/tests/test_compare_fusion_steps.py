"""CPU-only regression checks for paired Fusion Play reports."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.instinct_rl import amp_fusion_eval as m, compare_fusion_steps as tool, eval_amp_fusion as ev
from scripts.tests.test_amp_fusion_eval import ideal


def trial(spin, speed):
    cmd, lengths = m.protocol(2)
    trace = ideal(cmd)
    trace["foot_omega_z"] = np.full_like(trace["force_z"], spin)
    trace["site_z"] = np.zeros_like(trace["force_z"])
    trace["velocity"][150:, :, 2] *= speed
    trace["pose"] = np.cumsum(trace["velocity"].astype(float) * m.DT, axis=0)
    for i, start in enumerate((170, 190)):
        trace["force_z"][start:start + 8, :, i] = 0
        trace["site_z"][start:start + 8, :, i] = .04
    cases, _ = ev.summarize_cases(trace, np.zeros((len(lengths), 3)), 2, lengths)
    return dict(task=ev.FUSION, checkpoint=f"model_{spin}.pt", protocol=ev.PROTOCOL, cases=cases, seed=42,
                replicas=2, initial_state_sha256="a"*64, dynamics_sha256="b"*64,
                commands_sha256=sha256(cmd.tobytes()).hexdigest(), screen=asdict(m.Screen()),
                dt_s=m.DT, contact_threshold_n=m.CONTACT_N, debounce_samples=2,
                command_consistency=True, foot_screen=dict(m.FOOT_SCREEN))


class CompareFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before, cls.after = trial(1., 1.), trial(.75, .92)

    def test_matched_reports_track_both_signs_and_all_segments(self):
        result = tool.compare(self.before, self.after)
        self.assertEqual(len(result["cases"]), 28)
        self.assertEqual(len(result["cases"]["brake_right"]["segments"]), 5)
        for name, checks in result["turn_screen"].items():
            segment = result["cases"][name]["segments"][1]
            self.assertEqual(segment["first_second"]["signed_wz_rad_s"]["delta"], 0.)
            self.assertAlmostEqual(segment["steady"]["signed_wz_rad_s"]["delta"], -.08)
            self.assertEqual(segment["steady"]["contact_spin_mean_rad_s"]["delta"], -.25)
            self.assertTrue(checks["retains_90pct_speed"])
            self.assertEqual(checks["both_feet_landed_replicas"]["after"], 2)
            self.assertTrue(checks["spin_reduced_20pct"])
            self.assertEqual(checks["turn_failures"]["after"], 0)
        json.dumps(result, allow_nan=False)

    def test_inclusive_float32_screen(self):
        threshold = trial(float(np.float32(.8)), .9)
        for checks in tool.compare(self.before, threshold)["turn_screen"].values():
            self.assertTrue(checks["retains_90pct_speed"])
            self.assertTrue(checks["spin_reduced_20pct"])

    def test_stopped_or_zero_spin_not_mistaken_for_clean_turn(self):
        stopped = trial(0., 0.)
        check = tool.compare(self.before, stopped)["turn_screen"]["turn_left"]
        self.assertFalse(check["after_at_least_80pct_target"])
        self.assertFalse(check["retains_90pct_speed"])
        self.assertIsNone(check["spin_reduced_20pct"])
        self.assertEqual(check["turn_failures"]["after"], 2)
        reverse = tool.compare(stopped, self.before)["turn_screen"]["turn_right"]
        self.assertFalse(reverse["baseline_at_least_80pct_target"])
        self.assertIsNone(reverse["spin_reduction_fraction"])
        self.assertIsNone(reverse["retains_90pct_speed"])

    def test_reject_unmatched_trials_and_missing_hashes(self):
        for key in (*tool.MATCH, "foot_screen", "task"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                tool.compare(self.before, {**self.after, key: ev.AMP})
        missing = {k: v for k, v in self.before.items() if k != "initial_state_sha256"}
        with self.assertRaisesRegex(ValueError, "initial_state_sha256"):
            tool.compare(missing, missing)
        bad = deepcopy(self.after)
        bad["cases"]["turn_right"]["segments"][1]["command"] = [0., 0., 1.]
        with self.assertRaisesRegex(ValueError, "turn_right"):
            tool.compare(self.before, bad)

    def test_old_json_and_cli_exclusive_output(self):
        old = deepcopy(self.before)
        del old["foot_screen"]
        for case in old["cases"].values():
            for segment in case["segments"]:
                del segment["foot_diagnostics"]
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO) as console:
            a, b, out = (Path(directory) / name for name in ("before.json", "after.json", "diff.json"))
            a.write_text(json.dumps(old), encoding="utf-8")
            b.write_text(json.dumps(self.after), encoding="utf-8")
            with patch("sys.argv", ["compare", str(a), str(b), "--output", str(out)]):
                tool.main()
                original = out.read_bytes()
                with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO):
                    tool.main()
                self.assertEqual(out.read_bytes(), original)
            self.assertIn("N/A", console.getvalue())
            result = json.loads(original)
            self.assertEqual(result["missing_foot_diagnostics"], ["before"])
            self.assertIsNone(result["turn_screen"])
            side = result["cases"]["left_0.3"]["segments"][1]
            self.assertEqual(side["all"]["slip_mps"]["delta"], 0.)
            self.assertIsNone(side["steady"]["slip_mps"]["before"])
            self.assertIsNone(side["steady"]["contact_spin_mean_rad_s"]["delta"])


if __name__ == "__main__":
    unittest.main()
