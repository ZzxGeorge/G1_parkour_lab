"""CPU-only reporting tests. No checkpoint, simulator or window required."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.sim2sim.generalization_results import summarize, wilson, write_results


def trial(experiment=7, direction="CHAIN", **changes):
    row = dict(experiment=experiment, direction=direction, condition=f"case {experiment}",
               length=3., width=3., h_up=.45, h_down=.6, angle_deg=0., exit_edge="+X",
               started=True, hand=False, hand_to_knee=False, knee=False, foot_on_platform=True,
               recovered=True, success=True, fallen=False, timeout=False, wrong_edge=False,
               post_recovery_failure=False, up_recovered=True, platform_motion=True, reached_exit=True,
               down_started=True, down_recovered=True, stable=False, unexpected_exit=False,
               xy_error_mps=None, yaw_error_radps=None, displacement_m=None, heading_change_deg=None,
               failure="")
    return {**row, **changes}


class GeneralizationResultsTests(unittest.TestCase):
    def test_chain_denominators_and_wilson(self):
        rows = [trial(hand=True, hand_to_knee=True, knee=True),
                trial(success=False, failure="post", post_recovery_failure=True),
                trial(success=False, recovered=False, failure="exit", reached_exit=False, wrong_edge=True,
                      down_started=False, down_recovered=False, hand=True),
                trial(success=False, recovered=False, failure="timeout", up_recovered=False, timeout=True,
                      platform_motion=False, reached_exit=False, down_started=False, down_recovered=False)]
        result, = summarize(rows)
        self.assertEqual(result["success_rate"], .25)
        self.assertEqual(result["up_recovery_rate"], .75)
        self.assertEqual(result["down_recovery_rate"], .5)
        self.assertEqual(result["down_given_up_rate"], 2/3)
        self.assertEqual(result["down_recovered_given_reached_exit_rate"], 1.)
        self.assertEqual(result["success_given_down_recovered_rate"], .5)
        self.assertEqual(result["hand_to_knee_rate_n"], 2)
        self.assertEqual(result["hand_to_knee_rate"], .5)
        self.assertEqual(result["post_recovery_failure_rate"], .5)
        self.assertEqual(json.loads(result["failure_counts"]), {"post": 1, "exit": 1, "timeout": 1})
        self.assertAlmostEqual(result["success_rate_low95"], .04558726)
        self.assertAlmostEqual(result["success_rate_high95"], .69935816)
        self.assertEqual(wilson(0, 0), (None, None))
        self.assertAlmostEqual(wilson(0, 1)[1], .79345069)

    def test_partial_matrices_and_empty_cohorts(self):
        absent = trial(condition="untested", h_down=.7, h_up=.5)
        zero = trial(success=False, recovered=False, down_recovered=False, failure="down")
        none = trial(condition="no up", h_up=.5, up_recovered=False, success=False, recovered=False,
                     platform_motion=False, reached_exit=False, down_recovered=False, failure="up")
        with tempfile.TemporaryDirectory() as d:
            write_results(Path(d), [zero, none], planned=[absent, zero, none], plots=False)
            with (Path(d) / "exp7_down_given_up_rate.csv").open(encoding="utf-8") as f:
                self.assertEqual(list(csv.reader(f)), [["H_up/H_down", "0.6", "0.7"],
                                                        ["0.45", "0.0", "N/A"], ["0.5", "N/A", "N/A"]])
            self.assertIn("N/A", (Path(d) / "summary.md").read_text(encoding="utf-8"))
            self.assertIsNone(summarize([zero])[0]["hand_to_knee_rate"])

    def test_motion_stability_is_conditional(self):
        rows = [trial(5, "UP_MOTION", stable=True, xy_error_mps=.15),
                trial(5, "UP_MOTION", success=False, unexpected_exit=True, xy_error_mps=.25),
                trial(5, "UP_MOTION", success=False, up_recovered=False)]
        result, = summarize(rows)
        self.assertEqual(result["stable_rate"], .5)
        self.assertEqual(result["unexpected_exit_rate"], .5)
        self.assertEqual(result["success_rate"], 1/3)
        self.assertEqual(result["xy_error_mps"], .2)
        self.assertEqual(result["xy_error_mps_n"], 2)

    def test_all_figures_without_a_display(self):
        rows = [trial(e, direction) for e in range(1, 5) for direction in ("UP", "DOWN")]
        rows += [trial(5, "UP_MOTION", up_recovered=False, success=False, recovered=False),
                 trial(6), trial(7, up_recovered=False, down_recovered=False, success=False, recovered=False)]
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            write_results(directory, rows)
            with (directory / "summary.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(rows))
            for suffix in ("pdf", "png"):
                charts = list((directory / "figures").glob("*." + suffix))
                self.assertEqual(len(charts), 9)
                self.assertTrue(all(path.stat().st_size > 1000 for path in charts))


if __name__ == "__main__":
    unittest.main()
