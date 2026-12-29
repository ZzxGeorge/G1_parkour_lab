"""Synthetic paired outcomes for the V3.3-C.1 screening report."""

import csv
from pathlib import Path
import tempfile
import unittest

from scripts.sim2sim.v33c_plan import H0, SUITES, plan_cases, protocol
from scripts.sim2sim.v33c_report import summarize, write_report


def records(n, suites=SUITES):
    return [dict(case, triggered=True, intervened=True, success=True, recovered=True,
                 up_recovered=case["direction"] != "DOWN", down_recovered=case["direction"] != "UP",
                 reached_exit=True) for case in plan_cases(protocol(n, 42), suites)]


def report(rows, heading=(), **limits):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        write_report(out, rows, heading, dict(checkpoint="model.pt", sha256="abc", thresholds=limits))
        with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            groups = list(csv.DictReader(f))
        return (out / "summary.md").read_text(encoding="utf-8"), groups


class PairedReportTest(unittest.TestCase):
    def test_one_denominator_per_fork_and_no_recovery(self):
        rows = records(3, ["c1"])
        for r in rows:
            if r["repetition"] == 1:
                r.update(triggered=False, recovered=False, success=False)
            elif r["variant"] == "left":
                r.update(success=r["repetition"] == 2, turn_within_20=False)
        joint, front, _, left, _ = summarize(rows)
        self.assertEqual((joint["n"], joint["recovered"], joint["success"]), (3, 2, 1))
        self.assertEqual((joint["response_rate"], joint["success_rate"], front["n"]), (.5, 1/3, 2))
        self.assertEqual((left["success_rate"], left["turn_within_20_rate"]), (.5, 0.))
        failed = [r for r in rows if not r["triggered"]]
        summary, groups = report(failed)
        self.assertIn("K/R N/A", summary)
        self.assertEqual((groups[0]["response_rate"], groups[1]["success_rate"]), ("", ""))
        with self.assertRaisesRegex(ValueError, "prefix"):
            summarize(rows[1:])

    def test_paired_interventions_include_only_eligible_prefixes(self):
        rows = [r for r in records(4, ["c2"]) if r["direction"] == "UP"]
        for r in rows:
            if r["variant"] == "baseline" and r["repetition"] == 2:
                r.update(recovered=False, success=False)
            if r["variant"] == "left":
                if r["repetition"] == 3:
                    r.update(too_late=True, intervened=False)
                else:
                    r.update(recovered=r["repetition"] != 1, success=r["repetition"] == 2)
        g = {g["variant"]: g for g in summarize(rows[::-1])}
        self.assertEqual(g["baseline"]["recovery_rate"], .75)
        left = g["left"]
        self.assertEqual((left["effective"], left["n"], left["too_late"]), (3, 4, 1))
        self.assertEqual((left["paired_baseline_rate"], left["effective_recovery_rate"]), (2/3, 2/3))
        self.assertEqual((left["recovery_rate"], left["success_rate"], left["follow_given_recovery"]), (.5, .25, .5))
        self.assertEqual((left["lost_ids"], left["gained_ids"]), ("C2-UP-0001-left", "C2-UP-0002-left"))
        self.assertIsNone(g["early_stop"]["recovered"])

    def test_geometry_controls_and_short_chain(self):
        rows = records(2, ["c3"])
        for r in rows:
            if r["variant"] == "short_chain":
                r.update(up_recovered=False, top_load_steps=4, valid_exit=True, forward_pass=True)
            elif r["length"] == 1. and r["direction"] == "UP":
                r["success"] = False
            elif r["angle_deg"] == 0 and r["h_up"] == .65 and r["repetition"] == 1:
                r["success"] = False
        groups = summarize(rows)
        self.assertEqual(len([g for g in groups if g["variant"] == "width"]), 8)
        self.assertTrue(all(g["delta_pp"] == (50 if g["h_up"] == .65 else 0)
                            for g in groups if g["angle_deg"] == 15))
        chain = next(g for g in groups if g["variant"] == "short_chain" and g["length"] == 1.)
        self.assertEqual((chain["stop_pairs"], chain["chain_only"], chain["success"], chain["up_recovered"]),
                         (2, 2, 2, 0))

    def test_full_screen_and_single_suite(self):
        rows = records(20)
        for r in rows:
            if r["suite"] == "e7" and r["h_up"] == H0:
                r.update(a1_success=True, a1_up_recovered=True, a1_reached_exit=True)
            if r["variant"] == "right" and r["suite"] == "c2" and r["repetition"] <= 3:
                r.update(recovered=False, success=False)
        summary, _ = report(rows)
        for text in ("60/60", "A.1 → B", "20/20", "C2-UP-0001-right", "CORE 改令"):
            self.assertIn(text, summary)
        self.assertNotIn("CORE 改令", report(rows, paired_drop=.2)[0])
        heading, groups = report([], [dict(case="straight", speed_mps=.8, fallen=False)])
        self.assertIn("平地航向回归", heading)
        self.assertEqual(groups, [])
