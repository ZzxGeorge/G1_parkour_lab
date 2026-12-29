"""Denominators for paired command branches, E7 subsets, and repeated heading programs."""

from dataclasses import replace
import unittest

from scripts.sim2sim.generalization_plan import H0, PAIR_HEIGHTS
from scripts.sim2sim.v33c_plan import plan_cases, protocol
from scripts.sim2sim.v33c2_regression import regression
from scripts.tests.test_v33c_report import records


def paired(b, c, heading=None):
    metrics, _ = regression({"B": b, "C2": c[::-1]}, heading or {})
    return {r["focus"]: r for r in metrics if r.get("focus")}


class RegressionTests(unittest.TestCase):
    def test_cohorts(self):
        b = records(4, ("c1", "c2"))
        c = [r.copy() for r in b]
        for x, y in zip(b, c):
            n = x["repetition"]
            if x["suite"] == "c1":
                if n < 3:
                    (x if n == 1 else y).update(triggered=False, recovered=False, success=False)
                if n == 3 and x["variant"] == "left":
                    x["success"] = False
            elif x["variant"] == "right":
                if n == 1:
                    x.update(intervened=False, recovered=False, success=False)
                if n == 2:
                    y.update(intervened=False, recovered=False, success=False)
                if n == 3:
                    y.update(recovered=False, success=False)
        result = paired(b, c)
        self.assertEqual(result["c1_joint"]["B_n"], 2)
        self.assertEqual(result["c1_joint"]["delta"], .5)
        self.assertEqual(result["c1_turn"]["delta"], .25)
        self.assertEqual(result["c2_commit"]["B_n"], 20)
        self.assertEqual(result["c2_commit"]["C2"], .9)
        self.assertEqual(result["c2_follow"]["B_n"], 18)
        self.assertEqual(result["c2_early"]["B_n"], 8)
        c[-1]["start_x"] += 1.
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            paired(b, c)

    def test_full_e7_and_old_c1_subset(self):
        cfg = replace(protocol(2, 42), up_heights=PAIR_HEIGHTS, down_heights=PAIR_HEIGHTS)
        b = [dict(case, success=True, up_recovered=True, reached_exit=True, wrong_edge=False)
             for case in plan_cases(cfg, ("e7",))]
        c = [dict(r, success=r["h_down"] == H0) for r in b]
        result = paired(b, c)
        self.assertEqual(result["e7"]["B_n"], 98)
        self.assertAlmostEqual(result["e7"]["C2"], 1/7)
        self.assertEqual(result["e7_c1"]["B_n"], 12)
        self.assertEqual(result["e7_regular"]["B_n"], 6)
        self.assertEqual(result["e7_regular"]["C2"], 1.)
        self.assertEqual(result["e7_065_up"]["B_n"], 2)

    def test_heading_matches_repetition_and_elapsed_window(self):
        b = [dict(case="straight", speed_mps=.8, repetition=i, fallen=i==1,
                  abs_heading_drift_10s_deg=None if i==1 else 5.) for i in range(3)]
        c = [dict(r, fallen=i==2, abs_heading_drift_10s_deg=None if i==2 else 2.*i) for i, r in enumerate(b)]
        result = paired([], [], {"B": b, "C2": c[::-1]})
        self.assertEqual(result["heading_fall"]["B_n"], 3)
        self.assertEqual(result["heading_10s"]["C2_n"], 1)
        self.assertEqual(result["heading_10s"]["delta"], -5.)
        c[0]["abs_heading_drift_10s_deg"] = None
        self.assertIsNone(paired([], [], {"B": b, "C2": c})["heading_10s"]["delta"])
