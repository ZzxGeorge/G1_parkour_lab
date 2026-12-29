"""Full protocol coverage, safe cached results and matched C.2 comparison cohorts."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

from scripts.sim2sim.eval_generalization import save_json
from scripts.sim2sim.eval_v33c2 import experiment, paired_followups
from scripts.sim2sim.generalization_plan import H0, PAIR_HEIGHTS
from scripts.sim2sim.v33c_plan import plan_cases, protocol
from scripts.sim2sim.v33c_reuse import SCHEMA, matched_rows
from scripts.sim2sim.v33c2_report import stop_stats, _size_tables


class FullEvalTests(unittest.TestCase):
    def test_grid_and_conditional_probes_are_shared(self):
        cfg, plan = experiment(20, 42)
        self.assertEqual(Counter(c["suite"] for c in plan),
                         dict(c1=80, c2=200, c3=780, e6=80, e7=980, sizes=1080))
        self.assertEqual(len({c["trial_id"] for c in plan}), 3200)
        self.assertEqual((cfg.speed, cfg.friction, cfg.seed), (.8, .6, 42))
        grid = Counter((c["h_up"], c["h_down"]) for c in plan if c["suite"] == "e7")
        self.assertEqual(grid, {(u, d): 20 for u in PAIR_HEIGHTS for d in PAIR_HEIGHTS})
        rows = {model: [dict(c, intervened=True, recovered=True) for c in plan if c["suite"] == "c2"]
                for model in ("B", "C2")}
        for model, lost in (("B", ("UP", "left")), ("C2", ("DOWN", "right"))):
            next(r for r in rows[model] if (r["direction"], r["variant"]) == lost)["recovered"] = False
        probes = paired_followups(cfg, rows)
        self.assertEqual(Counter((r["direction"], r["variant"]) for r in probes),
                         {("UP", "arc_left"): 20, ("DOWN", "arc_right"): 20})

    def test_old_e7_identity_and_incomplete_diagnostics(self):
        _, plan = experiment(1, 42)
        old = plan_cases(protocol(1, 42), ("e7", "c3"))
        a = next(r for r in old if r["suite"] == "e7" and r["h_up"] == H0)
        b = next(r for r in old if r["variant"] == "width" and r["direction"] == "UP")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "successes").mkdir()
            save_json(folder / "plan.json", [a, b])
            for case in (a, b):
                save_json(folder / "successes" / (case["trial_id"] + ".json"),
                          dict(case, success=True, up_recovered=True))
            found = matched_rows([(folder, dict(schema=SCHEMA))], plan)
            self.assertEqual(len(found), 1)  # The old UP stop has no lateral/heading record.
            row, = found.values()
            self.assertNotEqual(row["trial_id"], a["trial_id"])
            self.assertEqual((row["h_up"], row["h_down"]), (H0, H0))

    def test_common_recovery_and_full_stop_are_distinct(self):
        p = {}
        for model in ("B", "C2"):
            p.update({model+"_"+k: v for k, v in dict(recovery=True, edge_yaw_deg=3., recovery_yaw_deg=-10.,
                     stop_yaw_deg=-22., stop_signed_yaw_deg=-12., stop_lateral_m=-.08,
                     stop_displacement_m=.277).items()})
        p.update(C2_stop_signed_yaw_deg=2., C2_stop_lateral_m=.02, C2_stop_displacement_m=.08)
        stats = stop_stats([p, dict(p, C2_stop_yaw_deg=None, B_stop_signed_yaw_deg=50.),
                            dict(p, B_recovery=False, C2_stop_signed_yaw_deg=50.)])
        self.assertEqual((stats["common_n"], stats["full_n"]), (2, 1))
        self.assertEqual(stats["right_turn"], [(1, 1.), (1, 0.)])
        self.assertEqual(stats["stop_abs_yaw_deg"], [(1, 12.), (1, 2.)])
        self.assertEqual(stats["stop_abs_lateral_m"], [(1, .08), (1, .02)])
        self.assertEqual(stats["recovery_yaw_deg"][0][0], 2)

    def test_narrow_stop_does_not_filter_unconditional_success(self):
        _, cases = experiment(2, 42)
        cases = [r for r in cases if r["suite"] == "sizes"]
        rows = {}
        for model in ("B", "C2"):
            rows[model] = []
            for c in cases:
                ok = model == "B" or c["repetition"] == 1
                row = dict(c, success=ok, recovered=ok, up_recovered=ok, fallen=False,
                           wrong_edge=False, unexpected_exit=False, edge_yaw_deg=1., recovery_yaw_deg=-2.,
                           stop_yaw_deg=-14., stop_lateral_m=.05, heading_change_deg=-12., displacement_m=.25,
                           segment_results=[dict(name="stop", duration_s=1.2)] if ok else [])
                rows[model].append(row)
        metrics = []
        _, cells, scores, stops, _ = _size_tables(cases, rows, metrics)
        self.assertEqual(len(cells), 54)
        self.assertEqual(stops[3., 1.]["full_n"], 1)
        self.assertEqual(scores["extrapolation"]["UP"], [(2, 1.), (2, .5)])
        self.assertEqual(scores["held_out"]["CHAIN"], [(6, 1.), (6, .5)])


if __name__ == "__main__":
    unittest.main()
