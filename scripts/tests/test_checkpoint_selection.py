"""Paired plan, ranking and report checks with synthetic outcomes only. No simulation."""

from contextlib import redirect_stdout
import csv
from dataclasses import asdict
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.sim2sim import eval_checkpoint_selection as batch
from scripts.sim2sim.generalization_plan import H0, Protocol, make_plan
from scripts.sim2sim.selection_report import choose, rates, summarize_runs
from scripts.tests.test_generalization_results import trial


def record(case, fail=False):
    return trial(**case, segment_results=[], up_recovered=not fail, reached_exit=not fail,
                 platform_motion=not fail, down_started=not fail, down_recovered=not fail,
                 recovered=not fail, success=not fail, timeout=fail, failure="timeout_up" if fail else "")


class SelectionTests(unittest.TestCase):
    def test_plan_matches_full_grid_and_reuse_remaps_trial_ids(self):
        plan = make_plan(batch.protocol())
        self.assertEqual(len(plan), 120)
        self.assertEqual({c["h_up"] for c in plan}, {.45, .50, H0, .60, .65, .70})
        self.assertTrue(all((c["experiment"], c["length"], c["width"], c["h_down"]) == (7, 6., 3., H0)
                            for c in plan))
        full = Protocol(experiments=(7,))
        old = make_plan(full)
        meta = dict(checkpoint={"sha256": "digest"}, versions=dict(mujoco="a", numpy="b", torch="c"),
                    support={}, control_hz=50, contact_threshold_n=150, max_flight_s=.34,
                    max_exit_speed_mps=1.65, walking_support_s=.1)
        target = dict(meta, protocol=asdict(batch.protocol()))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "successes").mkdir()
            batch.ev.save_json(src / "config.json", dict(meta, protocol=asdict(full)))
            batch.ev.save_json(src / "plan.json", old)
            for case in old:
                if case["h_down"] == H0 and case["h_up"] != .55:
                    batch.ev.save_json(src / "successes" / (case["trial_id"] + ".json"), record(case))
            rows = batch.match_previous(src, target, plan)
            self.assertEqual(rows, [record(c) for c in plan])
            with self.assertRaisesRegex(ValueError, "digest"):
                batch.match_previous(src, dict(target, checkpoint={"sha256": "other"}), plan)
            plan[-1]["start_y"] += .01
            with self.assertRaisesRegex(ValueError, "initial state"):
                batch.match_previous(src, target, plan)

    def test_distinct_conditionals_and_no_denominator(self):
        rows = [trial(hand=True, knee=True, hand_to_knee=True),
                trial(success=False, hand=True, down_recovered=False),
                trial(success=False, reached_exit=False, down_started=False, down_recovered=False),
                trial(success=False, up_recovered=False, reached_exit=False, down_started=False, down_recovered=False)]
        r = rates(rows)
        self.assertEqual((r["exit_given_up"], r["down_given_trigger"], r["success_given_up"]), (2/3, .5, 1/3))
        self.assertEqual((r["knee_contact_rate"], r["hand_to_knee_rate"]), (.25, .5))
        invalid = rates(rows[-1:])
        for name in ("exit_given_up", "down_given_trigger", "success_given_up", "hand_to_knee_rate"):
            self.assertIsNone(invalid[name])

    def test_gates_boundary_resolution_and_fallback(self):
        plan = make_plan(batch.protocol())

        def model(h0=0, edge=0, extreme=0):
            losses = {H0: h0, .65: edge, .70: extreme}
            return [record(c, c["repetition"] <= losses.get(c["h_up"], 0)) for c in plan]

        runs = {Path("500.pt"): model(1, 1, 18), Path("1000.pt"): model(1, 2, 8),
                Path("1500.pt"): model(0, 3, 0), Path("2000.pt"): model(2, 0, 0)}
        summaries, _ = summarize_runs(runs)
        self.assertEqual([s["qualified"] for s in summaries], [True, True, True, False])
        self.assertEqual(choose(summaries)["checkpoint"], "1000.pt")
        self.assertEqual(choose(summaries[::2])["checkpoint"], "500.pt")
        results, _ = summarize_runs({Path("a"): model(2, 9), Path("b"): model(3)})
        self.assertFalse(any(r["qualified"] for r in results))
        self.assertEqual(choose(results)["checkpoint"], "a")

    @unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("matplotlib"),
                         "Requires sim2sim dependencies for original report metadata")
    def test_paired_batch_exports_with_stubbed_physics(self):
        calls = []

        def outcomes(jobs, workers):
            calls.append((workers, [case for _, _, case in jobs]))
            for path, cfg, case in jobs:
                self.assertEqual((cfg.seed, cfg.speed, cfg.friction), (42, .8, .6))
                yield record(case, Path(path).stem == "model_2000" and case["h_up"] == .65)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(batch.ev, "batches", outcomes), patch("scripts.sim2sim.generalization_figures.plot_results"):
            root = Path(tmp)
            for i in (500, 1000, 1500, 2000):
                (root / f"model_{i}.pt").write_bytes(str(i).encode())
            out = root / "out"
            self.assertEqual(batch.main(["--train-dir", tmp, "--output-dir", str(out)]), 0)
            self.assertEqual(calls, [(8, make_plan(batch.protocol()))] * 4)
            folder, = out.iterdir()
            for name in ("checkpoint_comparison.md", "success_rate_heatmap.png",
                         "up_recovery_rate_heatmap.png", "checkpoint_metrics.png", "model_500/summary.csv",
                         "model_2000/comparison.csv"):
                self.assertGreater((folder / name).stat().st_size, 0)
            with (folder / "checkpoint_comparison.csv").open(encoding="utf-8-sig") as f:
                summaries = list(csv.DictReader(f))
            self.assertEqual(len(summaries), 4)
            self.assertEqual(summaries[0]["recommended"], "True")
            self.assertEqual(summaries[-1]["boundary_up_recovery_rate"], "0.5")
            with (folder / "checkpoint_by_height.csv").open(encoding="utf-8-sig") as f:
                details = list(csv.DictReader(f))
            self.assertEqual(len(details), 24)
            self.assertEqual(details[-2]["exit_given_up"], "N/A")
            self.assertIn(str(root / "model_500.pt"), (folder / "checkpoint_comparison.md").read_text(encoding="utf-8"))
