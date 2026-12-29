"""Scheduling, verification and exact experiment reuse without a training dependency."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from scripts.sim2sim.eval_generalization import save_json
from scripts.sim2sim.eval_v33c import check_prefixes, parse_args, DEFAULT_CHECKPOINT
from scripts.sim2sim.generalization_plan import H0, Protocol, make_plan
from scripts.sim2sim.v33c_plan import SUITES, arc_followups, plan_cases, protocol
from scripts.sim2sim.v33c_reuse import matched_rows, sources


class V33CPlan(unittest.TestCase):
    def test_paired_geometry_and_suites(self):
        args = parse_args([])
        self.assertEqual((args.trials, args.seed, args.workers), (20, 42, 8))
        self.assertEqual(DEFAULT_CHECKPOINT.name, "model_2500.pt")
        full = plan_cases(protocol(20, 42), SUITES)
        self.assertEqual(Counter(c["suite"] for c in full), dict(c1=80, c2=200, c3=780, e6=80, e7=120))
        self.assertEqual(len({c["trial_id"] for c in full}), len(full))
        smoke = plan_cases(protocol(2, 42), SUITES)
        self.assertEqual(smoke, [c for c in full if c["repetition"] <= 2])
        positions = {}
        for c in smoke:
            coords = tuple(c[k] for k in ("start_x", "start_y", "start_yaw_deg", "spawn", "surfaces"))
            self.assertEqual(coords, positions.setdefault(c["prefix_id"], coords))
            if c["variant"] == "angle":
                self.assertEqual(c["angle_deg"], c["start_yaw_deg"])
                self.assertTrue(c["h_up"] == H0 or abs(c["angle_deg"]) <= 15.)
            if c["variant"] == "width":
                self.assertLess(c["width"], 3.)
            if c["variant"] == "short_chain":
                self.assertIn(c["prefix_id"] + "-length", {b["trial_id"] for b in smoke})
        self.assertEqual(parse_args(["--suite", "regression"]).suite, ["e6", "e7", "heading"])

    def test_prefix_mismatch_and_wrong_tick_are_not_poolable(self):
        rows = [dict(c, trigger_step=33, command_step=34, prefix_hash="same", intervened=True,
                     too_late=False, pre_failure=False, end_hash=c["variant"], baseline_end_hash="forward")
                for c in plan_cases(protocol(1, 42), ("c1",))]
        self.assertTrue(all(r["matched"] for r in check_prefixes(rows)))
        rows[0]["baseline_end_hash"] = "different"
        rows[1]["prefix_hash"] = "different"
        rows[2]["command_step"] = 33
        self.assertEqual([r["matched"] for r in check_prefixes(rows)], [False, False, False, True])

    def test_arc_confirmation_uses_only_paired_losses(self):
        cfg = protocol(2, 42)
        rows = [dict(c, recovered=True, intervened=True) for c in plan_cases(cfg, ("c2",))]
        left, right = [c for c in rows if c["direction"] == "UP" and c["repetition"] == 1
                       and c["variant"] in ("left", "right")]
        left.update(intervened=False, recovered=False)
        self.assertEqual(arc_followups(cfg, rows), [])
        right.update(recovered=False)
        extra = arc_followups(cfg, rows)
        self.assertEqual([(c["variant"], c["direction"]) for c in extra], [("arc_right", "UP")] * 2)
        self.assertEqual(extra[0]["start_x"], right["start_x"])
        self.assertEqual(extra[0]["command_plan"]["command"], [.8, 0., -1.])

    def test_reuse_matches_pose_protocol_and_model_not_sweep_index(self):
        cfg = protocol(2, 42)
        target = plan_cases(cfg, ("e7",))
        old = Protocol(experiments=(7,), trials=1, up_heights=(.55, H0), down_heights=(H0,))
        case = make_plan(old)[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "successes").mkdir()
            meta = dict(control_hz=50, support={}, contact_threshold_n=100., max_flight_s=.34,
                        max_exit_speed_mps=1.65, walking_support_s=.2, protocol=asdict(old),
                        versions=dict(mujoco="3", torch="2", numpy="2"), checkpoint={"sha256": "B"})
            config = dict(meta, sha256="B", protocol=asdict(cfg))
            save_json(folder / "config.json", meta)
            save_json(folder / "plan.json", [case])
            record = folder / "successes" / (case["trial_id"] + ".json")
            save_json(record, dict(case, success=True))
            runs = list(sources([folder], config))
            paired = matched_rows(runs, target)
            self.assertEqual(list(paired), ["E7-003-0001"])
            self.assertFalse(list(sources([folder], dict(config, sha256="other"))))
            self.assertFalse(list(sources([folder], dict(config, protocol=dict(asdict(cfg), speed=.9)))))
            save_json(record, dict(case, success=True, start_x=case["start_x"]+.01))
            self.assertFalse(matched_rows(runs, target))
