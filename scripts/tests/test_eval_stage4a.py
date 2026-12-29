"""The Stage 4A student and C.2 teacher must share starts, switches, and score denominators."""

from collections import Counter
from itertools import product
import unittest

from scripts.sim2sim.eval_stage4a import SCREEN_HEIGHTS, experiment, flat_plan, parse_args
from scripts.sim2sim.eval_v33c2 import CANDIDATE
from scripts.sim2sim.generalization_plan import PAIR_HEIGHTS
from scripts.sim2sim.stage4a_report import paired_tables


class Stage4AEvaluation(unittest.TestCase):
    def options(self, *flags):
        return parse_args(["--checkpoint", "student.jit", "--trials", "2", *flags])

    def test_plan_preserves_screening_starts_and_full_e7_ids(self):
        args = self.options()
        self.assertIsNone(args.teacher_checkpoint)
        cfg, cases = experiment(args)
        self.assertEqual((cfg.seed, cfg.speed, cfg.friction), (42, .8, .6))
        self.assertEqual(Counter(c["suite"] for c in cases), {"sizes": 22, "c1": 8, "c2": 20, "e7": 18})
        self.assertEqual(len(set(c["trial_id"] for c in cases)), len(cases))
        screen = [c for c in cases if c["suite"] == "e7"]
        self.assertEqual({(c["h_up"], c["h_down"]) for c in screen}, set(product(SCREEN_HEIGHTS, repeat=2)))
        full_args = self.options("--full-e7", "--suite", "e7", "--teacher_checkpoint")
        self.assertEqual(full_args.teacher_checkpoint, CANDIDATE)
        _, full = experiment(full_args)
        self.assertEqual(len(full), 2 * len(PAIR_HEIGHTS)**2)
        self.assertTrue(all(c in full for c in screen))
        self.assertEqual({tuple(c["command_plan"]["command"]) for c in flat_plan(cfg)},
                         {(.8, 0., 0.), (1.2, 0., 0.), (0., 0., 1.), (0., 0., -1.), (.8, 0., 1.), (.8, 0., -1.)})

    def test_joint_success_requires_both_outcomes_on_same_start(self):
        _, cases = experiment(self.options("--suite", "sizes"))
        cases = [c for c in cases if c["length"] == 3. and c["direction"] != "DOWN"]
        student = [dict(c, success=(c["direction"] == "UP") == (c["repetition"] == 1), recovered=True,
                        up_recovered=True, failure="") for c in cases]
        teacher = [dict(c, success=c["repetition"] == 1) for c in reversed(student)]
        pairs, rows = paired_tables(cases, dict(teacher=teacher, student=student))
        both, = [g for g in rows if g["metric"] == "stop_and_chain"]
        self.assertEqual((both["student_count"], both["teacher_count"], both["delta_pp"]), (0, 1, -50.))
        self.assertEqual(Counter(r["outcome"] for r in pairs),
                         {"student_lost": 1, "student_gained": 1, "both_passed": 1, "both_failed": 1})
        teacher[0]["start_y"] += .1
        with self.assertRaisesRegex(ValueError, "Mismatched teacher"):
            paired_tables(cases, dict(teacher=teacher, student=student))

    def test_recovery_and_command_response_use_own_denominators(self):
        _, cases = experiment(self.options("--suite", "c2"))
        cases = [c for c in cases if c["direction"] == "UP" and c["variant"] == "left"]
        student = [dict(c, success=False, failure="untriggered", up_recovered=True, intervened=False) for c in cases]
        teacher = [dict(c, intervened=True, success=True, failure="") for c in student]
        _, stats = paired_tables(cases, dict(teacher=teacher, student=student))
        by_name = {r["metric"]: r for r in stats}
        self.assertEqual(by_name["recovery"]["student_count"], 2)
        self.assertEqual(by_name["success"]["delta_pp"], -100.)
        self.assertEqual(by_name["response_given_recovery"]["teacher_n"], 2)
        self.assertEqual(by_name["response_given_recovery"]["student_n"], 0)
        self.assertIsNone(by_name["response_given_recovery"]["delta_pp"])
        _, solo = paired_tables(cases, dict(student=student))
        self.assertNotIn("teacher_rate", solo[0])


if __name__ == "__main__":
    unittest.main()
