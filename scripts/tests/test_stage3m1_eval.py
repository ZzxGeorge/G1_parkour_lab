"""CPU checks for the Stage 3M.1 Play plan, paired screening and standalone 995D policy."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

from scripts.composable_parkour import evaluate_stage3m1 as cli
from scripts.sim2sim.play_height_995 import EXPERIMENTS
from scripts.sim2sim.policy import load_height_policy
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinct_rl.composable_parkour.stage2m1_eval import STEP_CASES as MAIN
from instinct_rl.composable_parkour.stage3m1_eval import (
    CASES, EvaluationPlan, FirstAttempts, compare, select_cases, summarize,
)
from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.normalizer import EmpiricalNormalization


def student():
    actor = MlpModel(995, [256, 128, 128], 29, torch.nn.ELU).model
    rms = EmpiricalNormalization(995)
    rms(torch.randn(32, 995))
    return dict(student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                model_state_dict={"actor." + k: v for k, v in actor.state_dict().items()},
                policy_normalizer_state_dict=rms.state_dict())


def snapshot(n):
    names = ("fall", "timeout", "entered", "wrong_edge", "crossed", "completed", "recovered", "follow_success",
             "follow_available", "aux_support", "wrist_support", "knee_support", "aux_before_first",
             "aux_after_first", "first_foot", "second_foot", "correct_side", "extended", "cancelled",
             "cancel_success", "unintended", "changed", "stalled", "no_history")
    row = {k: torch.zeros(n, dtype=torch.bool) for k in names}
    row.update(command=torch.zeros(n, 3), measured=torch.zeros(n, 3), heading=torch.zeros(n),
               entry_command=torch.zeros(n, 3), core_command=torch.zeros(n, 3),
               failure_code=torch.ones(n, dtype=torch.long), lead=torch.full((n,), -1),
               alpha=torch.ones(n), cost=torch.zeros(n), confidence=torch.zeros(n),
               start_distance=torch.full((n,), 2.), entry_speed=torch.full((n,), .8), mirror=torch.zeros(n),
               entry_actual=torch.full((n,), .7), switch_step=torch.full((n,), -1))
    return row


class ScreenTests(unittest.TestCase):
    def test_plan_groups_and_commands(self):
        launcher = NS(add_app_launcher_args=lambda p: p.add_argument("--headless", action="store_true"))
        args = cli.parse_args(launcher, ["--checkpoint", "a.pt", "b.pt", "--baseline", "old.pt", "--headless"])
        self.assertEqual((args.seed, args.episodes, len(args.checkpoint)), (42, 32, 2))
        self.assertEqual(len(CASES), 37)
        self.assertEqual(select_cases("step35_main"), MAIN)
        self.assertEqual(len(select_cases("step35_checks")), 8)
        self.assertEqual(len(select_cases("step35")), 22)
        plan = EvaluationPlan(select_cases("all"), len(CASES), 42, "cpu")
        self.assertEqual(plan.task_group.bincount().tolist(), [7, 4, 4, 11, 11])
        self.assertEqual(plan.step_mode.tolist(), ([0]*7 + [1, 2, 3, 4])*2)
        self.assertEqual(plan.start_source.tolist(), ([0, 0, 1, 1] + [2]*7)*2)
        self.assertEqual(plan.mirror[:4].tolist(), [0, 1, 0, 1])
        torch.testing.assert_close(plan.fixed_speed[:11], torch.tensor([1.2, 1.2, .8, .8, .4, .8, 1.2] + [.8]*4))
        args = cli.parse_args(launcher, ["--checkpoint", "a.pt", "--headless", "--play", "step35_down_compound"])
        self.assertEqual(args.episodes, 1)
        single = EvaluationPlan(select_cases(args.play), 1, 12, "cpu")
        self.assertEqual(single.task_group.item(), 4)
        self.assertEqual(single.step_mode.item(), 4)
        with self.assertRaises(ValueError):
            EvaluationPlan(("step35_down_turn", "step35_up_release"), 2, 1, "cpu")

    def test_actor_and_mujoco_use_the_same_student_without_teachers(self):
        self.assertIn("g1_composable_stage3m1_ppo_995d", EXPERIMENTS)
        weights = student()
        x = torch.randn(2, 995)
        baseline = cli.actor(dict(weights, stage2m1_version=1), "cpu")
        state = dict(weights, stage3m1_version=1)
        policy = cli.actor(state, "cpu")
        self.assertFalse(policy.training or policy[0].training)
        self.assertFalse(any(p.requires_grad for p in policy.parameters()))
        torch.testing.assert_close(baseline(x), policy(x))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model_300.pt"
            torch.save(state, path)
            player = load_height_policy(path)
            self.assertEqual(player.max_forward, 1.2)
            torch.testing.assert_close(torch.from_numpy(player(x[0].numpy())), policy(x)[0])
        for malformed in (dict(weights, stage3_v33c2_version=1), dict(state, student_obs_schema=STUDENT_SCHEMA[::-1])):
            with self.assertRaises(ValueError):
                cli.actor(malformed, "cpu")

    def test_natural_counts_misses_and_follow_falls_without_command_probes(self):
        plan = EvaluationPlan(("step35_up_natural", "step35_up_withdraw", "step35_up_turn"), 9, 42, "cpu")
        scores = FirstAttempts(plan, .02)
        row = snapshot(9)
        row["follow_available"][:2] = True
        row["fall"][:2] = True  # Before the trigger, then after completion.
        for k in ("completed", "recovered", "entered", "follow_success"):
            row[k][1:3] = True
        row["first_foot"][1:3] = True
        row["second_foot"][1] = True
        row["cancelled"][3:6] = True
        row["cancel_success"][3:5] = True
        row["unintended"][5] = True
        done = torch.arange(9) == 0
        self.assertFalse(scores.step(row, done, 1))
        row["completed"][0] = True  # Belongs to a different episode.
        row["core_command"][6, 2] = .9
        self.assertTrue(scores.step(row, torch.ones_like(done), 2))
        result = summarize(scores.rows)
        natural = result["step35_up_natural_all"]
        self.assertEqual(natural["n"], 3)
        self.assertEqual(natural["physical_completion_rate"], 2/3)
        self.assertEqual(natural["recovery_rate"], 2/3)
        self.assertEqual(natural["second_given_first"], .5)
        self.assertEqual(natural["fall_given_completion"], .5)
        self.assertEqual(natural["follow_available"], 2)
        self.assertEqual(natural["follow_given_space"], 0.)
        self.assertEqual(natural["follow_success_rate"], 0.)
        self.assertEqual(result["step35_up_withdraw"]["success_rate"], 2/3)
        self.assertEqual(result["step35_up_withdraw"]["unintended_rate"], 1/3)
        self.assertAlmostEqual(scores.rows[6]["core_command"][2], .9)
        self.assertIsNone(result["step35_up_turn"]["mean_alpha"])
        self.assertIsNone(result["step35_up_turn"]["follow_given_space"])
        baseline = dict(rows=scores.rows, metrics=result)
        changed = [dict(r) for r in scores.rows]
        changed[1].update(follow_success=True, fall=False)
        diff = compare(baseline, dict(rows=changed, metrics=summarize(changed)))
        paired = diff["paired"]["step35_up_natural_all"]
        self.assertEqual(paired["delta"], 0.)
        self.assertEqual(paired["delta_follow_success_rate"], 1/3)
        changed[0]["case"] = "step35_down_natural"
        with self.assertRaises(ValueError):
            compare(baseline, dict(rows=changed, metrics=summarize(changed)))

    def test_multistudent_report_and_changed_initial_state(self):
        n = 3
        cases = ("loco_forward", "climb58_down", "step35_up_original")
        robot = NS(root_link_pos_w=torch.zeros(n, 3), root_link_quat_w=torch.zeros(n, 4),
                   root_com_vel_w=torch.zeros(n, 6), joint_pos=torch.zeros(n, 29), joint_vel=torch.zeros(n, 29))
        terrain = NS(box_pose=torch.zeros(n, 7), slot=torch.zeros(n, dtype=torch.long))
        step35 = NS(source=torch.tensor([0]), group=torch.tensor([0]), start_index=torch.tensor([670]),
                    speed=torch.tensor([1.2]))
        raw = NS(plan=EvaluationPlan(cases, n, 42, "cpu"), step_dt=.02, scene={"robot": NS(data=robot)}, step35=step35,
                 transition=NS(buffer=NS(terrain=terrain)))
        obs = torch.zeros(n, 995)
        row = snapshot(n)
        row["timeout"][0] = True
        row["completed"][1:] = True
        seeds, actions = [], []

        def step(action):
            actions.append(action)
            return obs, None, torch.ones(n), {"stage3m1": row}

        env = NS(device="cpu", max_episode_length=1, unwrapped=raw, seed=seeds.append,
                 reset=lambda: (obs, {}), step=step)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            old, a, b = [Path(folder) / name for name in ("old.pt", "a.pt", "b.pt")]
            weights = student()
            torch.save(dict(weights, stage2m1_version=1), old)
            new = dict(weights, stage3m1_version=1)
            torch.save(new, b)
            args = NS(checkpoint=[a, b], baseline=old, seed=42, episodes=1)
            report = cli.evaluate(env, args, cases, new)
        self.assertEqual(seeds, [42]*3)
        self.assertEqual(len(report["students"]), 2)
        self.assertEqual(report["students"][1]["vs_2m1"]["paired"]["step35_full_all"]["delta"], 0.)
        torch.testing.assert_close(actions[0], actions[-1])
        json.dumps(report, allow_nan=False)
        initial, _ = cli.screen(env, 42, lambda x: x[:, :29], None)
        terrain.slot[2] = 1
        with self.assertRaisesRegex(RuntimeError, "differ"):
            cli.screen(env, 42, lambda x: x[:, :29], initial)
        terrain.slot[2] = 0
        step35.start_index[0] += 1
        with self.assertRaisesRegex(RuntimeError, "differ"):
            cli.screen(env, 42, lambda x: x[:, :29], initial)


if __name__ == "__main__":
    unittest.main()
