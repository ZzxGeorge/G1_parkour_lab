"""Stage 2M.1 paired evaluation contracts without Isaac Sim."""

from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from scripts.composable_parkour import evaluate_stage2m1 as cli
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinct_rl.composable_parkour.stage2m1_eval import CASES, EvaluationPlan, FirstAttempts, compare, select_cases, summarize
from instinct_rl.composable_parkour.transition_sampling import StartSampler, TransitionSettings
from instinct_rl.composable_parkour.v321_commands import V321CommandCfg


class ScreenTests(unittest.TestCase):
    def test_paired_reset_and_independent_full_teacher(self):
        n = 2
        raw = NS(plan=EvaluationPlan(("loco_forward", "step35_up_original"), n, 42, "cpu"), step_dt=.02)
        robot = NS(root_link_pos_w=torch.zeros(n, 3), root_link_quat_w=torch.zeros(n, 4),
                   root_com_vel_w=torch.zeros(n, 6), joint_pos=torch.zeros(n, 29), joint_vel=torch.zeros(n, 29))
        raw.scene = {"robot": NS(data=robot)}
        terrain = NS(box_pose=torch.zeros(n, 7), slot=torch.zeros(n))
        raw.transition = NS(buffer=NS(terrain=terrain))
        obs = torch.zeros(n, 995)
        info = {"observations": {"teacher_step35": torch.ones(n, 448)}}
        flags = torch.zeros(n, dtype=torch.bool)
        raw.stage2m1_step = dict(command=torch.zeros(n, 3), measured=torch.zeros(n, 3), heading=torch.zeros(n),
                                completed=~flags, fall=flags, entered=flags, wrong_edge=flags,
                                timeout=~flags, crossed=flags)
        actions = []

        def step(action):
            actions.append(action.clone())
            return obs, None, ~flags, info

        env = NS(num_envs=n, max_episode_length=2, unwrapped=raw, seed=lambda seed: None,
                 reset=lambda: (obs, info), step=step)
        initial, rows = cli.screen(env, 42, lambda x: x[:, :29], None)
        self.assertEqual(len(rows), 2)
        _, teacher = cli.screen(env, 42, lambda x: x[:, :29], initial, full_only=True)
        self.assertEqual([r["env_id"] for r in teacher], [1])
        self.assertEqual(actions[-1].sum(), 29.)
        robot.root_link_pos_w[0, 0] += .1
        with self.assertRaisesRegex(RuntimeError, "differ"):
            cli.screen(env, 42, lambda x: x[:, :29], initial)

    def test_cases_and_actor(self):
        from instinct_rl.modules.mlp import MlpModel
        from instinct_rl.modules.normalizer import EmpiricalNormalization

        args = cli.parse_args(NS(add_app_launcher_args=lambda p: None), ["--checkpoint", "student.pt",
                              "--baseline", "c2.pt", "--group", "step35_natural"])
        self.assertEqual(args.episodes, 32)
        plan = EvaluationPlan(select_cases(args.group), 6, 42, "cpu")
        self.assertEqual(plan.task_group.tolist(), [3]*3 + [4]*3)
        self.assertTrue((plan.start_source == 2).all())
        torch.testing.assert_close(plan.fixed_speed, torch.tensor([.4, .8, 1.2]*2))
        full = EvaluationPlan(select_cases("step35_full"), 4, 42, "cpu")
        self.assertEqual(full.mirror.tolist(), [0, 1, 0, 1])
        self.assertTrue((full.start_source == 0).all())
        self.assertTrue((full.fixed_speed == 1.2).all())
        policy = MlpModel(995, [256, 128, 128], 29, nn.ELU).model
        rms = EmpiricalNormalization(995)
        x = torch.randn(2, 995)
        rms(x)
        rms.eval()
        state = dict(student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                     model_state_dict={"actor."+k: v for k, v in policy.state_dict().items()},
                     policy_normalizer_state_dict=rms.state_dict())
        for key in ("stage2m1_version", "stage3_v33c2_version"):
            actor = cli.actor(dict(state, **{key: 1}), "cpu")
            self.assertFalse(actor[0].training)
            torch.testing.assert_close(actor(x), policy(rms(x)))

    def test_paired_c2_plan(self):
        n = 2*len(CASES)
        plan = EvaluationPlan(CASES, n, 42, "cpu")
        ids = (plan.task_group < 3).nonzero(as_tuple=True)[0]
        group = plan.task_group[ids]
        def zeros():
            return torch.zeros_like(group)
        terrain = NS(slot=zeros(), short_box=zeros().bool(), height_bin=zeros(),
                     delta_h=zeros().float(), yaw=zeros().float(), offset=zeros().float())
        buf = NS(terrain=terrain, cache=NS(edge_origin=torch.zeros(4, 3)), edge_origin=torch.ones(len(ids), 3))
        stage = NS(buffer=buf, dt=.02, trigger_distance=torch.where(group == 2, .2, .4),
                   v3=NS(commands=V321CommandCfg()), tick=zeros(), deadline=zeros(),
                   commands=NS(approach=zeros(), requires_cross=zeros().bool(), cancelled=zeros().bool()),
                   begin_action=lambda cmd, ids: None)
        plan.c2_terrain(buf, ids)
        self.assertEqual((terrain.slot == 15).sum(), 4)
        sampler = StartSampler(TransitionSettings(), "cpu", stage.dt)

        def draw():
            return plan.c2_starts(stage, ids, sampler.sample(group, torch.tensor([2, 2])))

        initial = draw()
        torch.testing.assert_close(initial, draw())
        stage.wait = initial.wait
        self.assertTrue((initial.distance[(group == 2) & terrain.short_box] <= .40).all())
        cmd = torch.zeros(n, 3)
        plan.publish(stage, ids, cmd)
        self.assertTrue((cmd[ids[group != 0]] == 0).all())
        stage.tick[:] = (stage.wait + (plan.arc_begin[ids]+.1)/.02).long()
        plan.publish(stage, ids, cmd)
        self.assertTrue((cmd[plan.arc, 2].abs() == .7).all())
        stage.tick.fill_(300)
        plan.publish(stage, ids, cmd)
        self.assertTrue((cmd[plan.change, 2].abs() == 1.).all())
        self.assertTrue((cmd[plan.task_group >= 3] == 0).all())
        plan.publish(stage, ids[:0], cmd)
        self.assertEqual(stage.deadline[0], 500)

    def test_physical_outcomes_survive_early_reset_and_missing_match(self):
        plan = EvaluationPlan(("step35_up_natural",), 2, 42, "cpu")
        score = FirstAttempts(plan, .02)
        ok = torch.tensor([False, True])
        row = dict(command=torch.zeros(2, 3), measured=torch.zeros(2, 3), heading=torch.zeros(2),
                   completed=ok, fall=~ok, matched=~ok & ok, timeout=~ok & ok, entered=ok, recovered=ok,
                   correct_side=ok, lead=torch.tensor([-1, 0]), first_foot=ok, second_foot=ok,
                   aux_support=~ok & ok, alpha=torch.ones(2), start_distance=torch.tensor([2., 2.5]),
                   stalled=~ok, follow_available=ok, failure_code=(~ok).long())
        self.assertFalse(score.step(row, ~ok, 1))
        self.assertTrue(score.step(dict(row, completed=~ok | ok), ~ok | ok, 2))
        metrics = summarize(score.rows)["step35_up_natural"]
        self.assertEqual(metrics["success_rate"], .5)
        self.assertEqual(metrics["matched_rate"], 0.)
        self.assertEqual(metrics["success_given_trigger"], 1.)
        self.assertEqual(metrics["unknown_first_rate"], .5)
        self.assertEqual(metrics["failures"], {"fall": 1})

    def test_heading_wrap_and_paired_drop(self):
        plan = EvaluationPlan(("loco_forward",), 1, 42, "cpu")
        score = FirstAttempts(plan, .02)
        x = torch.tensor([False])
        row = dict(command=torch.zeros(1, 3), measured=torch.zeros(1, 3), heading=torch.tensor([3.13]),
                   completed=x, fall=x, timeout=~x, entered=x, wrong_edge=x, crossed=x)
        score.step(row, x, 1)
        row["heading"].fill_(-3.13)
        for i in range(2, 26):
            score.step(row, ~x if i == 25 else x, i)
        self.assertAlmostEqual(score.rows[0]["heading_drift_deg"], 1.3284, places=3)
        self.assertTrue(score.rows[0]["success"])
        base = dict(rows=score.rows, metrics=summarize(score.rows))
        failure = [dict(score.rows[0], success=False)]
        result = compare(base, dict(rows=failure, metrics=summarize(failure)))
        self.assertEqual(result["review_drops"], ["loco_forward"])
        self.assertEqual(result["paired"]["loco_forward"]["losses"], 1)


if __name__ == "__main__":
    unittest.main()
