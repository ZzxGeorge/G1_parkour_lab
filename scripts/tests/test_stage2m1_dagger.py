"""Stage 2M.1 runner, routing, resume and standalone 995D actor checks on CPU."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl import modules
from instinct_rl.algorithms.composable_dagger import grouped_mse
from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from scripts.sim2sim.policy import load_height_policy
from scripts.tests.test_composable_dagger import teacher_files
from scripts.tests.test_omni_loco_amp import OnPolicyRunner


OBS = {
    "policy": {name: (width,) for name, width in STUDENT_SCHEMA},
    "teacher_step35": {"raw": (448,)}, "teacher_fusion": {"raw": (368,)},
    **{key: {"id": (1,)} for key in ("teacher_route", "teacher_valid_mask", "task_group")},
}
POLICY = dict(actor_hidden_dims=[256, 128, 128], critic_hidden_dims=[8], activation="elu")


def experts(root):
    (fusion, step), _ = teacher_files(root)
    step.update(name="step35", obs_group="teacher_step35", expected_algorithm_class="Step35TeacherPPO")
    params = Path(step["checkpoint"]).parent / "params/agent.yaml"
    params.write_text(params.read_text().replace("MirrorTeacherPPO", "Step35TeacherPPO"))
    fusion.update(name="fusion", route_id=2, obs_group="teacher_fusion")
    c2 = modules.ActorCritic(OBS, 29, **dict(POLICY, critic_hidden_dims=[17]))
    rms = modules.EmpiricalNormalization(995)
    rms(torch.randn(32, 995) + 1.5)
    path = root / "model_3000.pt"
    torch.save(dict(stage3_v33c2_version=1, student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                    policy_normalizer_state_dict=rms.state_dict(), model_state_dict=c2.state_dict(), iter=3000), path)
    return [dict(name="c2", route_id=0, obs_group="policy", checkpoint=str(path), expected_obs_dim=995,
                 expected_action_dim=29, require_normalizer=True), step, fusion]


class Sampler:
    def __init__(self):
        self.exposure = 0

    def record(self, row, done, valid, rollin):
        self.exposure += int(((row["task_group"] >= 3) & valid & ~rollin).sum())

    def update(self):
        return {}

    def state_dict(self):
        return {"exposure": self.exposure}

    def load_state_dict(self, state):
        self.exposure = state["exposure"]


class Env:
    num_envs, num_actions, num_rewards = 8, 29, 1

    def __init__(self):
        offset = torch.zeros(8, 29)
        term = SimpleNamespace(_joint_names=G1_JOINT_ORDER, _joint_ids=list(range(29)), _scale=1., _offset=offset,
                               cfg=SimpleNamespace(use_default_offset=True, clip=None))
        self.unwrapped = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda key: term),
                                         scene={"robot": SimpleNamespace(data=SimpleNamespace(default_joint_pos=offset))},
                                         step35=SimpleNamespace(rsi=Sampler()))
        self.group = torch.tensor([0, 1, 2, 3, 3, 4, 4, 4])
        self.done = torch.tensor([1, 0, 0, 0, 1, 1, 1, 1]).bool()

    def get_obs_format(self):
        return OBS

    def reset(self):
        route = torch.tensor([0, 0, 0, 1, 1, 2, 1, 1])
        valid = torch.arange(8) != 4
        step = torch.randn(8, 448)
        step[4] = torch.nan
        self.pack = dict(task_group=self.group[:, None].float(), teacher_route=route[:, None].float(),
                         teacher_valid_mask=valid[:, None].float(), policy=torch.randn(8, 995),
                         teacher_step35=step, teacher_fusion=torch.randn(8, 368))
        return self.pack["policy"], {"observations": self.pack}

    def step(self, action):
        self.executed = action
        group, done = self.group, self.done
        row = dict(task_group=group, start_source=torch.tensor([0, 0, 0, 0, 2, 2, 1, 0]),
                   step35_group=torch.tensor([-1, -1, -1, 0, -1, -1, 2, 3]), episode_step=group*0 + 1,
                   matched=group < 0, trigger_distance=group.float(), start_distance=group.float(),
                   completed=group == 4, first_foot=group == 4, second_foot=group == 4, recovered=group < 0,
                   alpha=group.float() * 0 + .9, lead=group * 0, fall=group == 3, aux_support=group < 0,
                   failure_code=(group == 3).long(), follow_available=group < 0, correct_side=group == 4,
                   stalled=group == 3, extended=group == 4, missed=group == 3)
        obs, infos = self.reset()
        obs[:, -29:] = torch.where(done[:, None], 0., action)
        return obs, torch.zeros(8, 1), done, dict(infos, stage2m1=row)


def runner(specs, resume=False):
    cfg = dict(num_steps_per_env=1, save_interval=250, frozen_normalizers=["policy"],
               normalizers={"policy": dict(class_name="EmpiricalNormalization")},
               policy=dict(class_name="ActorCritic", **POLICY),
               algorithm=dict(class_name="Stage2M1DAgger", teachers=specs, resume_training=resume,
                              training_settings={"step35_level": 2}, num_mini_batches=2))
    return OnPolicyRunner(Env(), cfg)


class Stage2M1Tests(unittest.TestCase):
    def test_weighted_masked_task_means(self):
        labels = torch.tensor([1., 3., 2., 4., float("nan")])[:, None].expand(-1, 29)
        group = torch.tensor([0, 0, 2, 3, 3])
        weights = torch.tensor([.4, .15, .15, .15, .15])
        loss = grouped_mse(torch.zeros_like(labels), labels, torch.arange(5) < 4, group, weights)
        self.assertAlmostEqual(float(loss), (.4 * 5 + .15 * 4 + .15 * 16) / .7, places=5)

    def test_frozen_initial_labels_history_update_resume_and_player(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(42)
            specs = experts(Path(folder))
            run = runner(specs)
            alg = run.alg
            run.train_mode()
            rms = run.normalizers["policy"]
            before = alg.c2.actor[0].weight.clone()
            self.assertFalse(rms.training)
            self.assertNotEqual(rms.mean.data_ptr(), alg.c2.normalizer.mean.data_ptr())
            self.assertNotEqual(alg.actor_critic.actor[0].weight.data_ptr(), alg.c2.actor[0].weight.data_ptr())
            self.assertFalse(alg.optimizer.state)
            self.assertFalse(any(p.requires_grad for p in alg.actor_critic.critic.parameters()))
            self.assertFalse(any(p.requires_grad for t in alg.teacher_adapters for p in t.actor.parameters()))

            with torch.inference_mode():
                pack = run.env.pack
                obs = run._normalize_observation_pack(pack)
                pred = alg.c2.act(pack["policy"])
                torch.testing.assert_close(alg.actor_critic.act_inference(obs[0]), pred)
                labels = torch.zeros(8, 29)
                for spec, teacher in zip(alg.specs, alg.teacher_adapters):
                    rows = (pack["teacher_route"].flatten() == spec.route_id) & pack["teacher_valid_mask"].flatten().bool()
                    labels[rows] = teacher.act(pack[spec.obs_group][rows])
                run.rollout_step(*obs)
                takeover = torch.tensor([0, 0, 0, 1, 0, 1, 1, 1]).bool()
                torch.testing.assert_close(run.env.executed, torch.where(takeover[:, None], labels, pred))
                torch.testing.assert_close(alg.storage.action_labels[0], labels)
                torch.testing.assert_close(alg.sample_groups[0], run.env.group)
                self.assertEqual(int(rms.count), 32)
            losses, stats = alg.update(0)
            self.assertGreater(float(losses["total_loss"]), 0)
            self.assertEqual(float(stats["Distill/step35_up/valid_fraction"]), .5)
            self.assertEqual(float(stats["Distill/loco/rollin_fraction"]), 0.)
            self.assertEqual(alg.transition_metrics()["Step35/up/natural/match_rate"], 0.)
            self.assertEqual(alg.transition_metrics()["Step35/down/rsi/alpha_0.90_to_0.95"], 1.)
            torch.testing.assert_close(alg.c2.actor[0].weight, before)
            self.assertFalse(torch.equal(alg.actor_critic.actor[0].weight, before))
            alg.storage.teacher_valid_mask.zero_()
            trained = alg.actor_critic.actor[0].weight.detach().clone()
            _, stats = alg.update(999)
            self.assertEqual(stats["Distill/optimizer_steps"], 0)
            torch.testing.assert_close(trained, alg.actor_critic.actor[0].weight)
            alg.sampler.exposure = 77
            run.current_learning_iteration = 1000
            path = Path(folder) / "model_1000.pt"
            run.save(path)
            restored = runner(specs, resume=True)
            self.assertEqual(int(restored.normalizers["policy"].count), 0)
            restored.load(path)
            self.assertEqual(restored.alg._teacher_rollin_prob(), .5)
            self.assertEqual(restored.alg.sampler.exposure, 77)
            self.assertTrue(restored.alg.optimizer.state)
            torch.testing.assert_close(restored.alg.actor_critic.actor[0].weight, trained)
            self.assertEqual(int(restored.normalizers["policy"].count), 32)
            sample = torch.randn(1, 995)
            expected = run.get_inference_policy()(sample).detach()[0]
            for spec in specs:
                Path(spec["checkpoint"]).unlink()
            player = load_height_policy(path)
            self.assertEqual(player.max_forward, 1.2)
            torch.testing.assert_close(torch.from_numpy(player(sample[0].numpy())), expected)


if __name__ == "__main__":
    unittest.main()
