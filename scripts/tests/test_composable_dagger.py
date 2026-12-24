"""CPU checks with disposable native-width teacher checkpoints. No simulator or motion files."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl import modules
from instinct_rl.algorithms import ComposableHeightDagger
from instinct_rl.algorithms.composable_dagger import grouped_mse, validate_student_checkpoint
from instinct_rl.composable_parkour.height_stage2 import GROUP_WEIGHTS, STUDENT_SCHEMA, sample_groups


OBS = {
    "policy": {name: (size,) for name, size in STUDENT_SCHEMA},
    "teacher_loco": {"raw": (368,)},
    "teacher_mirror": {"raw": (448,)},
    **{key: {"id": (1,)} for key in ("teacher_route", "teacher_valid_mask", "sample_group")},
}


def teacher_files(root):
    """Save two distinct normalizers, actor and critic shapes using the native file layout."""
    specs, native = [], []
    teachers = (("loco", 368, 99, "OmniLocoAmpFusionPPO"), ("mirror", 448, 448, "MirrorTeacherPPO"))
    for route, (name, width, critic, algorithm) in enumerate(teachers):
        policy = dict(actor_hidden_dims=[16, 8], critic_hidden_dims=[8], activation="elu")
        actor = modules.ActorCritic({"policy": {"x": (width,)}, "critic": {"x": (critic,)}}, 29, **policy)
        norm = modules.EmpiricalNormalization(width)
        norm(torch.randn(16, width) + route)
        native.append((actor.eval(), norm.eval()))
        folder = root / name
        (folder / "params").mkdir(parents=True)
        config = dict(policy=policy, algorithm=dict(class_name=algorithm),
                      normalizers=dict(policy=dict(class_name="EmpiricalNormalization")))
        (folder / "params/agent.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        path = folder / "model_1.pt"
        torch.save(dict(model_state_dict=actor.state_dict(), policy_normalizer_state_dict=norm.state_dict()), path)
        specs.append(dict(name=name, route_id=route, checkpoint=str(path), obs_group="teacher_" + name,
                          expected_obs_dim=width, expected_action_dim=29, expected_algorithm_class=algorithm,
                          require_normalizer=True))
    return specs, native


class Stage2Tests(unittest.TestCase):
    def test_group_weighting_empty_and_invalid(self):
        group = torch.tensor([0, 0, 0, 1, 3, 4, 4])
        valid = torch.tensor([1, 1, 0, 1, 1, 1, 1]).bool()
        labels = torch.tensor([1., 3., float("nan"), 2., 3., 4., 4.])[:, None].expand(-1, 29)
        prediction = torch.zeros_like(labels, requires_grad=True)
        loss = grouped_mse(prediction, labels, valid, group, torch.tensor(GROUP_WEIGHTS))
        # Group 2 absent. Loco contributes the mean of (1,9), not their sum.
        self.assertAlmostEqual(loss.item(), (4 * 5 + 4 + 9 + 16) / 7, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(prediction.grad[2].abs().sum(), 0)

    def test_rollout_update_resume_and_student_only(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(7)
            root = Path(folder)
            specs, teachers = teacher_files(root)

            def build():
                actor = modules.ActorCritic(OBS, 29, actor_hidden_dims=[256, 128, 128], critic_hidden_dims=[8])
                alg = ComposableHeightDagger(actor, teachers=specs, learning_rate=3e-4, num_mini_batches=3)
                for adapter in alg.teacher_adapters:
                    adapter.configure_action_order([str(i) for i in range(29)])
                    self.assertFalse(adapter.normalizer.training)
                    self.assertFalse(any(p.requires_grad for p in adapter.actor.parameters()))
                norm = modules.EmpiricalNormalization(995)
                alg.configure_policy_normalizer(norm, OBS)
                alg.init_storage(8, 2, OBS, 29)
                return alg, norm

            alg, norm = build()
            self.assertEqual(alg._teacher_rollin_prob(), 1.0)
            group = sample_groups(torch.arange(8))
            route = (group != 0).long()
            self.assertEqual(group.bincount().tolist(), [4, 1, 1, 1, 1])
            valid = torch.ones(8, dtype=torch.bool)
            valid[3] = False
            pack = dict(teacher_loco=torch.randn(8, 368), teacher_mirror=torch.randn(8, 448),
                        sample_group=group[:, None].float(), teacher_route=route[:, None].float(),
                        teacher_valid_mask=valid[:, None].float())
            # An invalid row must never be evaluated by the Mirror teacher.
            pack["teacher_mirror"][3] = float("nan")
            labels = torch.zeros(8, 29)
            for k, (teacher, teacher_norm) in enumerate(teachers):
                chosen = (route == k) & valid
                raw = pack[specs[k]["obs_group"]][chosen]
                labels[chosen] = teacher.act_inference(teacher_norm(raw)).detach()
            steps = []
            with torch.inference_mode():
                for t in range(2):
                    obs = norm(torch.randn(8, 995))
                    steps.append(obs)
                    executed = alg.act_with_obs_pack(obs, None, pack)
                    student = alg.actor_critic.act_inference(obs)
                    torch.testing.assert_close(executed, torch.where(valid[:, None], labels, student))
                    row = dict(group=group, start_index=t * route, completed=(group == 1), correct_side=(group == 4),
                               start_source=t * route, episode_step=torch.ones_like(group), tracking_lost=group < 0,
                               lead=route, fall=(group == 2), error_vx=route.float() + 0.2,
                               error_vy=route.float(), error_wz=route.float())
                    alg.process_env_step(torch.zeros(8, 1), torch.ones(8), dict(stage2=row, observations=pack), obs, None)
            self.assertEqual(norm.count, 16)
            self.assertEqual([a.normalizer.count.item() for a in alg.teacher_adapters], [16, 16])
            self.assertTrue(torch.isfinite(alg.storage.action_labels).all())
            # Every shuffled row must retain the right group, label and validity bit.
            seen = []
            for batch in alg._batches():
                ix = (batch.obs[:, 0, None] == torch.cat(steps)[:, 0]).long().argmax(1)
                seen.extend(ix.tolist())
                torch.testing.assert_close(batch.sample_group, group[ix % 8])
                torch.testing.assert_close(batch.teacher_valid_mask, valid[ix % 8])
                torch.testing.assert_close(batch.action_labels, labels[ix % 8])
            self.assertEqual(sorted(seen), list(range(16)))
            before = alg.actor_critic.actor[0].weight.detach().clone()
            losses, stats = alg.update(0)
            self.assertGreater(losses["total_loss"], 0)
            self.assertFalse(torch.equal(before, alg.actor_critic.actor[0].weight))
            self.assertEqual(stats["Distill/up_mirror/rollin_rate"], 0)
            self.assertEqual(stats["Distill/up_mirror/fall_rate"], 1)
            self.assertEqual(stats["Distill/up_original/full/completion"], 1)
            self.assertEqual(stats["Distill/up_original/rsi/correct_side"], 0)
            self.assertAlmostEqual(stats["Distill/loco/error_vx"].item(), .2)
            # No supervised rows: even an optimizer with existing momentum must leave weights untouched.
            alg.storage.teacher_valid_mask.zero_()
            before = alg.actor_critic.actor[0].weight.detach().clone()
            _, stats = alg.update(999)
            self.assertEqual(stats["Distill/optimizer_steps"], 0)
            self.assertTrue(torch.equal(before, alg.actor_critic.actor[0].weight))
            path = root / "model_1000.pt"
            torch.save(dict(alg.state_dict(), policy_normalizer_state_dict=norm.state_dict()), path)
            state = torch.load(path, weights_only=True)
            with self.assertRaises(ValueError):
                validate_student_checkpoint(dict(state, student_obs_schema=STUDENT_SCHEMA[::-1]))
            resumed, loaded_norm = build()
            resumed.load_state_dict(state)
            loaded_norm.load_state_dict(state["policy_normalizer_state_dict"])
            self.assertEqual(resumed._teacher_rollin_prob(), .5)
            self.assertTrue(resumed.optimizer.state)
            resumed.current_learning_iteration = 2000
            self.assertEqual(resumed._teacher_rollin_prob(), 0)
            obs = loaded_norm.eval()(torch.randn(8, 995))
            self.assertEqual(loaded_norm.count, 16)
            # Zero roll-in still generates all valid teacher labels.
            executed = resumed.act_with_obs_pack(obs, None, pack)
            torch.testing.assert_close(executed, alg.actor_critic.act_inference(obs))
            torch.testing.assert_close(resumed.transition.action_labels, labels)


if __name__ == "__main__":
    unittest.main()
