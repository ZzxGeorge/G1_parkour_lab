"""Stage 3 V3: live student commands, frozen labels, gradient probes and standalone replay."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_joint_ppo import JointScene, OnPolicyRunner, load_height_policy, run, source_weights
from instinct_rl.composable_parkour.joint_learner import walking_input


class V3Scene(JointScene):
    joint_config = {"v3": {}}

    def get_obs_format(self):
        return dict(super().get_obs_format(), v3_state={"state": (5,)})

    def get_observations(self):
        raw, info = super().get_observations()
        raw[:, 527:530] = torch.tensor([0., -.4, 0.])
        obs = info["observations"]
        aux = torch.zeros(self.num_envs, 5)
        aux[:, 0] = .8
        aux[:, 3] = torch.tensor([0, 0, 0, 0, 1, 2, 0, 1])
        aux[:, 4] = self.group != 0
        obs["v3_state"] = aux
        obs["joint_state"][:, 36] = 1. - aux[:, 4]
        obs["action_keep"].fill_(1.)  # mode must still select only one teacher
        obs["action_keep"][2].zero_()  # a NATURAL sample too far from its reference
        return raw, info


def v3_runner(folder, fusion=None, **kwargs):
    with patch.dict(run.__globals__, {"JointScene": V3Scene}):
        return run(folder, fusion, class_name="ComposableV3PPO", **kwargs)


class V3PolicyTests(unittest.TestCase):
    def test_live_command_bc_and_deployment(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(OnPolicyRunner.learn.__globals__, {"store_code_state": Mock()}), \
                patch("torch.cuda.mem_get_info", return_value=(0, 0)), torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            folder = Path(tmp)
            student, fusion = source_weights(folder)
            runner = v3_runner(folder, fusion)
            runner.initialize_from_student(student)
            a, s = runner.alg, runner.alg.storage
            runner.learn(1)
            self.assertFalse(s.keep_weights.any())
            runner.learn(1)
            self.assertFalse((s.keep_weights.sum(-1) > 1).any())
            self.assertFalse(a.valid[:, runner.env.group != 0].any())
            self.assertTrue(a.valid[:, 3].all())
            raw = runner.env.record[4]
            torch.testing.assert_close(raw[:, 527:530], torch.tensor([[0., -.4, 0.]]).expand(8, -1))
            torch.testing.assert_close(s.observations[0], a.reference_normalizer(raw))
            ids = [1, 4, 5, 7]
            target = raw[ids].clone()
            target[:, 527:530] = torch.tensor([.8, 0., 0.])
            expected = a.reference_policy.act_inference(a.reference_normalizer(target))
            torch.testing.assert_close(s.keep_actions[0, ids], expected)
            self.assertFalse(s.keep_weights[0, 2].any())
            walk = walking_input(raw[:1], torch.tensor([.9]))
            torch.testing.assert_close(s.keep_actions[0, :1], a.fusion_actor(a.fusion_rms(walk)))
            metrics = a.transition_metrics()
            self.assertEqual(metrics["V3/bc/natural/valid_fraction"], .5)
            self.assertEqual(metrics["V3/bc/near/valid_fraction"], 1.)
            self.assertEqual(metrics["V3/bc/ref/valid_fraction"], 1.)
            self.assertAlmostEqual(metrics["V3/bc/ref/mse"], (s.mu[:, 5] - s.keep_actions[:, 5]).square().mean().item())
            self.assertGreater(metrics["V3/bc/grad_norm_ratio"], 0.)
            self.assertLessEqual(abs(metrics["V3/bc/grad_cosine"]), 1.00001)

            file = folder / "model_2.pt"
            state = torch.load(file, weights_only=True)
            self.assertEqual(state["stage3_v3_version"], 1)
            self.assertNotIn("stage3_joint_version", state)
            with self.assertRaisesRegex(ValueError, "Stage 3 joint"):
                run(folder).load(file)
            resumed = v3_runner(folder)
            resumed.load(file)
            self.assertEqual(resumed.current_learning_iteration, 2)
            self.assertFalse(resumed.alg.in_critic_warmup)
            torch.testing.assert_close(resumed.alg.prior.model.state_dict(), a.prior.model.state_dict())
            playback = load_height_policy(file)
            torch.testing.assert_close(torch.from_numpy(playback(raw[1].numpy())),
                                       resumed.get_inference_policy()(raw)[1])

    def test_probe_does_not_modify_training_gradients(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                torch.random.fork_rng(devices=[]):
            torch.manual_seed(79)
            a = v3_runner(Path(tmp), critic_warmup_iterations=0, loco_amp_enabled=False).alg
            batch = next(a.storage.mini_batch_generator(1))
            batch.advantages.normal_()
            batch.keep_weights[::2, 1] = 1.
            batch.keep_actions.normal_()
            params = tuple(a.actor_critic.actor.parameters())

            def gradients(probe):
                a._probe = probe
                losses, _, _ = a.compute_losses(batch)
                self.assertTrue(all(p.grad is None for p in params))
                return torch.autograd.grad(losses["surrogate_loss"] + .25 * losses["skill_keep"], params)

            torch.testing.assert_close(gradients(True), gradients(False))


if __name__ == "__main__":
    unittest.main()
