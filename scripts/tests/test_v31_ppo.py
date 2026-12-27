"""V3.1 CPU integration, using actual PPO updates and synthetic 995D checkpoints."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_v3_ppo import OnPolicyRunner, V3Scene, load_height_policy, run, source_weights
from instinct_rl.composable_parkour.transition_sampling import UP, DOWN, REF


class V31Scene(V3Scene):
    def __init__(self):
        super().__init__()
        self.core_ticks = torch.zeros_like(self.group)
        self.core_duration = torch.full_like(self.group, 133)
        self.root_error = torch.full((self.num_envs,), .2)
        self.joint_rmse = torch.full_like(self.root_error, .3)
        self.just_recovered = torch.zeros_like(self.group, dtype=torch.bool)
        self.core_timeout = torch.zeros_like(self.just_recovered)

    def get_observations(self):
        raw, info = super().get_observations()
        pack = info["observations"]
        pack["v3_state"][1, 3] = REF
        pack["action_keep"][1].zero_()  # successful but outside online trust
        return raw, info

    def step(self, action):
        self.core_ticks.add_(1)
        self.just_recovered[1] = len(self.record) == 3
        raw, reward, done, info = super().step(action)
        # A real failure coinciding with a simulator timeout must not bootstrap.
        self.core_timeout[4] = done[4] = info["time_outs"][4, 0] = True
        return raw, reward, done, info


def make_runner(folder, fusion=None, **kwargs):
    with patch.dict(run.__globals__, {"JointScene": V31Scene}):
        return run(folder, fusion, class_name="ComposableV31PPO", replay_capacity=32, replay_batch_size=4, **kwargs)


class V31PolicyTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(OnPolicyRunner.learn.__globals__, {"store_code_state": Mock()}))
        stack.enter_context(patch("torch.cuda.mem_get_info", return_value=(0, 0)))
        stack.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(77)

    def test_collection_update_resume_and_deployment(self):
        student, fusion = source_weights(self.folder)
        runner = make_runner(self.folder, fusion)
        runner.initialize_from_student(student)
        alg = runner.alg
        runner.learn(1)
        pool = alg.replay
        self.assertTrue(pool.frozen)
        self.assertEqual((pool.size, pool.successful_episodes), (4, 1))
        self.assertEqual(pool.ticks[:4].tolist(), list(range(4)))
        self.assertTrue(alg.storage.dones[:, 4].all())
        torch.testing.assert_close(alg.storage.rewards[:, 4, 0], torch.full((4,), .125))
        raw = torch.stack(runner.env.record)[:, 1]
        torch.testing.assert_close(pool.data[:4, :995], raw)
        target = raw.clone()
        target[:, 527:530] = torch.tensor([.8, 0., 0.])
        expected = alg.reference_policy.act_inference(alg.reference_normalizer(target))
        torch.testing.assert_close(pool.data[:4, 995:], expected)
        self.assertFalse(alg.storage.keep_weights.any())
        actor = [p.detach().clone() for p in alg.actor_critic.actor.parameters()]
        runner.learn(1)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(actor, alg.actor_critic.actor.parameters())))
        logs = alg.transition_metrics()
        self.assertEqual(logs["V31/bc/up/valid_samples"], 8.)
        self.assertEqual(logs["V31/bc/down/valid_samples"], 4.)
        self.assertAlmostEqual(logs["V31/bc/up/early_valid_fraction"], 2/3)
        self.assertAlmostEqual(logs["V31/bc/down/root_error"], .2)
        for key, coef in (("up", .5), ("down", .25)):
            prefix = f"V31/bc/{key}/"
            self.assertAlmostEqual(logs[prefix + "weighted_loss"], coef * logs[prefix + "mse"])
            self.assertGreater(logs[prefix + "grad_norm_ratio"], 0.)
        self.assertGreater(logs["V31/replay/replay_mse"], 0.)
        self.assertAlmostEqual(logs["V31/replay/replay_weighted_loss"], .25 * logs["V31/replay/replay_mse"])
        self.assertLessEqual(abs(logs["V31/replay/grad_cosine"]), 1.00001)
        self.assertIn("V3/bc/grad_cosine", logs)
        file = self.folder / "model_2.pt"
        restored = make_runner(self.folder)
        restored.load(file)
        self.assertEqual(restored.current_learning_iteration, 2)
        self.assertTrue(restored.alg.replay.frozen)
        torch.testing.assert_close(pool.state_dict(), restored.alg.replay.state_dict())
        playback = load_height_policy(file)
        torch.testing.assert_close(torch.from_numpy(playback(raw[1].numpy())),
                                   restored.get_inference_policy()(raw)[1])
        restored.learn(1)
        torch.testing.assert_close(pool.state_dict(), restored.alg.replay.state_dict())

    def test_independent_means_replay_gradients_and_distribution(self):
        alg = make_runner(self.folder, critic_warmup_iterations=0, loco_amp_enabled=False,
                          skill_keep_coef=0.).alg
        self.assertTrue(alg._skill_enabled)
        batch = next(alg.storage.mini_batch_generator(1))
        groups = alg.groups[batch.env_ids]
        walk, up, down = groups == 0, groups == UP, groups == DOWN
        batch.keep_weights.copy_(torch.stack((walk, ~walk), 1))
        mean = alg.actor_critic.act_inference(batch.obs).detach()
        batch.keep_actions.copy_(mean + (walk + 2 * up + 3 * down)[:, None])
        pool = alg.replay
        pool.size = 1
        pool.ticks[0] = 10
        pool.data[0].normal_()
        expected = alg.actor_critic.act_inference(alg._normalizer_template(pool.data[:1, :995]))
        replay = (expected - pool.data[:1, 995:]).square().mean()
        losses, _, stats = alg.compute_losses(batch)
        self.assertNotIn("skill_keep", losses)
        for key, value in (("walk_bc", 1.), ("up_bc", 4.), ("down_bc", 9.)):
            self.assertAlmostEqual(losses[key].item(), value, places=5)
        self.assertAlmostEqual(stats["Transition/keep/ref_loss"].item(), .5*4 + .25*9, places=5)
        torch.testing.assert_close(losses["replay"], replay)
        torch.testing.assert_close(alg.actor_critic.action_mean, mean)
        params = tuple(alg.actor_critic.actor.parameters())
        torch.testing.assert_close(torch.autograd.grad(losses["replay"], params),
                                   torch.autograd.grad(replay, params))
        batch.keep_weights[up] = 0.
        losses, _, _ = alg.compute_losses(batch)
        self.assertEqual(losses["up_bc"].item(), 0.)
        self.assertAlmostEqual(losses["down_bc"].item(), 9., places=5)

    def test_pooled_ablation(self):
        alg = make_runner(self.folder, split_skill_bc=False, replay_enabled=False,
                          critic_warmup_iterations=0, loco_amp_enabled=False).alg
        self.assertIsNone(alg.replay)
        batch = next(alg.storage.mini_batch_generator(1))
        batch.keep_weights[:, 1] = 1.
        losses, _, _ = alg.compute_losses(batch)
        self.assertIn("skill_keep", losses)
        self.assertTrue({"up_bc", "down_bc", "replay"}.isdisjoint(losses))


if __name__ == "__main__":
    unittest.main()
