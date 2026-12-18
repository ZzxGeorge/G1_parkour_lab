"""CPU coverage of climb-only anchoring, warmup, shuffling, and reference resume."""

from copy import deepcopy
import contextlib
import io
import unittest

import torch

from test_masked_transition_depth_ppo import model
from test_masked_transition import fake_env, task
from instinct_rl.algorithms.action_keep_ppo import ActionKeepPPO


class ActionKeepTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def build(self, warmup=0, initialize=True, coef=1., late_resume=None):
        policy, norm, fmt = model(history=1)
        norm.eval()
        algo = ActionKeepPPO(policy, critic_warmup_iterations=warmup, action_keep_coef=coef,
                             action_keep_late_weight_on_resume=late_resume,
                             num_learning_epochs=1, num_mini_batches=2, learning_rate=1e-4)
        algo.configure_policy_normalizer(norm, fmt)
        algo.init_storage(8, 2, fmt, 29)
        if initialize:
            algo.initialize_action_reference()
        return algo, norm

    def rollout(self, algo, norm, loco_only=False):
        with torch.inference_mode():
            for _ in range(2):
                weights = torch.zeros(8, 2)
                if not loco_only:
                    weights[2:5, 0] = 1
                    weights[5:, 1] = 1
                pack = algo.prepare_observation_pack({"policy": torch.rand(8, 6240), "action_keep": weights})
                obs = norm(pack["policy"])
                critic = torch.randn(8, 667)
                algo.act_with_obs_pack(obs, critic, pack)
                algo.process_env_step(torch.rand(8, 1), torch.zeros(8),
                                      {"observations": {}, "step": {}}, obs, critic)
            algo.compute_returns(critic)

    def test_stages_exclude_all_loco_masks_and_blend(self):
        env = fake_env()
        env.cfg.action_keep_split_fraction = .65
        env.cfg.action_keep_blend_s = .2
        env._phase[:] = task.CLIMB
        env._task_state_stamp = env.common_step_counter
        env._reference_seed_time[:] = env._motion.duration * .65
        weights = task.action_keep_stage_weights(env)
        torch.testing.assert_close(weights[:2], torch.zeros(2, 2))
        torch.testing.assert_close(weights[2:], torch.full((2, 2), .5))
        for phase in (task.APPROACH, task.EXIT, task.GOAL):
            env._phase[:] = phase
            self.assertEqual(task.action_keep_stage_weights(env).sum(), 0)

    def test_warmup_update_and_reference_remain_frozen(self):
        algo, norm = self.build(warmup=1)
        reference = deepcopy(algo.reference_policy.state_dict())
        ref_norm = deepcopy(algo.reference_normalizer.state_dict())
        actor = deepcopy(algo.actor_critic.actor.state_dict())
        self.rollout(algo, norm)
        losses, _ = algo.update(0)
        self.assertNotIn("action_keep", losses)
        for name, value in actor.items():
            torch.testing.assert_close(value, algo.actor_critic.actor.state_dict()[name], rtol=0, atol=0)
        with torch.no_grad():
            next(algo.actor_critic.actor.parameters()).add_(.02)
        self.rollout(algo, norm)
        batch = next(algo.storage.mini_batch_generator(1, 1))
        active = batch.keep_weights.sum(-1) > 0
        with torch.no_grad():
            torch.testing.assert_close(batch.keep_actions[active],
                                       algo.reference_policy.act_inference(batch.obs[active]))
        losses, _, _ = algo.compute_losses(batch)
        error = (algo.actor_critic.action_mean - batch.keep_actions).square().mean(-1)
        expected = (error * (batch.keep_weights[:, 0] + .1 * batch.keep_weights[:, 1])).mean()
        torch.testing.assert_close(losses["action_keep"], expected)
        self.assertGreater(float(losses["action_keep"].detach()), 0)
        losses, _ = algo.update(1)
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        for name, value in reference.items():
            torch.testing.assert_close(value, algo.reference_policy.state_dict()[name], rtol=0, atol=0)
        for name, value in ref_norm.items():
            torch.testing.assert_close(value, algo.reference_normalizer.state_dict()[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in algo.reference_policy.parameters()))

    def test_loco_loss_and_gradient_are_zero(self):
        algo, norm = self.build()
        self.rollout(algo, norm, loco_only=True)
        batch = next(algo.storage.mini_batch_generator(1, 1))
        losses, _, _ = algo.compute_losses(batch)
        self.assertEqual(losses["action_keep"].item(), 0)
        algo.optimizer.zero_grad()
        losses["action_keep"].backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0
                            for p in algo.actor_critic.parameters()))

    def test_resume_preserves_original_reference_and_legacy_is_explicit(self):
        algo, norm = self.build()
        with torch.no_grad():
            next(algo.actor_critic.actor.parameters()).add_(.3)
        state = deepcopy(algo.state_dict())
        resumed, resumed_norm = self.build(initialize=False)
        resumed.load_state_dict(state)
        raw = torch.rand(8, 6240)
        torch.testing.assert_close(
            algo.reference_policy.act_inference(algo.reference_normalizer(raw)),
            resumed.reference_policy.act_inference(resumed.reference_normalizer(raw)))
        self.rollout(resumed, resumed_norm)
        resumed.update(0)
        del state["action_keep_reference"]
        legacy, legacy_norm = self.build(initialize=False)
        legacy.load_state_dict(state)
        with self.assertRaisesRegex(RuntimeError, "DAgger reference"):
            self.rollout(legacy, legacy_norm)

    def test_raw_observations_use_frozen_reference_normalizer(self):
        algo, norm = self.build()
        with torch.no_grad():
            raw = torch.rand(8, 6240)
            expected = algo.reference_policy.act_inference(algo.reference_normalizer(raw))
            # Learner stats may change; target must still use the original stats.
            norm.train()
            norm(torch.ones(8, 6240) * 20)
            norm.eval()
            pack = algo.prepare_observation_pack({"policy": raw, "action_keep": torch.ones(8, 2) * .5})
            algo.act_with_obs_pack(norm(raw), torch.randn(8, 667), pack)
            torch.testing.assert_close(algo.storage.keep_actions[0], expected)

    def test_resume_late_weight_override_preserves_reference(self):
        original, _ = self.build()
        state = deepcopy(original.state_dict())
        self.assertEqual(state["action_keep_reference"]["late_weight"], .1)
        resumed, norm = self.build(initialize=False, late_resume=1.)
        resumed.load_state_dict(state)
        self.assertEqual(resumed.action_keep_late_weight, 1.)
        for name, value in original.reference_policy.state_dict().items():
            torch.testing.assert_close(value, resumed.reference_policy.state_dict()[name], rtol=0, atol=0)
        self.rollout(resumed, norm)
        batch = next(resumed.storage.mini_batch_generator(1, 1))
        losses, _, _ = resumed.compute_losses(batch)
        error = (resumed.actor_critic.action_mean - batch.keep_actions).square().mean(-1)
        torch.testing.assert_close(losses["action_keep"], (error * batch.keep_weights.sum(-1)).mean())
        self.assertEqual(resumed.state_dict()["action_keep_reference"]["late_weight"], 1.)
        restored, _ = self.build(initialize=False)
        restored.load_state_dict(state)
        self.assertEqual(restored.action_keep_late_weight, .1)


if __name__ == "__main__":
    unittest.main()
