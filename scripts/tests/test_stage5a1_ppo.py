"""CPU regressions for phase weighting, the PPO update and two-pass resume configuration."""

from copy import deepcopy
from dataclasses import asdict
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests import test_stage5a_ppo as base
from scripts.tests.test_stage5a_entry import settings
from scripts.tests.test_stage5a_sensors import defaults, sensors
from instinct_rl.algorithms import composable_depth_stage5a1_ppo as ppo
from instinct_rl.composable_parkour.depth_stage5a import PushCfg
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.stage5a_checkpoint import configure_stage5a


ALGORITHM = ppo.ComposableDepthStage5A1PPO


class Stage5A1Tests(unittest.TestCase):
    setUp = base.Stage5APPOTests.setUp

    def test_decisions_and_rare_phase_weight(self):
        cmd = torch.tensor([[0., 0., 0.], [1., 0., 0.], [.4, 0., -.35]] + [[.8, 0., 0.]] * 7)
        context = torch.tensor([[0, 0, 0, 0]] * 3 + [
            [1, 0, 0, 0], [2, 0, 0, 0], [1, 1, 0, 0], [2, 1, 0, 0],
            [1, 0, 1, 0], [2, 0, 1, 0], [0, 0, 0, 1],
        ])
        ids = base.keep_segments(cmd, context, split_follow=True)
        self.assertEqual(ids.tolist(), [0, 1, 1, 2, 2, 3, 4, 5, 6, 7])
        # One UP CORE action vs. three ordinary actions, one DOWN FOLLOW and one Push exemption.
        masks = torch.tensor([0, 0, 0, 3, 6, 7])[:, None] == torch.arange(8)
        mean = torch.tensor([1., 2., 3., 4., 5., 6.])[:, None].repeat(1, 29).requires_grad_()
        ref = torch.zeros_like(mean, requires_grad=True)
        weights = torch.tensor([.10, .05, .10, .50, .50, .10, .25, 0.])
        terms, counts, sums = ppo.phase_keep_terms(mean, ref, masks, weights, "phase")
        self.assertEqual(counts.tolist(), [3, 0, 0, 1, 0, 0, 1, 1])
        torch.testing.assert_close(terms, torch.tensor([.1 * 14 / 3, 0., 0., 8., 0., 0., 6.25, 0.]))
        self.assertFalse(sums.requires_grad)
        terms.sum().backward()
        self.assertIsNone(ref.grad)
        self.assertEqual(mean.grad[-1].abs().sum(), 0.)
        self.assertAlmostEqual(mean.grad[3].sum().item(), 4., places=6)
        global_terms, _, _ = ppo.phase_keep_terms(mean, ref, masks, weights, "global")
        old, _ = base.depth_keep_loss(mean, ref, (weights * masks).sum(1))
        torch.testing.assert_close(global_terms.sum(), old)

    def test_warmup_probe_and_weighted_ppo_update(self):
        visual, amp = base.source_weights(self.folder)
        runner = base.run(self.folder, amp, class_name=ALGORITHM.__name__, keep_coef=2.,
                          critic_warmup_iterations=1, gradient_interval=2)
        runner.initialize_from_student(visual)
        alg = runner.alg
        frozen = deepcopy(alg.reference_policy.state_dict())
        torch.testing.assert_close(alg.keep_table, torch.tensor([.1, .05, .1, .5, .5, .1, .25, 0.]))
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertFalse(alg.optimizer.state)
        # The CPU runner fixture imports its own algorithm module under a temporary sys.modules patch.
        probe = Mock(wraps=ppo.gradient_metrics)
        with patch.dict(alg.compute_losses.__globals__, gradient_metrics=probe):
            runner.learn(1)
            self.assertFalse(alg.in_critic_warmup)
            for name in ("actor", "encoders"):
                module = getattr(alg.actor_critic, name)
                torch.testing.assert_close(module.state_dict(), getattr(alg.reference_policy, name).state_dict())
                self.assertTrue(all(p.requires_grad for p in module.parameters()))
            runner.learn(1)
            probe.assert_not_called()
            # Resume just before the second PPO update, with no 4A or C.2 files.
            visual.unlink()
            amp.unlink()
            resumed = base.run(self.folder, class_name=ALGORITHM.__name__)
            resumed.load(self.folder / "model_2.pt")
            resumed.learn(1)
            probe.assert_called_once()
        alg = resumed.alg
        torch.testing.assert_close(alg.reference_policy.state_dict(), frozen, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in alg.reference_policy.parameters()))
        for name in ("actor", "encoders"):
            self.assertTrue(any(not torch.equal(p, frozen[name + "." + k])
                                for k, p in getattr(alg.actor_critic, name).named_parameters()))
        logs = {call.args[0]: call.args[1] for call in resumed.writer.add_scalar.call_args_list}
        self.assertEqual(len([k for k in logs if k.startswith("Gradient/")]), 8)
        self.assertGreater(logs["Gradient/cnn/keep_norm"], 0.)
        self.assertEqual(alg.keep_coef, 2.)
        self.assertEqual(logs["Stage5A/keep/down_follow/samples"], 4)
        self.assertEqual(logs["Stage5A/keep/up_follow/samples"], 0)
        self.assertAlmostEqual(sum(logs[f"Stage5A/keep/{k}/fraction"] for k in alg.segments), 1.)
        keep = sum(logs[f"Stage5A/keep/{k}/weighted_loss"] for k in ppo.PHASES)
        self.assertAlmostEqual(logs["Loss/keep"], keep, places=7)
        expected = (logs["Loss/surrogate_loss"] + logs["Loss/value_loss"]
                    + alg.entropy_coef * logs["Loss/entropy"] + keep)
        self.assertAlmostEqual(logs["Loss/total_loss"], expected, places=6)

    def test_resume_overrides_and_checkpoint_isolation(self):
        def config(source=None):
            env, agent = settings(source)
            env.push = PushCfg(enabled=False)
            env.sensors = sensors.Stage5ASensorCfg(curriculum_enabled=False)
            env.depth_dr = defaults("masked_transition_depth_ppo_cfg.py", "DepthPpoRandomizationCfg")
            algo = agent.algorithm
            del algo.keep_follow
            algo.class_name = ALGORITHM.__name__
            algo.keep_up_follow, algo.keep_down_follow = .10, .25
            algo.keep_reduction, algo.keep_coef, algo.gradient_interval = "phase", 1., 50
            return env, agent

        visual, amp = base.source_weights(self.folder)
        env, agent = config(visual)
        env.push.enabled = env.sensors.curriculum_enabled = True
        env.sensors.fixed_alpha = .5
        cache = self.folder / "bank.npz"
        cache.write_bytes(b"IK cache for checksum test")
        env.v3.reference.ik_path = str(cache)
        configure_stage5a(env, agent, amp_source=amp)
        self.assertEqual(env.stage5a_iteration, 0)
        self.assertEqual(env.sensors.alpha(0), .25)
        runner = base.run(self.folder, amp, class_name=ALGORITHM.__name__, keep_coef=.8,
                          keep_reduction="global", keep_down_follow=.4, keep_up_core=.7)
        runner.env.joint_config = dict(environment_options(env), push=asdict(env.push),
                                       sensors=asdict(env.sensors), depth_dr=asdict(env.depth_dr))
        runner.initialize_from_student(visual)
        runner.learn(1)
        model = self.folder / "model_1.pt"
        original = torch.load(model, weights_only=True)
        self.assertIn("stage5a1_version", original)
        self.assertNotIn("stage5a_version", original)
        with self.assertRaisesRegex(ValueError, "4A"):
            runner.initialize_from_student(model)
        with self.assertRaisesRegex(ValueError, "Stage 5A"):
            base.run(self.folder).load(model)
        wrong = dict(original, stage5a_version=1)
        del wrong["stage5a1_version"]
        old = self.folder / "5a.pt"
        torch.save(wrong, old)
        with self.assertRaisesRegex(ValueError, "4A"):
            runner.initialize_from_student(old)
        with self.assertRaisesRegex(ValueError, "5A.1"):
            configure_stage5a(*config(), resume=old)

        restored, opts = config()
        # Explicit CLI values matching fresh defaults must win over the saved non-defaults.
        configure_stage5a(restored, opts, resume=model, overrides=[
            "env.push.enabled=false", "env.sensors.curriculum_enabled=false", "env.sensors.fixed_alpha=1.0",
            "agent.algorithm.keep_coef=1.0", "agent.algorithm.keep_reduction=phase",
            "agent.algorithm.keep_down_follow=0.25",
        ])
        self.assertFalse(restored.push.enabled)
        self.assertEqual(restored.sensors.alpha(restored.stage5a_iteration), 1.)
        resumed = base.run(self.folder, **vars(opts.algorithm))
        resumed.load(model)
        self.assertEqual(resumed.alg.keep_reduction, "phase")
        self.assertEqual(resumed.alg.keep_coef, 1.)
        self.assertEqual(resumed.alg.keep_down_follow, .25)
        self.assertEqual(resumed.alg.keep_up_core, .7)
        self.assertEqual(resumed.alg.critic_warmup_completed, 1)
        self.assertTrue(resumed.alg.in_critic_warmup)
        torch.testing.assert_close(resumed.alg.keep_table[3], torch.tensor(.7))
        after = resumed.alg.state_dict()["stage5a_config"]["algorithm"]
        self.assertEqual(after["keep_reduction"], "phase")
        self.assertNotIn("resume_override_keys", after)


if __name__ == "__main__":
    unittest.main()
