"""CPU checks for the 5A.1 probe using the same depth encoder and actor as the runner."""

import contextlib
import io
import unittest

import torch

from scripts.tests.test_stage5a_ppo import DEPTH_DIM, DepthScene, modules, policy_config
from instinct_rl.composable_parkour.stage5a1_gradients import gradient_metrics


class GradientTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(51)
        with contextlib.redirect_stdout(io.StringIO()):
            self.net = modules.build_actor_critic(
                "EncoderActorCritic", policy_config(), DepthScene().get_obs_format(), 29, 1)
        actions = self.net.act(torch.rand(8, DEPTH_DIM))
        log_prob = self.net.get_actions_log_prob(actions)
        ratio = (log_prob - log_prob.detach()).exp()
        self.policy = -(ratio * torch.linspace(-1., 1., 8)).mean()
        self.keep = .25 * (self.net.action_mean - torch.rand_like(actions)).square().mean()

    def test_probes_match_backward_and_preserve_training_gradients(self):
        def baseline(loss):
            self.net.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            return {name: torch.cat([p.grad.flatten() for p in module.parameters()])
                    for name, module in (("actor", self.net.actor), ("cnn", self.net.encoders))}

        policy, keep = baseline(self.policy), baseline(self.keep)
        prior = {p: p.grad.clone() for p in self.net.parameters() if p.grad is not None}
        values = gradient_metrics(self.net, self.policy, self.keep)
        self.assertEqual(len(values), 8)
        self.assertTrue(all(g.ndim == 0 and not g.requires_grad for g in values.values()))
        for p in self.net.parameters():
            torch.testing.assert_close(p.grad, prior.get(p), rtol=0, atol=0)

        self.net.zero_grad(set_to_none=True)
        (self.policy + self.keep).backward()
        for name, module in (("actor", self.net.actor), ("cnn", self.net.encoders)):
            p, k = policy[name], keep[name]
            prefix = f"Gradient/{name}/"
            torch.testing.assert_close(values[prefix + "ppo_norm"], p.norm())
            torch.testing.assert_close(values[prefix + "keep_norm"], k.norm())
            torch.testing.assert_close(values[prefix + "ratio"], k.norm() / (p.norm() + 1.e-8))
            torch.testing.assert_close(values[prefix + "cosine"], p.dot(k) / (p.norm() * k.norm() + 1.e-8))
            actual = torch.cat([p.grad.flatten() for p in module.parameters()])
            torch.testing.assert_close(actual, p + k)

    def test_zero_and_opposed_gradients(self):
        zero = gradient_metrics(self.net, self.policy * 0., self.keep * 0.)
        self.assertTrue(all(v.item() == 0. for v in zero.values()))
        opposed = gradient_metrics(self.net, self.policy, -2 * self.policy)
        for name in ("actor", "cnn"):
            self.assertAlmostEqual(opposed[f"Gradient/{name}/ratio"].item(), 2., places=5)
            self.assertAlmostEqual(opposed[f"Gradient/{name}/cosine"].item(), -1., places=5)


if __name__ == "__main__":
    unittest.main()
