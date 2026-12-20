"""CPU checks for the walk discriminator, independent of Isaac Lab."""

import sys
import unittest
from pathlib import Path

import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.amp_lsgan import AmpDiscriminator, style_reward


class AmpLsganTests(unittest.TestCase):
    def test_style_is_bounded_and_unweighted(self):
        scores = torch.arange(-2.0, 5.0).unsqueeze(-1)
        expected = torch.tensor([0.0, 0.0, 0.75, 1.0, 0.75, 0.0, 0.0]).unsqueeze(-1)
        torch.testing.assert_close(style_reward(scores), expected)

    def test_default_architecture(self):
        model = AmpDiscriminator(3)
        self.assertEqual([type(layer) for layer in model.trunk], [nn.Linear, nn.ReLU] * 3)
        self.assertEqual([layer.out_features for layer in model.trunk[::2]], [1024, 512, 256])
        self.assertEqual(model.trunk[0].in_features, 6)
        self.assertEqual((model.amp_linear.in_features, model.amp_linear.out_features), (256, 1))

    def test_first_frame_updates_clipping_and_checkpoint(self):
        model = AmpDiscriminator(2, (4,))
        pair = torch.tensor([[[2., 3., -80., 100.], [1., -2., 7., 7.]]])
        torch.testing.assert_close(model.normalize(pair), (pair / 1.0001**0.5).clamp(-10, 10))
        # Compare each successive update with direct moments over the actual
        # classification inputs. Large successor values must never contribute.
        samples = []
        for _ in range(2):
            policy = model.normalize(pair[0])
            expert = model.normalize(torch.tensor([[3., 6., -90., -90.]]))
            samples.extend((policy[:, :2], expert[:, :2]))
            model.update_normalizer(policy, expert)
            x = torch.cat(samples).double()
            count = len(x) + 1e-4
            mean = x.sum(0) / count
            var = (x.square().sum(0) + 1e-4) / count - mean.square()
            self.assertAlmostEqual(model.count.item(), count)
            torch.testing.assert_close(model.mean, mean)
            torch.testing.assert_close(model.var, var)
            frames = pair.reshape(1, 2, 2, 2)
            expected = ((frames - mean.float()) / (var + 1e-4).float().sqrt()).clamp(-10, 10)
            torch.testing.assert_close(model.normalize(pair), expected.flatten(-2))
        restored = AmpDiscriminator(2, (4,))
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.normalize(pair), model.normalize(pair))
        torch.testing.assert_close(restored.count, model.count)

    def test_mse_labels_and_zero_centered_raw_expert_gradient(self):
        model = AmpDiscriminator(1, (1,))
        with torch.no_grad():
            model.mean.fill_(8.)
            model.var.fill_(1. - 1e-4)
            model.trunk[0].weight.copy_(torch.tensor([[2., -1.]]))
            model.trunk[0].bias.zero_()
            model.amp_linear.weight.fill_(0.5)
            model.amp_linear.bias.zero_()
        policy = torch.tensor([[9., 7.], [7., 6.]], requires_grad=True)
        expert = torch.tensor([[4., 4.], [2., 5.]], requires_grad=True)
        mse, gp, pd, ed, norm_p, norm_e = model.losses(policy, expert)
        torch.testing.assert_close(norm_p, policy.detach() - 8)
        torch.testing.assert_close(norm_e, expert.detach() - 8)
        torch.testing.assert_close(pd, torch.tensor([[1.5], [0.]]))
        torch.testing.assert_close(ed, torch.zeros(2, 1))
        torch.testing.assert_close(mse, torch.tensor(2.3125))
        # Both normalized expert inputs are inactive. Only the first raw expert
        # activates the ReLU and contributes a gradient of (1, -0.5).
        torch.testing.assert_close(gp, torch.tensor(0.625))
        gp_grad = torch.autograd.grad(gp, model.amp_linear.weight, retain_graph=True)[0]
        torch.testing.assert_close(gp_grad, torch.tensor([[2.5]]))
        (mse + 10 * gp).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertIsNone(policy.grad)
        self.assertIsNone(expert.grad)
        self.assertEqual(model.count.item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
