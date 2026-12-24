"""CPU entry matching against the actual 50 Hz Climb58 cache and Rev10 collision meshes."""

from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, build_cache, quat_rotate
from instinct_rl.composable_parkour.transition_match import BODIES, EntryMatcher, TransitionGeometry


class EntryMatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links = (*BODIES, "torso_link", "pelvis")
        cls.cache = build_cache(G1_JOINT_ORDER, cls.links)
        cls.matcher = EntryMatcher(cls.cache, cls.links)
        cls.geometry = TransitionGeometry(cls.links, cls.links, "cpu")

    def test_both_sides_and_full_windows(self):
        match, ref = self.matcher, self.cache
        group, tick = match.groups, match.indices
        for i in range(4):
            selected = tick[group == i]
            self.assertEqual(selected.tolist(), list(range(37, 84) if i < 2 else range(26)))
        support = match.candidates[:, -2:] > 0.
        self.assertTrue(support.any(1).all())
        self.assertTrue((support.sum(1) == 1).any())
        forces = torch.zeros(len(group), len(self.links), 3)
        forces[:, :2, 2] = support * 160.
        row = {key: value[group, tick] for key, value in ref.data.items()}
        gravity = quat_rotate(row["base_quat_w"].numpy() * [1, -1, -1, -1], np.array([0., 0., -1.]))
        data = NS(root_link_pos_w=row["base_pos_w"], root_link_lin_vel_w=row["base_lin_vel_w"],
                  body_link_pos_w=row["link_pos_w"], body_link_quat_w=row["link_quat_w"],
                  body_link_lin_vel_w=row["link_lin_vel_w"], projected_gravity_b=torch.tensor(gravity).float())
        state = self.geometry.measure(data, forces, match.down, ref.edge_origin[group],
                                      ref.edge_basis[group], ref.edge_origin[group, 2])
        score = match.score(state, match.down)
        # Compare the cached quadratic form to a direct weighted MSE oracle.
        d = (match.candidates[:, None] - match.candidates[None]).square().sum(-1)
        d[match.down[:, None] != match.down[None]] = torch.inf
        expected = (torch.softmax(-d / .2, dim=1) * (-d).exp()).sum(1)
        torch.testing.assert_close(score, expected, atol=1.e-5, rtol=1.e-5)
        self.assertTrue((score > .7).all())
        lateral = torch.tensor([0., .1, 0.])
        shifted = replace(state, root=state.root + lateral, feet=state.feet + lateral)
        torch.testing.assert_close(score, match.score(shifted, match.down))
        shifted = replace(state, velocity=state.velocity + torch.tensor([2., 0., 0.]))
        self.assertTrue((score > match.score(shifted, match.down)).all())

    def test_surface_classification_and_preparation_step(self):
        # The exit normal is world +Y. Top, ground and front wall receive vertical
        # loads, but only points projected onto the corresponding face may count.
        n, b = 3, len(self.links)
        top = torch.full((n,), .585843)
        origin = torch.tensor([2., -1., 1.]).expand(n, -1)
        basis = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(n, -1, -1)
        q = torch.tensor([2**-.5, 0., 0., 2**-.5]).expand(n, b, -1)
        points = torch.zeros(n, b, 3)
        points[:, 0] = torch.tensor([-.24, .1, .035])
        points[:, 1] = torch.tensor([.2, -.1, .035]) - torch.stack((top*0, top*0, top), 1)
        points[:, 2] = torch.tensor([-.25, .1, .315])
        points[:, 6] = torch.tensor([-.18, .15, .03])
        points[1, 6] = torch.tensor([.018, .15, -.12])  # wall
        data = NS(root_link_pos_w=origin + torch.tensor([0., -.1, .7]),
                  root_link_lin_vel_w=torch.tensor([-.1, .4, 0.]).expand(n, -1),
                  body_link_pos_w=origin[:, None] + points @ basis.transpose(1, 2),
                  body_link_quat_w=q, body_link_lin_vel_w=torch.zeros_like(points),
                  projected_gravity_b=torch.tensor([0., 0., -1.]).expand(n, -1))
        force = torch.zeros_like(points)
        force[:, :2, 2] = 160.
        force[:2, [2, 6], 2] = 50.
        force[1, -1, 0] = 60.
        state = self.geometry.measure(data, force, torch.ones(n, dtype=torch.bool), origin, basis,
                                      top, flat=torch.tensor([False, False, True]))
        torch.testing.assert_close(state.velocity[:, 0], torch.full((n,), .4))
        torch.testing.assert_close(state.toe_x[0], torch.tensor([-.12, .32]))
        self.assertEqual(state.top_load.tolist(), [[160., 0.], [160., 0.], [0., 0.]])
        self.assertEqual(state.ground_load.tolist(), [[0., 160.], [0., 160.], [160., 160.]])
        self.assertEqual(state.hand_top[:, 0].tolist(), [True, False, False])
        self.assertEqual(state.knee_top[:, 0].tolist(), [True, True, False])
        self.assertEqual(state.unloaded.tolist(), [False, False, True])
        self.assertEqual(state.body_force.tolist(), [0., 60., 0.])
        self.assertFalse(state.lead_step(state.feet[..., 0]).any())
        self.assertEqual(state.lead_step(state.feet[..., 0] - .07)[0].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
