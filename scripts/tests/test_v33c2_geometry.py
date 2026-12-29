"""C.2 uses each active rectangle for top loading, trigger bands and wrong exits."""

from types import SimpleNamespace as NS
import unittest

import torch

from scripts.tests import test_v3_stage3 as v3
from scripts.tests.test_transition_stage3 import DOWN, LOCO, UP, Trial
from instinct_rl.composable_parkour.mirror_terrain import box_geometry
from instinct_rl.composable_parkour.transition_match import BODIES, TransitionGeometry
from instinct_rl.composable_parkour.transition_sampling import GROUND


class RectangleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links = (*BODIES, "pelvis", "torso_link")
        cls.geometry = TransitionGeometry(cls.links, cls.links, "cpu")
        (cls.length, cls.width), _ = box_geometry()

    def test_dynamic_sole_knee_wrist_top_and_ground(self):
        n, b = 8, len(self.links)
        down = torch.arange(n) >= 4
        depth = torch.tensor([3., self.length, 3., self.length]*2)
        span = torch.tensor([3., 3., self.width, self.width]*2)
        height = torch.linspace(.47, .66, n)
        origin = torch.arange(n * 3).reshape(n, 3).float()
        basis = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(n, -1, -1)
        quat = torch.tensor([2**-.5, 0., 0., 2**-.5]).expand(n, b, -1)
        # The left probe fits only the longer platform. The right probe fits
        # only the wider one. Actual mesh/sphere offsets are rotated into +Y.
        points = torch.zeros(n, b, 3)
        points[:, [0, 2, 6], :2] = torch.tensor([1.1, .10])
        points[:, [1, 3, 9], :2] = torch.tensor([.35, .90])
        points[down, :, 0] *= -1
        points[:, :2, 2] = .035
        points[:, 2:len(BODIES), 2] = -self.geometry.landmarks[..., 2].amin(2)
        data = NS(root_link_pos_w=origin, root_link_lin_vel_w=torch.zeros_like(origin), body_link_quat_w=quat,
                  body_link_lin_vel_w=torch.zeros_like(points), projected_gravity_b=torch.zeros_like(origin))
        force = torch.zeros_like(points)
        force[:, [0, 1, 2, 3, 6, 9], 2] = 160.

        def measure():
            data.body_link_pos_w = origin[:, None] + points @ basis.transpose(1, 2)
            return self.geometry.measure(data, force, down, origin, basis, height, depth=depth, span=span)

        state = measure()
        expected = torch.stack((depth == 3., span == 3.), 1)
        torch.testing.assert_close(state.top_load, 160.*expected)
        torch.testing.assert_close(state.knee_top, expected)
        torch.testing.assert_close(state.hand_top, expected)
        self.assertFalse(state.ground_load.any())
        points[:, :2, 2] -= height[:, None]
        state = measure()
        self.assertFalse(state.top_load.any())
        torch.testing.assert_close(state.ground_load, 160.*~expected)

    def test_wrist_and_knee_wall_is_not_top(self):
        # Two competing mesh points. The first is just above the top. The
        # second touches the far or lateral wall on the smaller rectangle.
        down = torch.tensor([False, True])
        depth, span = torch.full((2,), self.length), torch.full((2,), self.width)
        points = torch.tensor([[[.25, 0., .008], [self.length, 0., -.1]],
                               [[.25, 0., .008], [.25, -self.width/2, -.1]]]).repeat(2, 1, 1, 1)
        points[1, ..., 0] *= -1
        forces = torch.zeros(2, 2, 3)
        forces[:, :, 2] = 80.
        top = torch.full((2,), .5858)
        self.assertTrue(self.geometry._top_contact(points, forces, down, top).all())
        self.assertFalse(self.geometry._top_contact(points, forces, down, top, depth, span).any())

    def test_wrong_edge_and_directional_swing(self):
        trial = Trial([UP, UP, DOWN, DOWN, LOCO, LOCO, LOCO])
        stage, s = trial.task, trial.s
        stage.span.fill_(self.width)
        stage.depth.fill_(self.length)
        stage.loco_type[-1] = GROUND
        s.root[:, :2] = torch.tensor([[.8, 0.], [.3, .50], [-.8, 0.], [-.3, -.55],
                                     [-.70, .50], [-.80, .2], [-2., .9]])
        self.assertEqual(stage._wrong_edge(s).tolist(), [True, False, True, True, False, True, False])
        trial = Trial([DOWN]*3)
        stage, s = trial.task, trial.s
        stage.entered.fill_(True)
        stage.span[:2] = self.width
        s.root[:, 0] = -.08
        s.top_load[:, 1] = 150.
        s.toe_x[:, 0] = .1
        s.feet[:, 0, 1] = torch.tensor([.55, .5, .55])
        stage._transfer(s, trial.top)
        self.assertEqual(stage.swing.tolist(), [False, True, True])
        s.feet[:, 0, 0] = .1
        s.ground_load[:, 0] = 150.
        s.root[:, 0] = .01
        s.root[:, 1] = s.feet[:, 0, 1]
        _, crossed, landed, _, _ = stage._transfer(s, trial.top)
        self.assertEqual(crossed.tolist(), [False, True, True])
        self.assertEqual(landed.tolist(), [False, True, True])

    @torch.inference_mode()
    def test_core_trigger_respects_span_distance_and_live_intent(self):
        fixture = v3.V3StageTests()
        fixture.cache = v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS)
        trial = fixture.make((UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN))
        stage = trial.task
        stage.span[:2] = self.width
        stage.xy[:, 1] = .55
        stage.xy[4:6, 0] -= .001  # just outside the unchanged 0.40 / 0.20 triggers
        cmd = torch.zeros(8, 3)
        cmd[:6, 0] = .8
        stage.begin_action(cmd)
        self.assertEqual(stage.started.tolist(), [False, False, True, True, False, False, False, False])
        stage.xy[:2, 1] = -.50
        stage.begin_action(cmd, trial.ids[:2])
        self.assertTrue(stage.started[:2].all())
