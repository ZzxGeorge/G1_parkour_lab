"""Step35 curriculum and physical platform geometry against the extracted PHP box."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.composable_parkour.evaluate_step35 import check_scan
from instinct_rl.composable_parkour.reference import original_box, quat_rotate
from instinct_rl.composable_parkour.step35_ik import load_raw
from instinct_rl.composable_parkour.step35_terrain import (
    PLATFORM_THICKNESS, Step35Course, Step35TerrainBatch, Step35TerrainSettings,
)


class Step35TerrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = original_box(load_raw("up"))
        edges = (cls.box.entry, cls.box.entry, cls.box.exit, cls.box.exit)
        cls.cache = SimpleNamespace(
            edge_origin=torch.tensor(np.stack([e.origin for e in edges]), dtype=torch.float32),
            edge_basis=torch.tensor(np.stack([e.basis for e in edges]), dtype=torch.float32),
        )

    def batch(self, n=4, mode="curriculum", dh=None):
        cfg = SimpleNamespace(terrain=mode, height_delta=dh, exit_side="straight",
                              platform_thickness=PLATFORM_THICKNESS, settings=Step35TerrainSettings())
        return Step35TerrainBatch(cfg, torch.arange(n) % 4, self.cache)

    def test_window_resume_promotion_and_async_reset(self):
        torch.manual_seed(59)
        t = self.batch(2048)
        ids = torch.arange(len(t.group))
        t.reset(ids)
        self.assertEqual(t.slot.unique().numel(), len(t.cfg.early))
        self.assertTrue((t.length >= 1.5).all() and (t.width >= 1.5).all() and not t.delta_h.any())
        held = t.box_pose[1::2].clone()
        counts = torch.tensor([[800., 520., 27.]] * 4)
        counts[2, 1] = 519.
        t.course.update(counts)
        self.assertEqual(t.course.level, 0)
        counts[2, 1] = 520.
        t.course.update(counts / 2)
        state = t.course.state_dict()
        t.course = Step35Course(t.cfg, "cpu", "curriculum")
        t.course.load_state_dict(state)
        self.assertEqual(t.course.level, 0)
        t.course.update(counts / 2)
        self.assertEqual(t.course.level, 1)  # 65% exact, side accuracy isn't the promotion gate
        torch.testing.assert_close(t.course.last_correct_rates, counts[:, 2] / 800)
        t.reset(ids[::2])
        self.assertTrue((t.stage[::2] == 1).all() and not t.stage[1::2].any())
        torch.testing.assert_close(t.box_pose[1::2], held)
        self.assertEqual(t.slot.unique().numel(), len(t.cfg.early) + len(t.cfg.middle))
        self.assertTrue(0. < t.delta_h.abs().max() <= .02)
        t.course.update(torch.tensor([[512., 384., 0.]] * 4))
        t.reset(ids)
        self.assertEqual(t.course.level, 2)
        self.assertTrue(.02 < t.delta_h.abs().max() <= .04)
        self.assertTrue((t.yaw.abs() <= np.pi / 4).all() and (t.offset.abs() <= .1).all())
        self.assertEqual(t.slot.unique().numel(), len(t.cfg.sizes))
        self.assertTrue((t.short_box == (t.length <= 1.)).all())
        self.assertAlmostEqual(float(t.width.min()), .8)
        self.assertAlmostEqual(float(t.length.min()), .75)

    def test_heights_lengths_and_fixed_anchors(self):
        for mode, length, width in (("square", 3., 3.), ("short", .75, .8)):
            t = self.batch(mode=mode, dh=.04)
            t.reset(torch.arange(4))
            self.assertTrue((t.length == length).all() and (t.width == width).all())
            torch.testing.assert_close(t.edge_origin[:, :2], self.cache.edge_origin[:, :2])
            torch.testing.assert_close(t.top, self.cache.edge_origin[:, 2] + .04)
            self.assertTrue((t.top - t.thickness <= 0.).all())
            torch.testing.assert_close(t.shift, torch.zeros_like(t.shift), rtol=0., atol=1.e-6)
            self.assertFalse(t.course.enabled)

    def test_rotated_physical_slots_and_real_scan(self):
        t = self.batch(mode="late")
        ids = torch.arange(4)
        t.slot[:] = torch.tensor([0, 5, 8, 11])
        t.yaw[:] = torch.tensor([.75, -.65, .44, -.52])
        t.delta_h[:] = torch.tensor([.04, -.04, .02, -.02])
        t.offset[:] = torch.tensor([.1, -.1, -.1, .1])
        t.place(ids)
        basis = t.edge_basis
        direction = quat_rotate(t.box_pose[:, 3:].numpy(), np.array([0., 1., 0.]))
        np.testing.assert_allclose(direction, basis[:, :, 0].numpy(), atol=1.e-6)
        center = t.box_pose[:, :3].clone()
        center[:, 2] += t.thickness / 2
        signed = torch.where(ids < 2, t.length, -t.length)
        edge = center - signed[:, None] / 2 * basis[:, :, 0]
        expected = self.cache.edge_origin.clone()
        expected[:, 2] += t.delta_h
        torch.testing.assert_close(edge, expected)
        torch.testing.assert_close(t.edge_origin, expected + t.offset[:, None] * basis[:, :, 1])
        relocated = (expected[:, None] @ t.rotation).squeeze(1) + t.shift
        torch.testing.assert_close(relocated, t.edge_origin)
        self.assertFalse(t.shift[:, 2].any())

        class Scene(dict):
            env_origins = torch.arange(12).view(4, 3).float()

        scene = Scene(motion_reference=SimpleNamespace(motion_buffers={"mirror": SimpleNamespace(terrain=t)}))
        poses = t.poses(ids, scene.env_origins)
        self.assertTrue(((poses[..., 2] - scene.env_origins[:, None, 2] > -1.).sum(1) == 1).all())
        scene["platforms"] = SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses))
        hits = center[:, None].repeat(1, 2, 1)
        hits[:, 1, 0] += 4.
        hits[:, 1, 2] = 0.
        scene["height_scanner"] = SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits + scene.env_origins[:, None]))
        check_scan(SimpleNamespace(device="cpu", num_envs=4, scene=scene))


if __name__ == "__main__":
    unittest.main()
