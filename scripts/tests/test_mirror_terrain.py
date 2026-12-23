"""Stage 1B.2 terrain and support correction integration, using the real clip on CPU."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, _load_buffer
from scripts.composable_parkour.evaluate_mirror import check_scan
from instinct_rl.composable_parkour.mirror_motion import build_cache
from instinct_rl.composable_parkour.mirror_terrain import box_geometry, height_bin
from instinct_rl.composable_parkour.reference import load_motion, quat_rotate


class TerrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.adapter = _load_buffer()
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS, exit_side="left")

    def buffer(self, n, mode="curriculum"):
        cfg = self.adapter.MirrorBufferCfg(terrain=mode, exit_side="left", rsi=False)
        view = SimpleNamespace(shared_metatype=SimpleNamespace(dof_names=G1_JOINT_ORDER),
                               get_dof_limits=lambda: torch.zeros(1, 29, 2))
        b = cfg.class_type(cfg, view, LINKS, None, torch.device("cpu"))
        b.cache = self.cache
        b.set_env_ids_assignments(slice(0, n))
        return b

    def test_four_group_gate_and_partial_reset(self):
        torch.manual_seed(26)
        b = self.buffer(1024)
        ids = torch.arange(1024)
        t = b.terrain
        course = t.course
        mask = torch.zeros_like(ids, dtype=torch.bool)
        b.reset(ids, mask)
        self.assertTrue(((t.length >= 1.5) | t.short_box).all())
        self.assertTrue(((t.width >= 1.5) | t.short_box).all())
        self.assertTrue(t.short_box.any() and not t.delta_h.any())
        # The two down groups reproduce the observed strict vs. recent-and-live counts.
        counts = torch.tensor([[512., 384., 384.], [512., 384., 384.],
                               [512., 473., 251.], [512., 489., 319.]])
        counts[3, 1] = 320.
        course.update(counts)
        self.assertEqual(course.level, 0)
        counts[3, 1] = 489.
        course.update(counts / 2)
        self.assertEqual(course.level, 0)
        course.update(counts / 2)
        torch.testing.assert_close(course.last_rates, counts[:, 1] / 512)
        torch.testing.assert_close(course.last_strict_rates, counts[:, 2] / 512)
        before = t.box_pose.clone()
        b.reset(ids[::2], mask)
        torch.testing.assert_close(t.box_pose[1::2], before[1::2])
        self.assertEqual(t.stage.tolist(), [1, 0] * 512)
        self.assertTrue(0. < t.delta_h.abs().max() <= .02)
        course.update(counts)
        b.reset(ids, mask)
        self.assertTrue((t.stage == 2).all())
        self.assertTrue(.02 < t.delta_h.abs().max() <= .05)
        self.assertTrue((t.yaw.abs() <= np.pi / 4).all() and (t.offset.abs() <= .1).all())
        self.assertEqual(t.slot.unique().numel(), len(t.cfg.sizes))
        self.assertTrue((t.delta_h[t.short_box] == 0).all())
        self.assertEqual(height_bin(torch.tensor([-.05, -.02, 0., .02, .05])).tolist(), list(range(5)))

    def test_physical_boxes_and_side_exit(self):
        t = self.buffer(4, "short").terrain
        original = load_motion()
        np.testing.assert_allclose(t.box_pose[0, :3].numpy(), original.box_pos, atol=1e-6)
        ids = torch.arange(4)
        t.slot[:] = torch.tensor([1, 4, 5, 6])
        t.yaw[:] = torch.tensor([.75, -.65, .44, -.52])
        t.delta_h[:] = torch.tensor([.05, -.05, .02, -.02])
        t.offset[:] = torch.tensor([.1, -.1, -.1, .1])
        t.place(ids)
        origins = torch.arange(12).view(-1, 3).float()
        poses = t.poses(ids, origins)
        self.assertTrue(((poses[..., 2] - origins[:, None, 2] > -1.).sum(1) == 1).all())
        selected = poses[ids, t.slot].clone()
        selected[:, :3] -= origins
        torch.testing.assert_close(selected, t.box_pose)
        center = selected[:, :3].clone()
        center[:, 2] += box_geometry()[1] / 2
        torch.testing.assert_close(center[:, 2], t.top)
        basis = t.edge_basis
        forward = quat_rotate(selected[:, 3:].numpy(), np.array([0., 1., 0.]))
        np.testing.assert_allclose(forward[:2], basis[:2, :, 0].numpy(), atol=1e-6)
        np.testing.assert_allclose(forward[2:], -basis[2:, :, 1].numpy(), atol=1e-6)
        local = torch.bmm((t.edge_origin - center)[:, None], basis)[:, 0]
        torch.testing.assert_close(local[:, 0], torch.cat((-t.length[:2], t.width[2:])) / 2)
        torch.testing.assert_close(local[:, 1], t.offset)

    def test_scan_diagnostic_detects_wrong_height(self):
        b = self.buffer(4, "late")
        ids = torch.arange(4)
        b.reset(ids, torch.zeros(4, dtype=torch.bool))
        t = b.terrain

        class Scene(dict):
            env_origins = torch.arange(12).reshape(4, 3).float()

        scene = Scene(motion_reference=SimpleNamespace(motion_buffers={"mirror": b}))
        poses = t.poses(ids, scene.env_origins)
        scene["platforms"] = SimpleNamespace(data=SimpleNamespace(object_link_pose_w=poses))
        hits = t.box_pose[:, None, :3].repeat(1, 2, 1)
        hits[:, 0, 2] = t.top
        hits[:, 1, 0] += 4.
        hits[:, 1, 2] = 0.
        hits += scene.env_origins[:, None]
        scene["height_scanner"] = SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits))
        raw = SimpleNamespace(scene=scene, num_envs=4, device="cpu")
        check_scan(raw)
        hits[0, 0, 2] += .05
        with self.assertRaises(AssertionError):
            check_scan(raw)

    def test_rotated_rsi_and_tracking(self):
        b = self.buffer(4)
        ids = torch.arange(4)
        t = b.terrain
        t.delta_h[:] = torch.tensor([.05, -.05, .05, -.05])
        t.yaw[:] = torch.tensor([.45, -.67, -.4, .35])
        t.offset[:] = .1
        t.place(ids)
        b.start_index[:] = torch.tensor([126, 126, 57, 57])
        origins = torch.arange(12).view(-1, 3).float()
        init = self.data.MotionReferenceState.make_empty(4, 29)
        data = self.data.MotionReferenceData.make_empty(4, 3, 29, len(LINKS))
        b.fill_init_reference_state(ids, origins, init)
        b.fill_motion_data(ids, torch.tensor([[0., .02, .04]] * 4), origins, data)
        for key in ("base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w", "joint_pos", "joint_vel"):
            torch.testing.assert_close(getattr(init, key), getattr(data, key)[:, 0])
        world = data.base_pos_w[:, :, None].numpy() + quat_rotate(
            data.base_quat_w[:, :, None].numpy(), data.link_pos_b.numpy())
        np.testing.assert_allclose(world, data.link_pos_w.numpy(), atol=2e-6)
        numeric = (data.link_pos_w[:, 2] - data.link_pos_w[:, 0]) / .04
        torch.testing.assert_close(numeric, data.link_lin_vel_w[:, 1], atol=6e-5, rtol=1e-5)
        self.assertTrue((b.angular_precision(b.start_index) < 1).all())
        torch.testing.assert_close(b.angular_precision(b.end_index), torch.ones(4))
        t.delta_h.zero_()
        torch.testing.assert_close(b.angular_precision(b.start_index), torch.ones(4))


if __name__ == "__main__":
    unittest.main()
