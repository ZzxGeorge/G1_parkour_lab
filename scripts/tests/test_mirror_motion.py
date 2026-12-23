"""Exercise the real Stage 1B.2 cache and Isaac motion buffer on CPU, without Kit."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.mirror_motion import build_cache
from instinct_rl.composable_parkour.reference import (
    build_scenes, load_motion, mirror_joints, quat_rotate, relocate, sample_pose,
)


def _load_buffer():
    """Load repository base buffer and data classes, stubbing only external imports."""
    lab = ROOT / "source/instinctlab/instinctlab"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, lab / path)
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    with patch.dict(sys.modules):
        stubs = set()
        for path in ("omni.log", "omni.physics.tensors.impl.api", "isaaclab.utils.math",
                     "instinctlab.utils.torch", "instinctlab.motion_reference.motion_reference_cfg"):
            parent = ""
            for part in path.split("."):
                name = f"{parent}.{part}" if parent else part
                if name not in stubs:
                    stubs.add(name)
                    sys.modules[name] = ModuleType(name)
                    if parent:
                        setattr(sys.modules[parent], part, sys.modules[name])
                parent = name
        sys.modules["isaaclab.utils"].configclass = dataclass
        sys.modules["instinctlab.motion_reference.motion_reference_cfg"].MotionBufferCfg = object
        data = load("instinctlab.motion_reference.motion_reference_data", "motion_reference/motion_reference_data.py")
        load("instinctlab.motion_reference.motion_buffer", "motion_reference/motion_buffer.py")
        adapter = load("mirror_buffer", "tasks/shadowing/perceptive/config/g1/mirror_buffer.py")
        return data, adapter


LINKS = ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link",
         "left_wrist_yaw_link", "right_wrist_yaw_link", "left_knee_link", "right_knee_link")


class MirrorMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.adapter = _load_buffer()
        cls.motion = load_motion()
        cls.scenes = build_scenes(cls.motion)
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)

    def buffer(self, n, **options):
        cfg = self.adapter.MirrorBufferCfg(**options)
        view = SimpleNamespace(shared_metatype=SimpleNamespace(dof_names=G1_JOINT_ORDER),
                               get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = cfg.class_type(cfg, view, LINKS, None, torch.device("cpu"))
        with patch.object(self.adapter, "build_cache", return_value=self.cache):
            buf.enable_trajectories()
        buf.set_env_ids_assignments(slice(0, n))
        return buf

    def test_cache_order_and_original_times(self):
        cache = self.cache
        self.assertEqual(cache.end.tolist(), [225, 225, 94, 94])
        order = [self.motion.joint_names.index(k) for k in G1_JOINT_ORDER]
        for group, part in enumerate(("up", "up", "down", "down")):
            ref = relocate(self.motion, self.scenes["straight"], part, mirror=bool(group % 2))
            first, last = ((0, 270) if part == "up" else (250, 362))
            idx = int(cache.end[group])
            self.assertEqual(float(cache.source_frame[group, idx]), last)
            for i in (0, 1, 59, idx - 1, idx):
                frame = min(first + 1.2 * i, last)
                self.assertAlmostEqual(float(cache.source_frame[group, i]), frame, places=4)
                pose = sample_pose(ref, frame / 60)
                np.testing.assert_allclose(cache.data["joint_pos"][group, i], pose["joint_pos"][order], atol=1e-6)
                np.testing.assert_allclose(cache.data["base_pos_w"][group, i], pose["root_pos"], atol=1e-6)
                np.testing.assert_allclose(cache.data["base_quat_w"][group, i], pose["root_quat"], atol=1e-6)
        self.assertTrue(all(x.isfinite().all() for x in cache.data.values()))

    def test_mirror_and_side_exit_are_independent(self):
        for side in ("left", "right"):
            cache = build_cache(G1_JOINT_ORDER, LINKS, exit_side=side)
            torch.testing.assert_close(cache.edge_origin[:2], self.cache.edge_origin[:2])
            torch.testing.assert_close(torch.linalg.det(cache.edge_basis), torch.ones(4))
            for key in ("base_pos_w", "base_lin_vel_w", "base_ang_vel_w"):
                values = []
                for source in (cache, self.cache):
                    v = source.data[key]
                    if key == "base_pos_w":
                        v = v - source.edge_origin[:, None]
                    values.append(v @ source.edge_basis)
                torch.testing.assert_close(*values, atol=1e-6, rtol=1e-6)
                sign = [1., -1., 1.] if key != "base_ang_vel_w" else [-1., 1., -1.]
                torch.testing.assert_close(values[0][::2] * torch.tensor(sign), values[0][1::2])
            for key in ("joint_pos", "joint_vel"):
                expected = mirror_joints(cache.data[key][::2].numpy(), G1_JOINT_ORDER)
                np.testing.assert_allclose(cache.data[key][1::2], expected, atol=1e-6)
            pos = cache.data["base_pos_w"][:, :, None]
            quat = cache.data["base_quat_w"][:, :, None]
            links = pos.numpy() + quat_rotate(quat.numpy(), cache.data["link_pos_b"].numpy())
            np.testing.assert_allclose(cache.data["link_pos_w"], links, atol=1e-6)

    def test_asynchronous_resets_and_fixed_groups(self):
        buf = self.buffer(4096)
        ids = torch.arange(4096)
        self.assertEqual(buf.group.bincount().tolist(), [1024] * 4)
        mask = torch.ones_like(ids, dtype=torch.bool)
        buf.reset(ids, mask)
        self.assertFalse(mask.any())
        self.assertEqual(buf.group[buf.start_index == 0].bincount().tolist(), [512] * 4)
        self.assertTrue((buf.start_index < buf.end_index).all())
        previous = buf.start_index.clone()
        for i in (0, 1):
            buf.reset(torch.tensor([13]), mask)
            self.assertEqual(bool(buf.start_index[13] > 0), bool(i))
        torch.testing.assert_close(buf.start_index[ids != 13], previous[ids != 13])
        torch.testing.assert_close(buf.group, ids % 4)
        for group in (-2, 0, 1, 2, 3):
            only = self.buffer(8, group=group, rsi=False)
            for _ in range(2):
                only.reset(ids[:8], mask)
                self.assertEqual(only.group.tolist(), [2, 3] * 4 if group == -2 else [group] * 8)
                self.assertFalse(only.start_index.any())

    def test_reset_and_targets_share_index_and_env_origin(self):
        buf = self.buffer(8)
        ids = torch.arange(8)
        buf.reset(ids, torch.ones(8, dtype=torch.bool))
        origins = torch.arange(24).reshape(8, 3).float()
        state = self.data.MotionReferenceState.make_empty(8, 29)
        target = self.data.MotionReferenceData.make_empty(8, 1, 29, len(LINKS))
        buf.fill_init_reference_state(ids, origins, state)
        buf.fill_motion_data(ids, torch.zeros(8, 1), origins, target)
        for name in ("joint_pos", "joint_vel", "base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w"):
            torch.testing.assert_close(getattr(state, name), getattr(target, name)[:, 0])
        torch.testing.assert_close(target.link_pos_w[:, 0, 0], state.base_pos_w)
        torch.testing.assert_close(state.base_pos_w - origins, buf.cache.data["base_pos_w"][buf.group, buf.start_index])
        self.assertTrue(target.validity.all())
        self.assertTrue(target.link_rot_mask.all())

        elapsed = buf.assigned_motion_lengths
        buf.fill_motion_data(ids, elapsed[:, None], origins, target)
        self.assertTrue(target.validity.all())
        torch.testing.assert_close(buf.index_at(elapsed), buf.end_index)
        torch.testing.assert_close(buf.source_frame_at(elapsed), torch.tensor([270., 270., 362., 362.] * 2))
        torch.testing.assert_close(buf.source_s_at(elapsed), buf.source_frame_at(elapsed) / 60)
        last = target.base_pos_w.clone()
        buf.fill_motion_data(ids[:4], elapsed[:4, None] + .02, origins, target)
        self.assertFalse(target.validity[:4].any())
        self.assertTrue(target.validity[4:].all())
        torch.testing.assert_close(target.base_pos_w, last)


if __name__ == "__main__":
    unittest.main()
