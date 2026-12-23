"""Local frame, mirror and independent reset checks for the tracked Climb58 demonstration."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))

from instinct_rl.composable_parkour.reference import (
    WINDOWS, alignment, build_scenes, conjugate, load_motion, quat_mul, quat_rotate, relocate,
    reset_segment, sample_pose,
)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motion = load_motion()
        cls.scenes = build_scenes(cls.motion)
        cls.short = cls.scenes["short"]

    def test_true_edges_and_windows(self):
        m, short = self.motion, self.short
        self.assertEqual((m.num_frames, m.fps, m.start_time, m.end_time), (363, 60, 0., 362/60))
        self.assertEqual(WINDOWS, dict(full=(0, 362), up=(0, 270), down=(250, 362)))
        self.assertAlmostEqual(short.top, .585843, places=6)
        np.testing.assert_allclose(short.entry.local(short.exit.origin), [.712833, 0., 0.], atol=1e-6)
        self.assertLess(m.entry_s, -1.)  # old mask, not the physical entry
        self.assertGreater(m.exit_s, short.box_size[1])
        for key, scene in self.scenes.items():
            np.testing.assert_allclose(scene.entry.origin, short.entry.origin, atol=1e-12)
            if key != "short":
                np.testing.assert_allclose(scene.box_size, [3., 3., .66])
                self.assertAlmostEqual((scene.exit.origin - scene.box_pos) @ scene.exit.forward, 1.5)
        with self.assertRaises(ValueError):
            relocate(m, self.scenes["left"], "full")

    def test_side_exits_rotate_root_body_and_world_velocities(self):
        m = self.motion
        local = self.short.exit.local(m.root_pos)
        for side, sign in (("left", 1), ("right", -1)):
            scene = self.scenes[side].with_exit(side, offset=.29)
            ref = relocate(m, scene, "down")
            r = np.array([[0., -sign, 0.], [sign, 0., 0.], [0., 0., 1.]])
            np.testing.assert_allclose(scene.exit.local(ref.root_pos), local, atol=1e-12)
            np.testing.assert_allclose(ref.root_vel, m.root_vel @ r.T, atol=1e-12)
            np.testing.assert_allclose(ref.root_ang_vel, m.root_ang_vel @ r.T, atol=1e-12)
            np.testing.assert_allclose(quat_rotate(ref.root_quat, np.eye(3)[0]),
                                       quat_rotate(m.root_quat, np.eye(3)[0]) @ r.T, atol=1e-12)
            for link in ("left_ankle_roll_link", "right_wrist_yaw_link"):
                np.testing.assert_allclose(scene.exit.local(ref.body_pos[link]),
                                           self.short.exit.local(m.body_pos[link]), atol=1e-12)
                np.testing.assert_allclose(ref.body_vel[link], m.body_vel[link] @ r.T, atol=1e-12)
            np.testing.assert_array_equal(ref.joint_pos, m.joint_pos)
            np.testing.assert_array_equal(ref.joint_vel, m.joint_vel)
            np.testing.assert_array_equal(ref.box_pos, self.scenes[side].box_pos)
            np.testing.assert_allclose(relocate(m, scene, "up").root_pos, m.root_pos, atol=1e-12)

    def test_mirrored_velocity_fk_and_involution(self):
        m, scene = self.motion, self.scenes["right"]
        ref = relocate(m, scene, "down", True)
        transform = alignment(m, scene, "down", True)
        qdot = np.gradient(ref.root_quat, 1 / m.fps, axis=0)
        np.testing.assert_allclose(ref.root_ang_vel, 2 * quat_mul(qdot, conjugate(ref.root_quat))[:, 1:], atol=1e-12)
        np.testing.assert_allclose(ref.body_pos["right_ankle_roll_link"],
                                   transform.points(m.body_pos["left_ankle_roll_link"]), atol=1e-12)
        np.testing.assert_allclose(ref.body_pos["left_wrist_yaw_link"],
                                   transform.points(m.body_pos["right_wrist_yaw_link"]), atol=1.1e-5)
        names = m.joint_names
        for key, sign in (("hip_pitch", 1), ("hip_yaw", -1), ("wrist_roll", -1)):
            np.testing.assert_allclose(ref.joint_vel[:, names.index(f"left_{key}_joint")],
                                       sign * m.joint_vel[:, names.index(f"right_{key}_joint")])
        original = relocate(relocate(m, self.short, "full", True), self.short, "full", True)
        for field in ("root_pos", "root_quat", "root_ang_vel", "root_vel", "joint_pos", "joint_vel"):
            np.testing.assert_allclose(getattr(original, field), getattr(m, field), atol=1e-12)
        for name in m.body_pos:
            np.testing.assert_allclose(original.body_pos[name], m.body_pos[name], atol=1e-12)

    def test_fractional_sampling_and_inclusive_end(self):
        m = self.motion
        pose = sample_pose(m, 254 / 60 + .02)
        np.testing.assert_allclose(pose["joint_pos"], .8 * m.joint_pos[255] + .2 * m.joint_pos[256], atol=1e-12)
        for q in (pose["root_quat"], *pose["body_quat"].values()):
            self.assertAlmostEqual(np.linalg.norm(q), 1.)
        for lo, hi in WINDOWS.values():
            for i in (lo, hi):
                np.testing.assert_allclose(sample_pose(m, i / m.fps)["root_pos"], m.root_pos[i], atol=1e-12)

    def test_independent_descent_reset_uses_link_origin_and_robot_order(self):
        ref = relocate(self.motion, self.scenes["left"], "down", True)
        robot = Mock(joint_names=ref.joint_names[::-1])

        class Scene(dict):
            env_origins = torch.tensor([[10., 2., .5], [0., 0., 0.], [-6., 1., 0.]])

        scene = Scene(robot=robot)
        ids = torch.tensor([2, 0])
        reset_segment(scene, ids, ref, "down", 255)
        root, = robot.write_root_link_state_to_sim.call_args.args
        self.assertIs(robot.write_root_link_state_to_sim.call_args.kwargs["env_ids"], ids)
        q, dq = robot.write_joint_state_to_sim.call_args.args
        for j, i in enumerate(ids):
            np.testing.assert_allclose(root[j, :3] - scene.env_origins[i], ref.root_pos[255], atol=1e-6)
            np.testing.assert_allclose(root[j, 3:], np.r_[ref.root_quat[255], ref.root_vel[255], ref.root_ang_vel[255]])
            np.testing.assert_allclose(q[j], ref.joint_pos[255, ::-1])
            np.testing.assert_allclose(dq[j], ref.joint_vel[255, ::-1])

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "Optional MuJoCo dependency")
    def test_all_platforms_and_both_sides_in_mujoco(self):
        from scripts.composable_parkour.replay_climb58 import build_model, source_poses, verify_fk

        for scene in self.scenes.values():
            model = build_model(scene)
            box = model.geom("platform")
            np.testing.assert_allclose(box.pos, scene.box_pos)
            np.testing.assert_allclose(box.size, scene.box_size / 2)
            self.assertAlmostEqual(abs(box.quat @ scene.box_quat), 1.)
            for part in scene.parts:
                for mirror in (False, True):
                    with self.subTest(scene=scene.name, part=part, mirror=mirror), redirect_stdout(io.StringIO()):
                        ref = relocate(self.motion, scene, part, mirror)
                        verify_fk(model, ref, source_poses(model, ref), *WINDOWS[part])


if __name__ == "__main__":
    unittest.main()
