"""Exercise the G1 reference reset without importing the Isaac Sim application."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl import amp_motion

# Provide the two wxyz operations via the NumPy helpers in CPU-only CI.
math_api = SimpleNamespace(
    quat_mul=lambda a, b: torch.from_numpy(amp_motion._mul(a.numpy(), b.numpy())),
    quat_apply=lambda q, v: torch.from_numpy(amp_motion._local(
        q.numpy() * np.array([1, -1, -1, -1], np.float32), v.numpy(),
    )),
)
path = ROOT / "source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rsi.py"
spec = importlib.util.spec_from_file_location("amp_rsi", path)
rsi = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"isaaclab.utils.math": math_api}):
    spec.loader.exec_module(rsi)
AmpReferenceReset = rsi.AmpReferenceReset


class ResetScene(dict):
    """Record the exact states written to each articulation, in simulation coordinates."""

    def __init__(self, n):
        super().__init__(robot=self)
        self.env_origins = torch.arange(3 * n, dtype=torch.float32).reshape(n, 3)
        self.root = torch.zeros(n, 13)
        self.root[:, :3] = self.env_origins + torch.tensor([.1, -.2, .7585])
        self.root[:, 3] = 1
        self.data = SimpleNamespace(root_link_pos_w=self.root[:, :3], root_link_quat_w=self.root[:, 3:7])
        self.joints = torch.zeros(n, 58)

    def write_root_link_state_to_sim(self, root, env_ids):
        self.root[env_ids] = root

    def write_joint_state_to_sim(self, q, qd, env_ids):
        self.joints[env_ids] = torch.cat((q, qd), dim=1)


class ReferenceResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.path = ROOT / amp_motion.DEFAULT_MOTION_PATH
        cls.library = amp_motion.load_amp_motions(cls.path, training=True)

    def test_walkandrun_reset_heights_against_recorded_feet_and_unmodified_experts(self):
        lib = self.library
        # Independent of the loader's FK, using ankle poses from the original NPZs.
        centers = np.array([[-.05, .025, -.03], [-.05, -.025, -.03],
                            [.12, .03, -.03], [.12, -.03, -.03]])
        expected, gaps = [], []
        for file in amp_motion._motion_files(self.path / "WalkandRun"):
            with np.load(file) as data:
                pos, q = data["body_pos_w"][:-1], data["body_quat_w"][:-1]
                w, x, y, z = q[:, [6, 12]].transpose(2, 0, 1)
                up = np.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1)
                bottom = (pos[:, [6, 12], 2, None] + up @ centers.T - .005).min(axis=(1, 2))
                gaps.append(bottom)
                expected.append(pos[:, 0, 2] + np.maximum(.002 - bottom, 0))
        gaps = np.concatenate(gaps)
        self.assertLess(gaps.min(), 0)
        self.assertGreater(gaps.max(), .02)
        np.testing.assert_allclose(lib.reset_poses[70942:, 0].numpy(), np.concatenate(expected), atol=3e-6)
        torch.testing.assert_close(lib.pairs[70942:], amp_motion.load_amp_motions(self.path / "WalkandRun").pairs,
                                   atol=0, rtol=0)

    def test_php_projection_precedes_velocity_and_reset_geometry(self):
        lib = self.library
        names = amp_motion.G1_JOINT_ORDER
        lo, hi = amp_motion._joint_limits(names)
        start = 0
        for file in amp_motion._motion_files(self.path / "php"):
            with np.load(file) as data:
                raw = data["joint_pos"]
                order = [7 + data["joint_names"].tolist().index(name) for name in names]
            q = np.clip(raw[:, order], lo, hi)
            qd = np.gradient(q, axis=0) * 50
            stop = start + len(q) - 1
            expected = np.column_stack((q, qd)).astype("float32")
            np.testing.assert_array_equal(lib.pairs[start:stop, 9:67].numpy(), expected[:-1])
            np.testing.assert_array_equal(lib.pairs[start:stop, 76:].numpy(), expected[1:])
            lift = lib.reset_poses[start:stop, 0].numpy() - raw[:-1, 2]
            self.assertGreaterEqual(lift.min(), -1e-6)
            self.assertLess(lift.max(), .06)
            start = stop
        self.assertEqual(start, 70942)

    def test_bundled_reference_states_fit_rev10_hard_limits(self):
        urdf = amp_motion._rev10_urdf()
        limits = [urdf.find(f"joint[@name='{name}']/limit").attrib for name in amp_motion.G1_JOINT_ORDER]
        low, high, speed = (torch.tensor([float(row[key]) for row in limits])
                            for key in ("lower", "upper", "velocity"))
        q, qd = self.library.pairs[:, 9:38], self.library.pairs[:, 38:67]
        self.assertTrue(((q >= low) & (q <= high) & (qd.abs() <= speed)).all())

    def test_directional_resets_keep_sign_after_random_yaw_and_partial_reset(self):
        torch.manual_seed(4)
        n = 3072
        scene = ResetScene(n * 2)
        ids = torch.randperm(2 * n)[:n]
        command = torch.zeros(2 * n, 3)
        command[ids] = torch.tensor([[-.5, 0., 0.], [0., .3, 0.], [0., -.2, 0.]]).repeat(n // 3, 1)
        half = torch.rand(2 * n) * torch.pi
        scene.root[:, 3], scene.root[:, 6] = half.cos(), half.sin()
        reset = AmpReferenceReset(1.)
        reset.motions = self.library
        reset.apply(scene, ids, command)
        self.assertEqual(scene.joints.any(-1).sum(), n)
        # Independently undo the final pelvis heading using the simulated root
        # state. The primary component must have the requested sign and axis.
        w, x, y, z = scene.root[ids, 3:7].T
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        vx, vy = scene.root[ids, 7:9].T
        dx = yaw.cos() * vx + yaw.sin() * vy
        dy = yaw.cos() * vy - yaw.sin() * vx
        self.assertTrue((-dx[::3] > dy[::3].abs()).all())
        self.assertTrue((dy[1::3] > dx[1::3].abs()).all())
        self.assertTrue((-dy[2::3] > dx[2::3].abs()).all())
        stats = reset.rollout_stats()
        cleared = reset.rollout_stats()
        for name in ("backward", "side_left", "side_right"):
            self.assertEqual(stats[f"AMP/rsi_{name}_count"], n // 3)
            self.assertEqual(cleared[f"AMP/rsi_{name}_count"], 0)

    def test_other_commands_still_draw_uniform_frames_and_expert_pool_is_intact(self):
        command = torch.tensor([[0., 0., 0.], [.8, 0., 0.], [0., 0., -.5],
                                [.5, .3, 0.], [-.3, 0., .4], [0., -.5, -.4]])
        torch.manual_seed(23)
        baseline = self.library.sample_reset(len(command))
        torch.manual_seed(23)
        conditioned = self.library.sample_reset(len(command), command)
        torch.testing.assert_close(conditioned, baseline, atol=0, rtol=0)
        torch.manual_seed(24)
        expert = self.library.preload_expert(64)
        self.library.sample_reset(3, torch.tensor([[-.5, 0., 0.], [0., .3, 0.], [0., -.2, 0.]]))
        torch.manual_seed(24)
        torch.testing.assert_close(self.library.preload_expert(64), expert, atol=0, rtol=0)

    def test_missing_direction_falls_back_to_uniform_without_affecting_other_pools(self):
        lib = self.library
        command = torch.tensor([[-.5, 0., 0.], [0., .3, 0.], [0., -.2, 0.]]).repeat(128, 1)
        torch.manual_seed(25)
        baseline = lib.sample_reset(len(command))
        torch.manual_seed(25)
        backward, left, right = lib._reset_pools
        with patch.object(lib, "_reset_pools", [backward, left[:0], right]):
            pose, frame, counts = lib.sample_reset(len(command), command, return_directions=True)
        torch.testing.assert_close(pose[1::3], baseline[0][1::3], atol=0, rtol=0)
        torch.testing.assert_close(frame[1::3], baseline[1][1::3], atol=0, rtol=0)
        self.assertGreaterEqual(counts["backward"], 128)
        self.assertGreaterEqual(counts["side_right"], 128)

    def test_command_mix_increases_actual_directional_rsi_shares(self):
        from scripts.tests.test_amp_commands import make_term

        torch.manual_seed(42)
        n = 40000
        term = make_term(n)
        term.reset()
        reset = AmpReferenceReset(.5)
        reset.motions = self.library
        reset.apply(ResetScene(n), torch.arange(n), term.vel_command_b)
        stats = reset.rollout_stats()
        self.assertAlmostEqual(stats["AMP/rsi_fraction"].item(), .5, delta=.015)
        for name, dedicated in (("backward", .10), ("side_left", .05), ("side_right", .05)):
            uniform = self.library.audit["strata"][name] / len(self.library.pairs)
            actual = stats[f"AMP/rsi_{name}_count"] / stats["AMP/rsi_count"]
            self.assertAlmostEqual(actual.item(), dedicated + .8 * uniform, delta=.01)

    def test_partial_reset_preserves_xy_rotates_pose_and_both_velocities(self):
        scene = ResetScene(5)
        scene.root[:, 3] = scene.root[:, 6] = 2 ** -.5  # base reset yaw +90 degrees
        original = scene.root.clone()
        reset = AmpReferenceReset(1.)
        reset.motions = self.library
        ids, rows = torch.tensor([4, 1]), torch.tensor([0, len(self.library.pairs) - 1])
        with patch.object(torch, "randint", return_value=rows):
            reset.apply(scene, ids)
        torch.testing.assert_close(scene.root[[0, 2, 3]], original[[0, 2, 3]])
        self.assertFalse(scene.joints[[0, 2, 3]].any())
        torch.testing.assert_close(scene.root[:, :2], original[:, :2])
        pose, frame = self.library.reset_poses[rows], self.library.pairs[rows, :67]
        torch.testing.assert_close(scene.root[ids, 2], scene.env_origins[ids, 2] + pose[:, 0])
        w, x, y, z = pose[:, 1:].T
        expected = torch.stack((w-z, x-y, x+y, w+z), dim=1) * 2 ** -.5
        torch.testing.assert_close(scene.root[ids, 3:7], expected)
        for start, feature in ((7, 0), (10, 3)):
            local = amp_motion._local(expected.numpy(), scene.root[ids, start:start+3].numpy())
            np.testing.assert_allclose(local, frame[:, feature:feature+3].numpy(), atol=1e-6)
        torch.testing.assert_close(scene.joints[ids], frame[:, 9:])

    def test_probabilities_noop_and_event_counts(self):
        for p in (-.1, 1.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "rsi_probability"):
                AmpReferenceReset(p)
        n = 4096
        scene = ResetScene(n)
        ids = torch.arange(n)
        reset = AmpReferenceReset(.5)
        disabled = AmpReferenceReset(0.)
        disabled.motions = self.library
        torch.manual_seed(42)
        rng = torch.get_rng_state()
        reset.apply(scene, ids)  # discarded wrapper reset, before runner binding
        disabled.apply(scene, ids)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(scene.joints.any())
        reset.motions = self.library
        reset.apply(scene, ids[:0])
        reset.apply(scene, ids)
        counts = reset.rollout_stats()
        self.assertEqual(counts["AMP/reset_count"], n)
        self.assertEqual(counts["AMP/rsi_count"], scene.joints.any(dim=1).sum())
        self.assertAlmostEqual(counts["AMP/rsi_fraction"].item(), .5, delta=.03)
        self.assertEqual(reset.rollout_stats()["AMP/reset_count"], 0)


if __name__ == "__main__":
    unittest.main()
