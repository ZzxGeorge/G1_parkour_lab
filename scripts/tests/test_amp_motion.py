"""G1 AMP reference processing without simulation or downloaded motion data."""

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl import amp_motion
from instinct_rl.amp_features import (
    DISC_FRAME_DIM, ENDPOINT_BODIES, G1_JOINT_ORDER, PALM_OFFSETS, disc_frame, robot_frame,
)
from instinct_rl.amp_motion import load_amp_motions


def clip(n=4, fps=50, vx=0., vy=0., yaw_rate=0.):
    t = np.arange(n) / fps
    yaw = yaw_rate * t
    return dict(
        framerate=fps,
        joint_names=np.array(G1_JOINT_ORDER),
        base_pos_w=np.column_stack((vx * t, vy * t, np.full(n, .8))),
        base_quat_w=np.column_stack((np.cos(yaw / 2), t * 0, t * 0, np.sin(yaw / 2))),
        joint_pos=np.zeros((n, 29)),
    )


class AmpMotionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_archived_inputs(self):
        root = ROOT / amp_motion.MOTION_BUNDLE_PATH
        with (root / "manifest.tsv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        paths = [root / row["path"] for row in rows]
        self.assertEqual(len(paths), 117)
        self.assertEqual(paths, list(amp_motion._motion_files(root)))
        self.assertEqual(sum(int(row["frames"]) for row in rows), 78459)
        for path, row in zip(paths, rows, strict=True):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"], path.name)

    def test_mixed_training_bundle_and_unmodified_walkandrun(self):
        root = ROOT / amp_motion.DEFAULT_MOTION_PATH
        self.assertEqual(root, ROOT / "data/amp_locomotion")
        library = load_amp_motions(root, training=True)
        self.assertEqual(library.audit["formats"], {"php": 100, "walkandrun": 17})
        self.assertEqual(library.audit["php_clipped_frames"], 2606)
        self.assertEqual(library.audit["frames"], 78459)
        self.assertEqual(library.pairs.shape, (78342, 134))
        self.assertTrue(torch.isfinite(library.pairs).all())
        self.assertEqual(library.audit["command_weights"]["forward"], 1.)
        self.assertEqual(DISC_FRAME_DIM, 70)
        self.assertEqual(library.disc_pairs.shape, (78342, 140))
        self.assertTrue(torch.isfinite(library.disc_pairs).all())
        self.assertEqual(library._clip_starts[100].item(), 70942)
        walk = load_amp_motions(root, training=True, amp_dataset="walkandrun")
        self.assertEqual(walk.audit["formats"], {"walkandrun": 17})
        self.assertEqual(walk.audit["rsi_candidates"], library.audit["rsi_candidates"])
        for field in ("pairs", "reset_poses", "disc_pairs"):
            torch.testing.assert_close(getattr(walk, field), getattr(library, field)[70942:], atol=0, rtol=0)
        torch.testing.assert_close(library.disc_pairs.view(-1, 2, 70)[:, :, :58],
                                   library.pairs.view(-1, 2, 67)[:, :, 9:], atol=0, rtol=0)
        # Select the first and last clip of each source. The continuous preload
        # must start inside the chosen clip, including across the source boundary.
        index = torch.tensor([0, 99, 100, 116])
        with patch.object(torch, "randint", return_value=index) as draw, \
                patch.object(torch, "rand", return_value=torch.zeros(4)):
            sample = library.preload_expert(4)
        self.assertEqual(draw.call_args.args[0], 117)
        torch.testing.assert_close(sample[:, :70], library.disc_pairs[library._clip_starts[index], :70])
        # Compare offline FK against policy features computed directly from the
        # recorded rigid-body poses and velocities, including both clip edges.
        self.assertEqual(ENDPOINT_BODIES, ("left_wrist_yaw_link", "right_wrist_yaw_link",
                                           "left_ankle_roll_link", "right_ankle_roll_link"))
        for side, offset in zip(("left", "right"), PALM_OFFSETS, strict=True):
            joint = amp_motion._rev10_urdf().find(f"joint[@name='{side}_hand_palm_joint']")
            self.assertEqual(joint.find("parent").get("link"), f"{side}_wrist_yaw_link")
            np.testing.assert_array_equal(np.fromstring(joint.find("origin").get("xyz"), sep=" "), offset)
        names = amp_motion._walkandrun_skeleton()[0]
        order = [names.index(name) for name in G1_JOINT_ORDER]
        expected = []
        for file in amp_motion._motion_files(root / "WalkandRun"):
            with np.load(file) as data:
                pos, quat = torch.from_numpy(data["body_pos_w"]), torch.from_numpy(data["body_quat_w"])
                robot = SimpleNamespace(
                    joint_pos=torch.from_numpy(data["joint_pos"][:, order]),
                    joint_vel=torch.from_numpy(data["joint_vel"][:, order]),
                    body_link_pos_w=pos, body_link_quat_w=quat,
                    root_link_pos_w=pos[:, 0], root_link_quat_w=quat[:, 0],
                )
                frames = disc_frame(robot, [22, 29, 6, 12])
                expected.append(torch.cat((frames[:-1], frames[1:]), dim=1))
        torch.testing.assert_close(library.disc_pairs[70942:], torch.cat(expected), atol=4e-6, rtol=1e-6)

    def test_preload_continuous_time_equal_clips_and_no_boundary_leakage(self):
        folder = self.path / "WalkandRun"
        folder.mkdir()
        files = amp_motion._motion_files(ROOT / amp_motion.DEFAULT_MOTION_PATH / "WalkandRun")
        for index, n in enumerate((2, 7)):
            with np.load(next(files)) as data:
                np.savez(folder / f"{index}.npz", fps=50, joint_pos=data["joint_pos"][:n],
                         body_pos_w=data["body_pos_w"][:n], body_quat_w=data["body_quat_w"][:n])
        with patch.object(amp_motion, "_motion_files", return_value=sorted(folder.glob("*.npz"))):
            library = load_amp_motions(self.path, training=True)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            library.preload_expert(0)
        with self.assertRaisesRegex(RuntimeError, "training library"):
            load_amp_motions(folder).preload_expert(1)
        # Two-frame clip has one possible pair. For the seven-frame clip,
        # u=.5 samples at .02 and .04 s, or indices 7/6 and 14/6.
        with patch.object(torch, "randint", return_value=torch.tensor([0, 1, 1])), \
                patch.object(torch, "rand", return_value=torch.tensor([.99, .5, 0.])):
            samples = library.preload_expert(3)
        pairs = library.disc_pairs
        torch.testing.assert_close(samples[0], pairs[0])
        torch.testing.assert_close(samples[1, :70], torch.lerp(pairs[2, :70], pairs[2, 70:], 1/6))
        torch.testing.assert_close(samples[1, 70:], torch.lerp(pairs[3, :70], pairs[3, 70:], 2/6))
        torch.testing.assert_close(samples[2, :70], pairs[1, :70])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            many = library.preload_expert(32769)
        self.assertEqual(many.shape, (32769, 140))
        self.assertTrue(torch.isfinite(many).all())
        self.assertAlmostEqual((many == pairs[0]).all(1).float().mean().item(), .5, delta=.02)

    def test_walkandrun_does_not_require_php_or_allow_incomplete_training_data(self):
        folder = self.path / "WalkandRun"
        folder.mkdir()
        for file in amp_motion._motion_files(ROOT / amp_motion.DEFAULT_MOTION_PATH / "WalkandRun"):
            (folder / file.name).write_bytes(file.read_bytes())
        self.assertFalse((self.path / "php").exists())
        lib = load_amp_motions(folder, training=True, amp_dataset="walkandrun")
        self.assertEqual(lib.audit["formats"], {"walkandrun": 17})
        self.assertEqual(lib.disc_pairs.shape, (7400, 140))
        with self.assertRaisesRegex(ValueError, "Incomplete AMP bundle"):
            load_amp_motions(self.path, training=True)
        with self.assertRaisesRegex(ValueError, "Unknown AMP dataset"):
            load_amp_motions(self.path, training=True, amp_dataset="typo")
        with self.assertRaisesRegex(ValueError, "one bundle root"):
            load_amp_motions(f"{folder};{folder}", training=True, amp_dataset="walkandrun")
        (folder / file.name).unlink()
        with self.assertRaisesRegex(ValueError, "expected 17 WalkandRun"):
            load_amp_motions(self.path, training=True, amp_dataset="walkandrun")

    def test_training_rejects_php_under_a_walkandrun_directory(self):
        folder = self.path / "WalkandRun"
        folder.mkdir()
        php = ROOT / amp_motion.MOTION_BUNDLE_PATH / "php/cfg0003_motion.npz"
        (folder / "walk.npz").write_bytes(php.read_bytes())
        with self.assertRaisesRegex(ValueError, "100 PHP and 17 WalkandRun"):
            load_amp_motions(self.path, training=True)
        with patch.object(amp_motion, "_motion_files", return_value=[folder / "walk.npz"]):
            for dataset in ("mixed", "walkandrun"):
                with self.assertRaisesRegex(ValueError, "found php"):
                    load_amp_motions(self.path, training=True, amp_dataset=dataset)

    def test_php_reordered_left_right_and_robot_frame_match(self):
        # Positive roll, world +Y motion. Gravitational projection and
        # horizontal velocity have opposite signs along local Y.
        t = np.arange(4) * .02
        roll = .4
        c, s = np.cos(roll), np.sin(roll)
        q = np.tile([np.cos(roll / 2), np.sin(roll / 2), 0, 0], (4, 1))
        pos = np.column_stack((0*t, t, t*0 + .8))
        joint = .01 * np.arange(29)[None, :] + .25 * t[:, None]
        np.savez(self.path / "walk_motion.npz", fps=np.array([50]),
                 joint_pos=np.column_stack((pos, q, joint[:, ::-1])), joint_names=G1_JOINT_ORDER[::-1])
        pairs = load_amp_motions(self.path).pairs
        self.assertEqual(pairs.shape, (3, 134))
        data = SimpleNamespace(
            root_link_lin_vel_b=torch.tensor([[0., c, -s]], dtype=torch.float32).expand(4, -1),
            root_link_ang_vel_b=torch.zeros(4, 3),
            projected_gravity_b=torch.tensor([[0., -s, -c]], dtype=torch.float32).expand(4, -1),
            joint_pos=torch.tensor(joint, dtype=torch.float32),
            joint_vel=torch.full((4, 29), .25),
        )
        frames = robot_frame(data)
        torch.testing.assert_close(pairs[:, :67], frames[:-1])
        torch.testing.assert_close(pairs[:, 67:], frames[1:])

    def test_rate_conversion_quaternion_continuity_and_clip_boundaries(self):
        a = clip(n=5, fps=25, yaw_rate=1.)
        a["base_quat_w"][1::2] *= -1
        a["joint_pos"][:, 0] = np.arange(5) / 25
        b = clip(n=10, fps=100)
        b["joint_pos"][:, 0] = -1.
        file_a, file_b = self.path / "a_retargeted.npz", self.path / "b_retargeted.npz"
        np.savez(file_a, **a)
        np.savez(file_b, **b)
        library = load_amp_motions(f"{file_a};{file_b}")
        self.assertEqual(library.audit["source_fps"], {"25": 1, "100": 1})
        self.assertEqual(library.audit["frames"], 14)
        self.assertEqual(library.pairs.shape, (12, 134))
        torch.testing.assert_close(library.pairs[:8, 5], torch.ones(8))
        torch.testing.assert_close(library.pairs[:8, 76], torch.arange(1, 9) * .02)
        torch.testing.assert_close(library.pairs[8:, 9], -torch.ones(4))
        torch.testing.assert_close(library.pairs[8:, 76], -torch.ones(4))
        self.assertTrue(torch.isfinite(library.pairs).all())
        self.assertFalse(library.command_weights(torch.zeros(1, 3)).item())

    def test_unnamed_walkandrun_requires_consistent_fk(self):
        folder = self.path / "WalkandRun"
        folder.mkdir()
        names, parents, offsets, rest, _ = amp_motion._walkandrun_skeleton()
        self.assertEqual(names[0], "left_hip_pitch_joint")
        self.assertEqual(names[6], "right_hip_pitch_joint")
        pos, q = np.zeros((2, 30, 3)), np.zeros((2, 30, 4))
        q[:, 0, 0] = 1
        for i, parent in enumerate(parents):
            parent_q = q[:, parent]
            pos[:, i+1] = pos[:, parent] + amp_motion._local(parent_q * [1, -1, -1, -1], offsets[i])
            q[:, i+1] = amp_motion._mul(parent_q, rest[i])
        joints = np.zeros((2, 29))
        args = dict(joint_pos=joints, body_pos_w=pos, body_quat_w=q, fps=50)
        np.savez(folder / "walk.npz", **args)
        self.assertEqual(load_amp_motions(folder).audit["formats"], {"walkandrun": 1})
        joints[:, 6] = .2
        np.savez(folder / "walk.npz", **args)
        with self.assertRaisesRegex(ValueError, "Rev10"):
            load_amp_motions(folder)

    def test_rejects_bad_names_discontinuities_and_wrong_sources(self):
        path = self.path / "walk_retargeted.npz"
        for key, index, value in (
            ("joint_names", 0, "unknown"), ("joint_names", 1, G1_JOINT_ORDER[0]),
            ("joint_pos", (1, 2), np.nan), ("joint_pos", (1, 2), 2.),
            ("base_quat_w", (1, 0), 0.), ("base_pos_w", (1, 0), 20.),
            ("base_quat_w", 1, [0., 1., 0., 0.]),
        ):
            with self.subTest(key=key, value=value):
                data = clip()
                data[key][index] = value
                np.savez(path, **data)
                with self.assertRaises(ValueError):
                    load_amp_motions(path)
        np.savez(self.path / "vault_retargeted.npz", **clip())
        with self.assertRaisesRegex(ValueError, "Non-locomotion"):
            load_amp_motions(self.path / "vault_retargeted.npz")
        np.savez(path, **clip(), obstacle_pos=np.zeros(3))
        with self.assertRaisesRegex(ValueError, "Obstacle"):
            load_amp_motions(path)

    def test_turn_sway_is_not_independent_strafing_or_pivot(self):
        np.savez(self.path / "turn_retargeted.npz", **clip(n=301, vy=.5, yaw_rate=1.))
        library = load_amp_motions(self.path)
        self.assertEqual(library.audit["strata"]["turn_left"], 300)
        cmds = torch.tensor([[.5, 0., 1.], [0., .5, 0.], [0., 0., 1.], [-.3, 0., 1.],
                             [0., .5, 1.], [0., 0., 0.], [.5, np.nan, 1.]])
        torch.testing.assert_close(library.command_weights(cmds), torch.tensor([1., 0., 0., 0., 0., 0., 0.]))

    def test_coverage_weights_and_stratified_sampling(self):
        for name, data in (
            ("stand", clip(n=1001)), ("back", clip(n=251, vx=-.4)),
            ("left", clip(n=251, vy=.4)), ("right_pivot", clip(n=126, yaw_rate=-1.)),
        ):
            np.savez(self.path / f"{name}_retargeted.npz", **data)
        library = load_amp_motions(self.path)
        cmds = torch.tensor([[0., 0., 0.], [-.4, 0., 0.], [0., .4, 0.],
                             [0., -.4, 0.], [0., 0., 1.], [0., 0., -1.]])
        torch.testing.assert_close(library.command_weights(cmds), torch.tensor([1., 1., 1., 0., 0., .5]))
        self.assertEqual(library.sample(0).shape, (0, 134))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            sample = library.sample(5000)
        self.assertEqual(sample.shape, (5000, 134))
        measured = (sample[:, 0] < -.2).float().mean().item()
        self.assertAlmostEqual(measured, .1 / (.15 + .10 + .08 + .04 * .5), delta=.03)


if __name__ == "__main__":
    unittest.main()
