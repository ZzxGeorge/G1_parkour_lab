"""Validate the pinned WR/MD cache and simulator-independent four-frame contract."""

import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl import amp_motion as motion
from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.amp_fusion import prepare
from instinct_rl.amp_fusion.data import FusionLibrary, _clip_frames, load_cache
from instinct_rl.amp_fusion.features import build_window_features, policy_state
from instinct_rl.amp_fusion.sampling import BUCKETS, DEFAULT_BUCKET_PROBS, window_buckets, window_probabilities

MD = ROOT / "data/amp_fusion/motiondecode"
WR = ROOT / "data/amp_locomotion/WalkandRun"
MANIFEST = ROOT / "data/amp_fusion/v1/manifest.json"


def trajectory(vx, vy, frames=51):
    # Heading +90 degrees. A negative body vx is motion along world -Y.
    t = np.arange(frames) / 50
    pos = np.column_stack((-vy*t, vx*t, .78 + t*0))
    quat = np.tile(np.array([1., 0., 0., 1.]) / np.sqrt(2), (frames, 1))
    joints = np.zeros((frames, 29))
    return pos, quat, joints


class FusionConversionTests(unittest.TestCase):
    def test_md_metadata_order_xyzw_and_sign_continuity(self):
        meta = json.loads((MD / prepare.MD_INFO).read_text(encoding="utf-8"))
        order = prepare._joint_order(meta)
        self.assertNotEqual(order, list(range(29)))
        pos, quat, joints = trajectory(.3, 0.)
        joints[:] = np.arange(29) / 100.
        xyzw = quat[:, [1, 2, 3, 0]]
        xyzw[1::2] *= -1
        raw = prepare._md_pose(pos, xyzw, joints[:, np.argsort(order)], order)
        np.testing.assert_allclose(prepare._unflip(raw[1]), quat, atol=1e-12)
        np.testing.assert_array_equal(raw[2], joints)
        for field in (prepare.JOINTS, prepare.QUATERNION):
            bad = copy.deepcopy(meta)
            names = bad["features"][field]["names"]
            names[-1] = names[0]
            with self.assertRaisesRegex(ValueError, "schema"):
                prepare._joint_order(bad)

    def test_md_timestamp_and_unique_frame_index(self):
        episode = np.array([1, 0, 1, 0])
        frame = np.array([1, 1, 0, 0])
        ids = prepare._episode_order(episode, frame, frame / 50, 2, 2)
        np.testing.assert_array_equal(ids, [[3, 1], [2, 0]])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            prepare._episode_order(episode, frame, frame / 60, 2, 2)
        frame[2] = 1
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare._episode_order(episode, frame, frame / 50, 2, 2)

    def test_quarantine_generic_errors_and_synthetic_clones(self):
        moving = {"motion_id": "motion#frame=0"}
        synthetic = {"motion_id": "motion#frame=0&synthetic=standing&copy=88"}
        pos, quat, q = trajectory(0., 0.)
        self.assertEqual(prepare.inspect_clip(moving, pos, quat, q)[1], [])
        self.assertEqual(prepare.inspect_clip(synthetic, pos, quat, q)[1][0]["reason"], "synthetic_standing_copy")
        pos[-1, 0] = .001
        self.assertEqual(prepare.inspect_clip(synthetic, pos, quat, q)[1], [])
        q[10, 4] = 10
        clip, issues = prepare.inspect_clip(moving, pos, quat, q)
        self.assertIsNone(clip)
        self.assertEqual({e["reason"] for e in issues}, {"joint_jump", "joint_limit"})
        self.assertTrue(all(e["joint"] == G1_JOINT_ORDER[4] for e in issues))
        q[10, 4] = np.nan
        self.assertEqual(prepare.inspect_clip(moving, pos, quat, q)[1][0]["frame"], 10)

    def test_pinned_fetch_uses_cache_and_does_not_publish_a_pointer(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            pointer = b"version https://git-lfs.github.com/spec/v1\n"
            with patch.object(prepare, "urlopen", return_value=io.BytesIO(pointer)):
                with self.assertRaisesRegex(ValueError, "LFS pointer"):
                    prepare.motiondecode_files(folder, fetch=True)
            self.assertFalse((folder / prepare.MD_INFO).exists())
            payloads = [io.BytesIO((MD / name).read_bytes()) for name in prepare.MD_FILES]
            with patch.object(prepare, "urlopen", side_effect=payloads) as fetch:
                metadata = prepare.motiondecode_files(folder, fetch=True)
                self.assertEqual(metadata, prepare.motiondecode_files(folder, fetch=True))
                self.assertEqual(fetch.call_count, 2)
                for call in fetch.call_args_list:
                    self.assertIn(prepare.MD_REV, call.args[0])
                    self.assertTrue(call.args[0].startswith("https://media.githubusercontent.com/media/"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare.verify_input(folder / prepare.MD_INFO, "a" * 64)

    def test_yaw_relative_speeds_window_boundaries_and_transients(self):
        for vx, vy, name in ((-.3, 0., "back_low"), (0., .4, "left_low"), (0., -.6, "right_other")):
            frames, speeds, labels, sustained, xy = _clip_frames(*trajectory(vx, vy))
            np.testing.assert_allclose(xy, np.tile([vx, vy], (50, 1)), atol=1.e-6)
            np.testing.assert_allclose(frames[:, :2], xy, atol=1.e-6)
            bins = window_buckets(speeds, labels, sustained)
            self.assertEqual(len(bins), 51 - 3)
            self.assertTrue(np.all(bins == BUCKETS.index(name)))
            labels[20] = motion.STAND
            sustained[28] = False
            after = window_buckets(speeds, labels, sustained)
            np.testing.assert_array_equal(np.flatnonzero(after == BUCKETS.index("other")), [18, 19, 20, 27])

    def test_velocity_is_window_local_and_wrist_joints_are_excluded(self):
        state = torch.zeros(4, 35)
        state[:, 0] = torch.tensor([0., 1., 4., 9.])
        state[:, 23:] = 3.
        features = build_window_features(state).view(4, 58)
        torch.testing.assert_close(features[:, 23], torch.tensor([50., 100., 200., 250.]))
        torch.testing.assert_close(features[:, 46:], state[:, 23:])
        data = SimpleNamespace(joint_pos=torch.zeros(4, 29), body_link_pos_w=torch.ones(4, 4, 3),
                               root_link_pos_w=torch.zeros(4, 3),
                               root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1))
        initial = policy_state(data, [0, 1, 2, 3])
        for index, joint in enumerate(G1_JOINT_ORDER):
            if "_wrist_" in joint:
                data.joint_pos[:, index] = .4
        torch.testing.assert_close(policy_state(data, [0, 1, 2, 3]), initial)

    def test_empty_noncore_bins_and_sampling_ablation(self):
        sources = np.array([0, 1, 1, 1])
        bins = np.array([2, 4, 6, 6])
        weights, _ = window_probabilities(sources, bins)
        np.testing.assert_allclose(weights, np.array([.12, .08, .04, .04]) / .28)
        weights, _ = window_probabilities(sources, bins, "uniform_windows")
        np.testing.assert_allclose(weights, .25)
        with self.assertRaisesRegex(ValueError, "both"):
            window_probabilities(np.ones_like(sources), bins)
        with self.assertRaisesRegex(ValueError, "right_low"):
            window_probabilities(sources[:2], bins[:2])
        with self.assertRaisesRegex(ValueError, "bucket probabilities"):
            window_probabilities(sources, bins, bucket_probs=[1.] * 12)


class FusionRealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        # The shipped cache is sufficient even in a simulator with no Parquet reader.
        with patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            cls.library = FusionLibrary(MANIFEST, "cpu")
        cls.spec, cls.cache = load_cache(MANIFEST)

    def test_input_hashes_and_rejected_episode_details(self):
        self.assertEqual(self.spec["sources"]["WR"]["files"], prepare._wr_files(WR))
        self.assertEqual(self.spec["sources"]["MD"]["files"], prepare.motiondecode_files(MD))
        rejected = {r["episode"]: r for r in self.spec["rejected"]}
        self.assertEqual(set(rejected), {137, *range(152, 160)})
        self.assertEqual(len({rejected[i]["issues"][0]["pose_sha256"] for i in range(152, 160)}), 1)
        issues = rejected[137]["issues"]
        self.assertEqual(sum(item["reason"] == "joint_limit" for item in issues), 13)
        jumps = [item for item in issues if item["reason"] == "joint_jump"]
        self.assertEqual(len(jumps), 4)
        jump = max(jumps, key=lambda item: item["speed_rad_s"])
        self.assertEqual((jump["joint"], jump["frame"], jump["next_frame"]), ("left_wrist_yaw_joint", 55, 56))
        self.assertAlmostEqual(jump["speed_rad_s"], 78.31, places=2)

    def test_counts_and_seeded_200k_draws(self):
        lib = self.library
        self.assertEqual(lib.summary["clips"], {"WR": 17, "MD": 151})
        self.assertEqual(lib.windows.shape, (29714, 232))
        self.assertEqual(lib.reset_frames.shape, (30050, 67))
        self.assertEqual(lib.reset_poses.shape, (30050, 5))
        self.assertEqual(lib.summary["missing_buckets"], [])
        wr = [1099, 1055, 199, 1029, 34, 446, 130, 344, 212, 831, 1559, 428]
        md = [5718, 704, 643, 2427, 2237, 1165, 2211, 1212, 3066, 158, 1728, 1079]
        self.assertEqual(list(lib.summary["bucket_counts"]["WR"].values()), wr)
        self.assertEqual(list(lib.summary["bucket_counts"]["MD"].values()), md)
        np.testing.assert_allclose(list(lib.summary["bucket_probabilities"].values()), DEFAULT_BUCKET_PROBS)
        self.assertAlmostEqual(lib.summary["source_probabilities"]["WR"], .3520310743)
        lib.sampling_stats()
        audit = prepare.sample_audit(lib, 42, 200000)
        self.assertLessEqual(max(audit["max_source_error"], audit["max_bucket_error"]), .005)
        stats = lib.sampling_stats()
        self.assertEqual(stats["Fusion/expert_count"], 200000)
        self.assertEqual(sum(v for k, v in stats.items() if k.startswith("Fusion/clip_count/")), 200000)
        self.assertAlmostEqual(stats["Fusion/max_clip_fraction"].item(), audit["max_clip_fraction"])
        self.assertEqual(lib.sampling_stats()["Fusion/expert_count"], 0)
        self.assertTrue(torch.isfinite(lib.sample_expert(512)).all())

    def test_all_windows_stay_in_clip_and_fk_matches_real_kinematics(self):
        # Compare every WR timestep to the body positions recorded in the NPZ
        # using the same function as the online policy (absolute links, not COM).
        names = motion._walkandrun_skeleton()[0]
        order = [names.index(name) for name in G1_JOINT_ORDER]
        offset = 0
        for i, clip in enumerate(self.spec["clips"]):
            start, stop = self.cache["offsets"][i:i + 2]
            count = stop - start - 3
            windows = self.library.windows[offset:offset + count]
            self.assertTrue((self.library.sampler.clip[offset:offset + count] == i).all())
            q = torch.from_numpy(self.cache["joint_pos"][start:stop, :23]).float()
            torch.testing.assert_close(windows.view(-1, 4, 58)[:, :, :23], q.unfold(0, 4, 1).transpose(1, 2))
            if clip["source"] == "WR":
                with np.load(WR / clip["path"], allow_pickle=False) as raw:
                    robot = SimpleNamespace(joint_pos=torch.from_numpy(raw["joint_pos"][:, order]),
                                            body_link_pos_w=torch.from_numpy(raw["body_pos_w"]),
                                            root_link_pos_w=torch.from_numpy(raw["body_pos_w"][:, 0]),
                                            root_link_quat_w=torch.from_numpy(raw["body_quat_w"][:, 0]))
                    states = policy_state(robot, [20, 27, 6, 12])
                    expected = build_window_features(states.unfold(0, 4, 1).transpose(1, 2))
                    torch.testing.assert_close(windows, expected, atol=4.e-6, rtol=1.e-6)
            offset += count
        self.assertEqual(offset, 29714)

    def test_floor_correction_is_reset_only(self):
        low, high = map(torch.tensor, motion._joint_limits(G1_JOINT_ORDER))
        speed = torch.tensor([float(motion._rev10_urdf().find(f"joint[@name='{name}']/limit").get("velocity"))
                              for name in G1_JOINT_ORDER])
        q, qd = self.library.reset_frames[:, 9:38], self.library.reset_frames[:, 38:]
        self.assertTrue(((q >= low) & (q <= high) & (qd.abs() <= speed)).all())
        i = 0
        for index, clip in enumerate(self.spec["clips"]):
            start, stop = self.cache["offsets"][index:index + 2]
            local = slice(start, stop)
            pos, quat, q = (self.cache[key][local] for key in ("root_pos_w", "root_quat_w", "joint_pos"))
            n = stop - start - 1
            actual = self.library.reset_poses[i:i + n].numpy()
            np.testing.assert_array_less(pos[:-1, 2] - 1.e-6, actual[:, 0])
            expected_xyz = motion._local(quat, np.gradient(pos, axis=0) * 50)[:-1]
            np.testing.assert_allclose(self.library.reset_frames[i:i + n, :3], expected_xyz, atol=1e-6)
            if clip["source"] == "MD" and clip["episode"] in (0, 100):
                reset, _ = motion._training_geometry(pos, quat, q, G1_JOINT_ORDER)
                np.testing.assert_allclose(actual, reset, atol=1e-6)
            i += n
        self.assertEqual(i, len(self.library.reset_poses))

    def test_portable_cache_no_overwrite_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            path = folder / MANIFEST.name
            shutil.copyfile(MANIFEST, path)
            cache = folder / "poses.npz"
            shutil.copyfile(MANIFEST.parent / cache.name, cache)
            self.assertEqual(load_cache(path)[0]["fingerprint"], self.library.fingerprint)
            with self.assertRaises(FileExistsError):
                prepare.prepare(WR, MD, folder)
            with cache.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_cache(path)
            wrong = dict(self.spec, joint_order=list(reversed(self.spec["joint_order"])))
            path.write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "joint order"):
                load_cache(path)
        with self.assertRaisesRegex(FileNotFoundError, "G1_FUSION_MANIFEST"):
            FusionLibrary(None, "cpu")


if __name__ == "__main__":
    unittest.main()
