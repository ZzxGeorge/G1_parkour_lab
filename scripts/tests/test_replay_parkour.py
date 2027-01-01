"""Check the original parkour frames, obstacle transforms and player clock without a window."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.composable_parkour import parkour_bin as bins
from scripts.tools.convert_parkour_motions import MOTIONS, read_g1_database

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import glfw
    import mujoco as mj
    from scripts.composable_parkour import replay_parkour as replay


class BinTests(unittest.TestCase):
    def test_general_reader_matches_vendored_climb58(self):
        folder = MOTIONS / "climb_58"
        starts, stops, joints, pos, quat = read_g1_database(folder / "database_g1_climb_58.bin")
        for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
            with np.load(folder / f"climb_58_clip_{i:02d}_retargeted.npz") as saved:
                np.testing.assert_array_equal(saved["source_range"], [start, stop])
                for key, values in (("joint_pos", joints), ("base_pos_w", pos), ("base_quat_w", quat)):
                    np.testing.assert_array_equal(saved[key], values[start:stop].astype(np.float32))

    @unittest.skipUnless((bins.PHP / "php-motion-matching-database-v1").is_dir(), "Local PHP BIN assets")
    def test_windows_terrain_and_export(self):
        expected = [
            (2100, "step/box_mirror", {"up": (670, 787), "down": (710, 859)}),
            (1750, "step/box_mirror", {"up": (553, 634), "down": (586, 707)}),
            (674, "climb_76/box", {"up": (40, 440), "down": (485, 673)}),
            (316, "climb_76_high_speed/box", {"up": (40, 269)}),
            (561, "climb_76/box", {"down": (404, 560)}),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for name, (length, terrain, windows) in zip(bins.DATABASES, expected, strict=True):
                db = bins.Database(name)
                self.assertEqual(db.terrains[0].as_posix(), f"terrain/{terrain}.json")
                self.assertEqual(len(db.pos), 2 * length)
                for i in (0, 1):
                    self.assertEqual(db.bounds(i, "full"), (0, length - 1))
                    for mode, bounds in windows.items():
                        self.assertEqual(db.bounds(i, mode), bounds)
                        a, b, c = db.windows_for(i)[mode]
                        self.assertTrue(i * length <= a < b < c <= (i + 1) * length)
                        self.assertEqual(db.bounds(i, mode, 5000, 5000), (0, length - 1))
                if name == "climb_76":
                    self.assertEqual(db.windows_for(1)["down"], (1189, 1195, 1319))
                with self.assertRaises(ValueError):
                    db.export(0, (10, length), Path(folder))
                file = db.export(1, (260, 279), Path(folder))
                with np.load(file, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["source_range"], [length + 260, length + 280])
                    np.testing.assert_array_equal(data["clip_range"], [260, 280])
                    self.assertTrue(data["mirrored"])
                    self.assertEqual(data["source_database"], db.path.name)
                    self.assertEqual(data["framerate"], 60.)
                    self.assertEqual(data["source_clip"], 1)
                    np.testing.assert_array_equal(data["joint_pos"], db.joints[length+260:length+280].astype("f4"))
                    for field in ("pos", "quat", "size"):
                        np.testing.assert_array_equal(data[f"obstacle_{field}"], np.float32(db.boxes[1][field]))
            self.assertNotEqual(file, db.export(1, (260, 279), Path(folder)))


@unittest.skipUnless(HAS_MUJOCO, "Requires MuJoCo")
class ReplayParkourTests(unittest.TestCase):
    @unittest.skipUnless((bins.PHP / "php-motion-matching-database-v1").is_dir(), "Local PHP BIN assets")
    def test_bin_mark_mirror_and_roundtrip(self):
        db = bins.Database("climb_76")
        args = SimpleNamespace(pre_frames=30, post_frames=30, start_frame=None, end_frame=None, mode="down",
                               speed=1., keypoints=False, follow=False, mirror=False)
        player = replay.BinPlayback(db, args)
        for key in (glfw.KEY_I, glfw.KEY_RIGHT, glfw.KEY_O, glfw.KEY_M):
            player.key(key)
        self.assertEqual(player.marks, (485, 486))
        self.assertEqual(player.frame + player.clip.offset, 1160)
        self.assertTrue(player.paused)
        player.key(glfw.KEY_4)
        self.assertEqual((player.clip.start, player.clip.end), player.marks)
        with tempfile.TemporaryDirectory() as folder:
            clip = replay.Clip(db.export(player.clip.number, player.marks, Path(folder)))
            np.testing.assert_allclose(clip.poses, player.clip.poses[485:487], atol=1e-7)
            self.assertAlmostEqual(clip.tops[0], player.clip.tops[0], places=6)

    def test_original_frames_and_obstacles(self):
        paths = [replay.motion_path("LowStep"), replay.motion_path("LowClimb76")]
        paths.extend(replay.motion_path("Climb58", i) for i in range(6))
        self.assertEqual(replay.motion_path("Climb58"), replay.NPZ)
        for path in paths:
            with self.subTest(file=path.name), np.load(path) as raw:
                clip = replay.Clip(path)
                self.assertEqual(clip.fps, raw["framerate"])
                np.testing.assert_array_equal(clip.poses[:, :3], raw["base_pos_w"])
                np.testing.assert_array_equal(clip.poses[:, 3:7], raw["base_quat_w"])
                indices = [clip.model.joint(name).qposadr[0] for name in raw["joint_names"]]
                np.testing.assert_array_equal(clip.poses[:, indices], raw["joint_pos"])
                self.assertEqual(len(clip.boxes), 2 if clip.name == "LowClimb76" else 1)
                for j, geom in enumerate(clip.boxes):
                    if "obstacle_positions" in raw:
                        pos, quat, size = (raw[k][j] for k in ("obstacle_positions", "obstacle_quats", "obstacle_sizes"))
                    else:
                        pos, quat, size = (raw[k] for k in ("obstacle_pos", "obstacle_quat", "obstacle_size"))
                    mat = np.empty(9)
                    mj.mju_quat2Mat(mat, quat.astype(float))
                    np.testing.assert_allclose(clip.data.geom_xmat[geom], mat, atol=2e-7)
                    np.testing.assert_array_equal(clip.data.geom_xpos[geom], pos)
                    np.testing.assert_array_equal(clip.model.geom_size[geom] * 2, size)
                    self.assertAlmostEqual(clip.tops[j], pos[2] + size[2] / 2, places=6)
                for frame in range(clip.num_frames):
                    clip.show(frame)
                np.testing.assert_array_equal(clip.data.qpos, clip.poses[-1])
                self.assertTrue(np.isfinite(clip.heights()).all())

    def test_interval_and_controls(self):
        clip = replay.Clip(replay.NPZ, 90, 114)
        player = replay.Playback(clip, 1., False)
        player.advance(24 / clip.fps)
        self.assertEqual(player.frame, 114)
        player.advance(1 / clip.fps)
        self.assertEqual(player.frame, 90)
        player.key(glfw.KEY_RIGHT)
        player.advance(5.)
        self.assertEqual(player.frame, 91)
        player.key(glfw.KEY_LEFT)
        self.assertEqual(player.frame, 90)
        player.key(glfw.KEY_SPACE)
        player.key(glfw.KEY_DOWN)
        player.advance(10 / clip.fps)
        self.assertEqual(player.frame, 95)
        player.key(glfw.KEY_L)
        player.advance(1.)
        self.assertTrue(player.paused)
        self.assertEqual(player.frame, 114)
        player.key(glfw.KEY_R)
        self.assertFalse(player.paused)
        self.assertEqual(player.frame, 90)

    def test_php_raw_terrain_and_variants(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample_motion.npz"
            qpos = np.zeros((4, 36))
            qpos[:, 2:4] = (.8, 1.)
            qpos[:, 7:] = np.arange(29) / 100
            np.savez(path, joint_pos=qpos, fps=[50], joint_names=replay.library.JOINT_NAMES)
            terrain = np.zeros((7, 10, 10))
            terrain[:, :, 2:4] = (.3, 1.)
            terrain[:, :, 7:] = (1., 2., .6)
            terrain[:, :, 0] = np.arange(7)[:, None]
            terrain[:, 2, 1] = 1.5
            np.save(replay.library.terrain_path(path), terrain)
            for k in (0, 2):
                clip = replay.Clip(path, variant=k)
                self.assertEqual(clip.fps, 50)
                self.assertEqual(len(clip.boxes), 7)
                np.testing.assert_array_equal(clip.data.geom_xpos[clip.boxes], terrain[:, k, :3])
                np.testing.assert_array_equal(clip.model.geom_size[clip.boxes] * 2, terrain[:, k, 7:])
                ids = [clip.model.joint(j).qposadr[0] for j in clip.joint_names]
                np.testing.assert_array_equal(clip.poses[:, ids], qpos[:, 7:])

    def test_playlist_switch_step_repeat_and_save(self):
        paths = [replay.motion_path("LowStep"), replay.NPZ]
        player = replay.Playback(replay.Clip(paths[0]), 1., False, paths)
        player.advance(20.)
        self.assertEqual(player.index, 1)
        player.key(glfw.KEY_SPACE)
        player.key(glfw.KEY_RIGHT)
        self.assertEqual((player.index, player.frame), (1, 1))
        player.key(glfw.KEY_SPACE)
        player.key(glfw.KEY_RIGHT)
        self.assertEqual(player.index, 0)
        player.key(glfw.KEY_L)
        player.advance(20.)
        self.assertEqual(player.index, 0)
        player.key(glfw.KEY_L)
        player.advance(20.)
        player.advance(20.)
        self.assertTrue(player.paused)
        self.assertEqual(player.index, 1)
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder) / "selected_parkour_motions.json"
            entries = [Path(folder) / group / "same_motion.npz" for group in ("step", "climb")]
            for entry in entries + entries:
                replay.library.save_selection(entry, dst)
            self.assertEqual(replay.library.selections(dst), [p.resolve().as_posix() for p in entries])
