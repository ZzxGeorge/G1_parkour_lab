"""CPU checks with real Rev10 poses and synthetic forces, never a simulation result."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "source/instinct_rl"), str(ROOT / "scripts/composable_parkour")]
from instinct_rl.composable_parkour.contacts import BODIES, ContactLimits, ContactTrace, analyze, infer_surface
from instinct_rl.composable_parkour.reference import NPZ, load_motion
import trace_climb58


class Array(np.ndarray):
    """Minimal CPU tensor interface for a mutable sensor buffer."""

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def fixture():
    """Three nominal 50 Hz passes sampled from the original 60 Hz reference."""
    motion = load_motion()
    steps = np.tile(np.arange(1, 303), 3)
    frame = np.rint(steps * .02 * motion.fps).astype(int).clip(max=362)
    position = np.stack([motion.body_pos[b] for b in BODIES], axis=1)
    quat = np.stack([motion.body_quat[b] for b in BODIES], axis=1)
    force = np.zeros_like(position[frame])
    force[(frame >= 250) & (frame <= 270), :2, 2] = [120., 180.]
    force[frame >= 322, :2, 2] = [150., 160.]
    return dict(
        bodies=BODIES, clip=NPZ.name, checkpoint="synthetic", seed=42, physics_hash="fixture", step_dt=.02,
        episode=np.repeat([1, 2, 3], 302), step=steps, start_s=steps * 0., source_s=steps * .02,
        valid=steps < 302, termination=np.where(steps == 302, "dataset_exhausted", ""),
        root_pos=motion.root_pos[frame], root_quat=motion.root_quat[frame], root_vel=motion.root_vel[frame],
        body_pos=position[frame], body_quat=quat[frame], foot_vel=np.gradient(position[:, :2], 1 / 60, axis=0)[frame],
        forces=force, box_pos=motion.box_pos, box_quat=-motion.box_quat,
    )


class ContactTests(unittest.TestCase):
    def test_capture_uses_pre_reset_state_and_independent_sensor_order(self):
        def tensor(*shape):
            return np.zeros((1, *shape)).view(Array)

        n = len(BODIES)
        robot = SimpleNamespace(
            root_link_pos_w=tensor(3), root_link_quat_w=tensor(4), root_link_lin_vel_w=tensor(3),
            body_link_pos_w=tensor(n, 3), body_link_quat_w=tensor(n, 4), body_link_lin_vel_w=tensor(n, 3),
        )
        force = tensor(n, 3)
        done = np.array([True])
        tm = SimpleNamespace(compute=lambda: done, active_terms=["dataset_exhausted"], get_term=lambda _: done)
        buf = SimpleNamespace(_motion_buffer_start_time_s=[0.], get_current_motion_identifiers=lambda: [NPZ])
        ref = SimpleNamespace(motion_buffers={"vault": buf}, _timestamp=[6.04], aiming_frame_idx=[0],
                              data=SimpleNamespace(validity=np.array([[False]])))
        class Scene(dict):
            env_origins = np.array([[1., 2., 0.]])
            sensors = {"contact_forces": SimpleNamespace(body_names=BODIES[::-1],
                                                        data=SimpleNamespace(net_forces_w=force))}
        scene = Scene(robot=SimpleNamespace(body_names=BODIES, data=robot), motion_reference=ref,
                      vault_box=SimpleNamespace(data=SimpleNamespace(root_pos_w=tensor(3), root_quat_w=tensor(4))))
        env = SimpleNamespace(scene=scene, termination_manager=tm, step_dt=.02, episode_length_buf=[302],
                              cfg=SimpleNamespace(seed=42))
        trace = ContactTrace(env, "teacher", "hash")
        force[0, -1, 2] = 120.
        robot.root_link_pos_w[0] = [1., 2., .75]
        self.assertIs(trace(), done)
        force.fill(0)
        robot.root_link_pos_w.fill(0)
        ref._timestamp[0], env.episode_length_buf[0], done[0] = .02, 1, False
        ref.data.validity[0, 0] = True
        trace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "physics.npz"
            trace.save(path)
            with np.load(path) as raw:
                np.testing.assert_array_equal(raw["episode"], [1, 2])
                np.testing.assert_array_equal(raw["source_s"], [6.04, .02])
                np.testing.assert_array_equal(raw["valid"], [False, True])
                np.testing.assert_array_equal(raw["forces"][:, 0, 2], [120., 0.])
                np.testing.assert_allclose(raw["root_pos"][0], [0., 0., .75])
                self.assertEqual(raw["termination"][0], "dataset_exhausted")
        buf._motion_buffer_start_time_s[0] = .5
        with self.assertRaises(ValueError):
            trace()

    def test_surface_inference_requires_force_and_nearby_geometry(self):
        gaps = {"wall": .04, "top": .1, "ground": np.inf}
        self.assertEqual(infer_surface(9.99, gaps, ContactLimits()), "none")
        self.assertEqual(infer_surface(10., gaps, ContactLimits()), "wall")
        self.assertEqual(infer_surface(100., gaps, ContactLimits(max_gap_m=.02)), "unknown")

    def test_three_runs_real_geometry_and_ground_recovery(self):
        rows, summary = analyze(fixture())
        json.dumps(summary, allow_nan=False)
        self.assertEqual(len(rows), 301 * 3)
        self.assertEqual(summary["earliest_release"], [252, 270])
        self.assertIn(254, summary["prepare_frames"])
        self.assertNotIn(255, summary["prepare_frames"])  # skipped by 50 Hz sampling
        self.assertFalse(summary["ppo_gaps"])
        sample = next(r for r in rows if r["ref_frame"] == 254)
        self.assertAlmostEqual(sample["source_s"], 4.24)
        self.assertTrue(sample["ref_left_foot_top"])
        self.assertEqual(sample["left_ankle_roll_link_inferred_surface"], "top")
        for run in summary["episodes"]:
            self.assertEqual(run["last_frame"], 361)
            self.assertEqual([r["ref_frame"] for r in run["overlap_probes"][255]], [254, 256])
            self.assertEqual([r["ref_frame"] for r in run["overlap_probes"][261]], [260, 262])
            self.assertEqual(run["first_ground_load"], 322)
            self.assertGreater(run["recovery"][0][0], 329)
            self.assertTrue(run["recovered_at_tail"])

    def test_one_arm_loaded_or_one_run_not_recovered(self):
        data = fixture()
        third = data["episode"] == 3
        data["forces"][third & (data["source_s"] <= 5.45), -1, 0] = 16.
        data["forces"][third & (data["step"] >= 301), :2] = 0.
        _, summary = analyze(data)
        self.assertIsNone(summary["earliest_release"])
        self.assertEqual(summary["prepare_frames"], [])
        self.assertEqual(len(summary["ppo_gaps"]), 3)
        self.assertFalse(summary["episodes"][-1]["recovered_at_tail"])
        self.assertEqual(summary["episodes"][-1]["right_wrist_peak_313_327"]["norm_n"], 16.)

    def test_teacher_resolution_and_launcher(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", STAGE2_CLIMB58_CHECKPOINT=""):
            root = Path(directory)
            for name, clip in [("older", "climb_58_clip_02"), ("newer", "climb_58_clip_01")]:
                (root / name / "params").mkdir(parents=True)
                (root / name / "params/env.yaml").write_text(clip, encoding="utf-8")
                (root / name / "model_20000.pt").touch()
            selected = trace_climb58.find_teacher(experiment=root)
            self.assertEqual(selected.parent.name, "older")
            with patch("trace_climb58.subprocess.run") as play:
                trace_climb58.replay(selected, root / "trace.npz", False)
            command = play.call_args.args[0]
            for key, value in [("--seed", "42"), ("--num_envs", "1"), ("--max_episodes", "3")]:
                self.assertEqual(command[command.index(key) + 1], value)
            self.assertIn("--headless", command)
            self.assertIn("--trace_episodes", command)


if __name__ == "__main__":
    unittest.main()
