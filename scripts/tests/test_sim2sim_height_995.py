"""CPU checks for the standalone Stage 2 player. No training weights or display needed."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim.keyboard import Keyboard
from scripts.sim2sim.play_height_995 import EXPERIMENTS
from scripts.sim2sim.play_mujoco import select_checkpoint

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import mujoco as mj
    from scripts.sim2sim.height_robot import HeightG1, build_height_model
    from scripts.sim2sim.robot import DEFAULT_Q, DT, INITIAL_Z
    from instinct_rl.composable_parkour.reference import NPZ


class HeightControlsTests(unittest.TestCase):
    def test_menu_lists_height_routes_only(self):
        with tempfile.TemporaryDirectory() as folder:
            logs = Path(folder)
            for experiment in (*EXPERIMENTS, "g1_unified_omni_loco_amp_fusion"):
                run = logs / experiment / "trial"
                run.mkdir(parents=True)
                for step in (500, 3000):
                    (run / f"model_{step}.pt").touch()
            out = io.StringIO()
            with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="1"), redirect_stdout(out):
                path = select_checkpoint(None, logs, experiments=EXPERIMENTS, title="Stage 2")
            self.assertEqual(path, logs / EXPERIMENTS[0] / "trial" / "model_3000.pt")
            self.assertIn("g1_composable_transition_ppo_995d", out.getvalue())
            self.assertIn("g1_composable_transition_joint_ppo_995d", out.getvalue())
            self.assertIn("g1_composable_stage3_v3_ppo_995d", out.getvalue())
            self.assertIn("g1_composable_stage3_v31_ppo_995d", out.getvalue())
            self.assertNotIn("amp_fusion", out.getvalue())

    def test_manual_spawn_and_limits(self):
        keys = Keyboard(spawn="ground")
        keys.set_limit(0, 1.35)
        for key, spawn in (("T", "platform"), ("R", "platform"), ("G", "ground")):
            keys.reset = False
            keys.press("W")
            keys.press(key)
            self.assertTrue(keys.reset)
            self.assertEqual(keys.spawn, spawn)
            np.testing.assert_array_equal(keys.command(), 0.)
            self.assertEqual(keys.limits[0], 1.35)
        legacy = Keyboard()
        legacy.press("T")
        self.assertFalse(legacy.reset)


@unittest.skipUnless(HAS_MUJOCO, "Install scripts/sim2sim/requirements.txt for MuJoCo checks")
class HeightPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_height_model()

    def setUp(self):
        self.robot = HeightG1(self.model)

    def test_physical_box_and_resets(self):
        robot = self.robot
        with np.load(NPZ, allow_pickle=False) as data:
            top = float(data["obstacle_pos"][2]) + float(data["obstacle_size"][2]) / 2
        box = self.model.geom("platform")
        np.testing.assert_allclose(box.size * 2, [3., 3., top])
        np.testing.assert_allclose(box.pos, [0., 0., top / 2])
        np.testing.assert_allclose(robot.position, [-4., 0., INITIAL_Z])
        np.testing.assert_allclose(robot.height_scan(), .3025)
        robot.reset("platform")
        np.testing.assert_allclose(robot.position, [0., 0., INITIAL_Z + top])
        for _ in range(5):
            robot.step(np.zeros(29))
        self.assertTrue((robot.data.contact.geom == robot.box).any())
        robot.reset()
        self.assertAlmostEqual(robot.position[2], INITIAL_Z + top)
        # A steep pitch during a climb may exceed the old locomotion stop heuristic.
        robot.data.qpos[3:7] = [np.cos(.72), 0., np.sin(.72), 0.]
        mj.mj_forward(self.model, robot.data)
        self.assertTrue(robot.fallen)
        self.assertFalse(robot.stopped)

    def test_all_scan_points_against_mujoco_rays(self):
        robot, m = self.robot, self.model
        d = robot.data
        # Twist and tilt the torso independently of the pelvis near a corner.
        d.qpos[:3] = [-1.24, 1.12, 1.26]
        for axis, angle in (("yaw", .69), ("pitch", -.27), ("roll", .18)):
            d.joint(f"waist_{axis}_joint").qpos[0] = angle
        mj.mj_forward(m, d)
        w, x, y, z = d.xquat[robot.torso]
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        c, s = np.cos(yaw), np.sin(yaw)
        origin = d.xpos[robot.torso]
        # Exclude robot geometry from this independent vertical ray oracle.
        terrain = [robot.ground, robot.box]
        old = m.geom_group[terrain].copy()
        groups = np.array([0, 0, 0, 0, 0, 1], np.uint8)
        expected = []
        try:
            m.geom_group[terrain] = 5
            for dy in np.linspace(-.8, .8, 17):
                for dx in np.linspace(-1.5, 1.5, 31):
                    start = origin + [c*dx - s*dy, s*dx + c*dy, 20.]
                    dist = mj.mj_ray(m, d, start, [0., 0., -1.], groups, True, -1, np.empty(1, np.int32))
                    self.assertGreater(dist, 0.)
                    expected.append(np.clip(dist - 20. - .5, -1., 1.))
        finally:
            m.geom_group[terrain] = old
        self.assertGreater(np.ptp(expected), .58)
        np.testing.assert_allclose(robot.observe([0., 0., 0.])[:527], expected, atol=1.e-6)
        d.qpos[2] += 3.
        mj.mj_forward(m, d)
        np.testing.assert_array_equal(robot.height_scan(), 1.)

    def test_term_major_history_tracks_only_control_steps(self):
        robot = self.robot
        initial = robot.observe([0., 0., 0.])
        self.assertEqual(initial.shape, (995,))
        self.assertEqual(initial.dtype, np.float32)
        np.testing.assert_array_equal(initial[530:545], [0., 0., -1.] * 5)
        np.testing.assert_array_equal(initial[545:], 0.)
        samples = [[np.array(x) for x in robot.proprioception()]] * 5
        for i in range(1, 8):
            action = np.linspace(-.003, .003, 29, dtype=np.float32) * i
            robot.step(action)
            d = robot.data
            samples.append([-robot.rotation[2].copy(), d.qvel[3:6].copy(), d.qpos[robot.q] - DEFAULT_Q,
                            d.qvel[robot.v], action])
            expected = np.concatenate([np.ravel(term) for term in zip(*samples[-5:])])
            for cmd in ([.8, 0., 0.], [0., 0., 1.], [0., -.6, 0.], [0., 0., 0.]):
                obs = robot.observe(cmd)
                np.testing.assert_allclose(obs[527:530], cmd)
                np.testing.assert_allclose(obs[530:], expected, atol=1.e-6)
            np.testing.assert_allclose(d.ctrl[robot.drives], DEFAULT_Q + action)
            self.assertAlmostEqual(d.time, i * DT)
        robot.reset("platform")
        np.testing.assert_array_equal(robot.observe([0., 0., 0.])[530:], initial[530:])
