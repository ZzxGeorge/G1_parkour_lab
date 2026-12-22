"""Keyboard and real MuJoCo CPU checks. No display or Isaac installation required."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.sim2sim.keyboard import Keyboard
from scripts.sim2sim.play_mujoco import EXPERIMENTS, latest_checkpoint, run_headless, select_checkpoint

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import glfw
    import mujoco as mj
    from scripts.sim2sim.limits_panel import HEIGHT, WIDTH, LimitsPanel
    from scripts.sim2sim.robot import DEFAULT_Q, G1, G1_JOINT_ORDER, build_model
    from scripts.sim2sim.viewer import _bind_controls, _poll_controls, _velocity_arrows


class ControlsTest(unittest.TestCase):
    def test_independent_live_limits_and_presets(self):
        keys = Keyboard(.4, .8)
        for key in "WAQ":
            keys.press(key)
        for index, value in enumerate((1.3, .2, 0.)):
            keys.set_limit(index, value)
        np.testing.assert_allclose(keys.command(), [1.3, .2, 0.])
        keys.release("W")
        keys.press("S")
        keys.set_limit(1, -1.)
        keys.set_limit(2, 3.)
        np.testing.assert_allclose(keys.command(), [-.7, 0., 1.57])
        keys.press("3")
        np.testing.assert_allclose(keys.limits, [1., .7, 1.57])
        keys.press("R")
        np.testing.assert_allclose(keys.limits, [1., .7, 1.57])
        keys.restore_limits()
        np.testing.assert_allclose(keys.limits, [.4, .4, .8])
        with self.assertRaises(ValueError):
            keys.set_limit(0, np.nan)

    def test_hold_release_stop_and_turn(self):
        keys = Keyboard()
        for key in "WAQ":
            keys.press(key)
        np.testing.assert_allclose(keys.command(), [.5, .5, 1.])
        keys.press("S")
        np.testing.assert_allclose(keys.command(), [0., .5, 1.])
        keys.release("W")
        keys.press("3")
        np.testing.assert_allclose(keys.command(), [-.7, .7, 1.])
        keys.press("SPACE")
        np.testing.assert_allclose(keys.command(), 0.)
        for key in "1DE":
            keys.press(key)
        np.testing.assert_allclose(keys.command(), [0., -.3, -1.])
        keys.press("P")
        keys.press("W")
        np.testing.assert_allclose(keys.command(), 0.)
        self.assertTrue(keys.paused)
        keys.press("R")
        self.assertTrue(keys.reset)
        self.assertFalse(keys.paused)
        np.testing.assert_allclose(keys.command(), 0.)

    def test_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            logs = Path(temp)
            for name in EXPERIMENTS:
                run = logs / name / "run_1"
                run.mkdir(parents=True)
                for model in ("model_999.pt", "model_1000.pt", "model_last.pt", "model_2000.pt.tmp"):
                    (run / model).touch()
                self.assertEqual(latest_checkpoint(run), run / "model_1000.pt")
                self.assertEqual(select_checkpoint(run), (run / "model_1000.pt").resolve())
                self.assertEqual(select_checkpoint(run / "model_999.pt"), (run / "model_999.pt").resolve())
            with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="2"), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(select_checkpoint(None, logs), logs / EXPERIMENTS[1] / "run_1" / "model_1000.pt")
            with self.assertRaises(FileNotFoundError):
                select_checkpoint(logs)


@unittest.skipUnless(HAS_MUJOCO, "Install scripts/sim2sim/requirements.txt for panel checks")
class PanelTest(unittest.TestCase):
    def setUp(self):
        self.keys = Keyboard()
        self.main = object()
        # Use the real GLFW constants and MuJoCo rectangles with no display.
        callbacks = ("window_hint default_window_hints create_window make_context_current swap_interval "
                     "set_mouse_button_callback set_cursor_pos_callback set_scroll_callback set_window_refresh_callback "
                     "set_key_callback set_window_focus_callback get_cursor_pos get_window_attrib get_framebuffer_size "
                     "swap_buffers poll_events window_should_close set_window_should_close focus_window "
                     "hide_window show_window destroy_window")
        mocks = patch.multiple(glfw, **{name: MagicMock() for name in callbacks.split()})
        mocks.start()
        self.addCleanup(mocks.stop)
        glfw.get_cursor_pos.return_value = (0, 0)
        glfw.window_should_close.return_value = False
        with patch.object(mj, "MjrContext"):
            self.panel = LimitsPanel(self.main, self.keys)
        self.addCleanup(self.panel.close)
        self.win = self.panel.window
        _bind_controls(self.main, self.keys, mj.MjvCamera(), self.panel)
        self.key = glfw.set_key_callback.call_args.args[1]

    def test_drag_scroll_restore_while_driving(self):
        self.key(self.win, glfw.KEY_W, 0, glfw.PRESS, 0)
        glfw.get_cursor_pos.return_value = (190, 110)
        click = glfw.set_mouse_button_callback.call_args.args[1]
        click(self.win, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        np.testing.assert_allclose(self.keys.command(), [.75, 0., 0.])
        self.panel._move(self.win, WIDTH + 50, 110)
        np.testing.assert_allclose(self.keys.command(), [1.5, 0., 0.])
        click(self.win, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
        self.panel._move(self.win, 24, 110)
        glfw.get_cursor_pos.return_value = (120, 204)
        self.panel._scroll(self.win, 0, -1)
        np.testing.assert_allclose(self.keys.limits, [1.5, .49, 1.])
        glfw.get_cursor_pos.return_value = (24, 298)
        click(self.win, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        np.testing.assert_allclose(self.keys.limits, [1.5, .49, 0.])
        glfw.get_cursor_pos.return_value = (WIDTH - 65, 30)
        click(self.win, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        np.testing.assert_allclose(self.keys.limits, [.5, .5, 1.])

    def test_switch_focus_close_reopen_and_pause(self):
        self.keys.press("A")
        self.panel.drag = 1
        glfw.set_window_focus_callback.call_args.args[1](self.main, False)
        glfw.get_window_attrib.side_effect = lambda win, attr: win is self.win
        _poll_controls(self.main, self.keys, self.panel)
        self.assertFalse(self.keys.paused)
        self.assertIsNone(self.panel.drag)
        np.testing.assert_allclose(self.keys.command(), 0.)
        glfw.window_should_close.return_value = True
        _poll_controls(self.main, self.keys, self.panel)
        glfw.hide_window.assert_called_once_with(self.win)
        glfw.set_window_should_close.assert_called_once_with(self.win, False)
        glfw.get_window_attrib.side_effect = None
        glfw.get_window_attrib.return_value = False
        self.key(self.main, glfw.KEY_L, 0, glfw.PRESS, 0)
        glfw.show_window.assert_called_once_with(self.win)
        glfw.window_should_close.return_value = False
        _poll_controls(self.main, self.keys, self.panel)
        self.assertTrue(self.keys.paused)

    def test_panel_redraw_and_context_restore(self):
        glfw.get_framebuffer_size.return_value = (2 * WIDTH, 2 * HEIGHT)
        with patch.object(mj, "mjr_rectangle") as rect, patch.object(mj, "mjr_label") as label:
            self.panel.draw()
            self.panel.draw()
            glfw.swap_buffers.assert_called_once_with(self.win)
            self.assertEqual(rect.call_args_list[0].args[0].width, 2 * WIDTH)
            self.keys.set_limit(2, 1.31)
            self.panel.draw()
            self.assertIn("1.31 rad/s", [c.args[2] for c in label.call_args_list])
            glfw.make_context_current.assert_called_with(self.main)


@unittest.skipUnless(HAS_MUJOCO, "Install scripts/sim2sim/requirements.txt for MuJoCo checks")
class PhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def setUp(self):
        self.g = G1(self.model)

    def test_pose_and_observation(self):
        g = self.g
        np.testing.assert_allclose(g.position, [0., 0., .7585])
        obs = g.observe([.5, -.1, .2])
        self.assertEqual(obs.shape, (368,))
        np.testing.assert_allclose(obs[:272], .3025, atol=1.e-6)
        np.testing.assert_allclose(obs[272:278], [.5, -.1, .2, 0., 0., -1.])
        np.testing.assert_allclose(obs[278:], 0.)
        self.assertFalse(np.array_equal(g.q, np.arange(7, 36)))
        self.assertEqual(g.data.ncon, 0)
        self.assertAlmostEqual(g.data.qpos[self.model.joint("left_knee_joint").qposadr[0]], .669)
        self.assertAlmostEqual(g.data.qpos[self.model.joint("right_shoulder_roll_joint").qposadr[0]], -.2)

    def test_heading_velocity_joint_mapping_and_torso_scan(self):
        g = self.g
        d = g.data
        # World yaw pi/2 followed by local roll pi/3.
        c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
        d.qpos[3:7] = np.array([c, s, s, c]) / np.sqrt(2.)
        d.qvel[:6] = [1., 2., 3., .1, .2, .3]
        knee = self.model.joint("right_knee_joint")
        d.qpos[knee.qposadr[0]] += .05
        d.qvel[knee.dofadr[0]] = -.9
        mj.mj_forward(self.model, d)
        obs = g.observe([0., 0., 0.])
        np.testing.assert_allclose(obs[:272], .7585 + .044 * .5 - .5, atol=1.e-6)
        np.testing.assert_allclose(obs[275:281], [0., -np.sqrt(.75), -.5, .1, .2, .3], atol=1.e-6)
        np.testing.assert_allclose(g.velocity(), [2., -1., np.sqrt(.75) * .2 + .15])
        i = G1_JOINT_ORDER.index("right_knee_joint")
        self.assertAlmostEqual(obs[281 + i], .05)
        self.assertAlmostEqual(obs[310 + i], -.9)

    def test_drives_step_and_reset(self):
        g = self.g
        m = self.model
        self.assertAlmostEqual(m.opt.timestep, .005)
        for name, armature, limit in (("left_ankle_pitch_joint", .00721945, 50.),
                                       ("waist_roll_joint", .00721945, 50.),
                                       ("right_wrist_pitch_joint", .00425, 5.),
                                       ("left_knee_joint", .025101925, 139.)):
            a, j = m.actuator(name).id, m.joint(name).id
            self.assertAlmostEqual(m.dof_armature[m.jnt_dofadr[j]], armature)
            self.assertAlmostEqual(m.actuator_gainprm[a, 0], armature * (20 * np.pi)**2)
            self.assertAlmostEqual(m.actuator_biasprm[a, 2], -4 * armature * 20 * np.pi)
            np.testing.assert_allclose(m.actuator_forcerange[a], [-limit, limit])
            np.testing.assert_allclose(m.jnt_actfrcrange[j], [-limit, limit])
        action = np.linspace(-.01, .01, 29, dtype=np.float32)
        g.step(action)
        self.assertAlmostEqual(g.data.time, .02)
        np.testing.assert_allclose(g.data.ctrl[g.drives], DEFAULT_Q + action)
        np.testing.assert_array_equal(g.observe([0., 0., 0.])[-29:], action)
        self.assertGreater(g.data.ncon, 0)
        with self.assertRaises(ValueError):
            g.step(np.full(29, np.nan))
        g.reset()
        self.assertEqual(g.data.time, 0.)
        np.testing.assert_allclose(g.last_action, 0.)

    def test_arrow_geometry_without_gl(self):
        scene = mj.MjvScene(self.model, maxgeom=10)
        _velocity_arrows(scene, self.g, np.array([.5, 0., 0.]), np.array([0., -.3, 0.]))
        self.assertEqual(scene.ngeom, 2)
        green, blue = scene.geoms[:2]
        self.assertEqual(green.type, mj.mjtGeom.mjGEOM_ARROW)
        np.testing.assert_allclose([green.size[2], blue.size[2]], [.25, .15])
        np.testing.assert_allclose(green.mat.reshape(3, 3)[:, 2], [1., 0., 0.], atol=1.e-6)
        np.testing.assert_allclose(blue.mat.reshape(3, 3)[:, 2], [0., -1., 0.], atol=1.e-6)
        _velocity_arrows(scene, self.g, np.zeros(3), np.zeros(3))
        self.assertEqual(scene.ngeom, 2)

    def test_headless_warmup_and_fall(self):
        commands = []

        def policy(obs):
            commands.append(obs[272:275])
            return np.zeros(29)

        command = np.array([-.4, .3, .2])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_headless(self.g, policy, command, .06, .04), 0)
            np.testing.assert_allclose(commands, np.vstack([np.zeros((2, 3)), np.tile(command, (3, 1))]))
            self.g.data.qpos[2] = .25
            mj.mj_forward(self.model, self.g.data)
            self.assertTrue(self.g.fallen)
            self.assertEqual(run_headless(self.g, policy, command, .1, 0.), 1)


if __name__ == "__main__":
    unittest.main()
