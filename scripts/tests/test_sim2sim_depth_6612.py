"""Real URDF + MuJoCo CPU checks for Stage 4A. No training weights or GL."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import mujoco as mj
    from scripts.sim2sim.depth_robot import DepthG1, depth
    from scripts.sim2sim.height_robot import HeightG1, build_height_model


@unittest.skipUnless(HAS_MUJOCO, "Install scripts/sim2sim/requirements.txt for MuJoCo checks")
class Stage4APlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_height_model(thickness=.75)

    def test_optical_z_and_visible_geometry(self):
        r = DepthG1(self.model)
        cam = r.camera
        initial = r.depth_history[-1].copy()
        self.assertIn(r.box, cam.geom_ids)
        # With a level torso the central row sees the floor at a fixed optical
        # depth, even though the rays at the sides travel substantially farther.
        z = (r.data.xpos[r.torso, 2] + depth.D435_POSITION[2]) / np.sin(depth.D435_PITCH)
        np.testing.assert_allclose(initial[16], (z - .3) / 2.7, atol=1.e-6)
        self.assertGreater(np.ptp(cam.dist.reshape(32, 48)[16]), .5)

        r.data.joint("left_shoulder_pitch_joint").qpos[0] = -.8
        mj.mj_forward(r.model, r.data)
        raised = cam.capture(r)[0].numpy()
        hits = cam.geom_ids.reshape(32, 48)
        wrist = r.model.geom_bodyid[hits] == r.model.body("left_wrist_yaw_link").id
        self.assertGreater(wrist[:, :24].sum(), 0)
        self.assertTrue(np.all(r.model.geom_rgba[hits[wrist], 3] > 0))
        self.assertTrue((initial[wrist] != raised[wrist]).any())

        # Waist pitch alone rotates the image. A pelvis-mounted proxy would fail.
        r.data.joint("waist_pitch_joint").qpos[0] = .30
        mj.mj_forward(r.model, r.data)
        self.assertLess(cam.capture(r)[0, 16, 24].item(), initial[16, 24])

    def test_physics_history_and_delivery(self):
        r, baseline = DepthG1(self.model), HeightG1(self.model)
        with patch.object(r, "height_scan", side_effect=AssertionError("privileged scan")):
            for step in range(51):
                cmd = [0., 0., 0.] if step < 4 else [.8, .1, -.4]
                obs = r.observe(cmd)
                self.assertEqual(obs.shape, (6612,))
                np.testing.assert_array_equal(obs[:468], baseline.observe(cmd)[527:])
                np.testing.assert_array_equal(obs[468:], r.depth_history.ravel())
                pixels, ages = r.depth_preview()
                self.assertEqual(pixels.shape, (4, 32, 48, 3))
                np.testing.assert_array_equal(obs, r.observe(cmd))
                if step == 2:
                    np.testing.assert_allclose(ages, [40.] * 4)
                if step == 3:
                    np.testing.assert_allclose(ages, [60., 60., 60., 25.])
                if step == 50:
                    break
                action = .02 * np.sin(step + np.arange(29))
                r.step(action)
                baseline.step(action)
        self.assertEqual(r.clock.frames, 30)
        self.assertAlmostEqual(r.data.time, 1.)
        # Last capture available at t=1 is from t=.970. Taps use historical
        # control ticks, including their respective acquisition and delivery lag.
        np.testing.assert_allclose(ages, [265., 165., 65., 30.])
        np.testing.assert_array_equal(r.data.qpos, baseline.data.qpos)

    def test_reset_and_legacy_taps(self):
        r = DepthG1(self.model, metadata={"depth_taps": [3, 2, 1, 0]})
        for _ in range(6):
            r.step(np.full(29, .05))
        np.testing.assert_allclose(r.depth_preview()[1], [85., 85., 50., 20.])
        old = r.depth_history.copy()
        r.reset("platform")
        obs = r.observe([.6, -.2, .7])
        np.testing.assert_array_equal(obs[468-145:468], 0.)
        np.testing.assert_allclose(r.depth_preview()[1], 0.)
        self.assertFalse(np.array_equal(old, r.depth_history))
        np.testing.assert_array_equal(r.depth_history, np.repeat(r.depth_history[:1], 4, axis=0))
        initial = r.depth_history.copy()
        for _ in range(2):
            r.step(np.zeros(29))
        np.testing.assert_array_equal(r.depth_history, initial)


if __name__ == "__main__":
    unittest.main()
