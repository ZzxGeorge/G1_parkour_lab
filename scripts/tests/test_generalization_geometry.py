"""Compare all 527 analytic samples with MuJoCo's real collision geometry."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from scripts.sim2sim import play_height_995 as player

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import mujoco as mj

    from scripts.sim2sim.height_robot import H0, HeightG1, build_height_model
    from scripts.sim2sim.robot import INITIAL_Z


@unittest.skipUnless(HAS_MUJOCO, "Requires MuJoCo")
class GeometryTests(unittest.TestCase):
    def assert_supported(self, robot, terrain, z):
        self.assertAlmostEqual(robot.position[2], INITIAL_Z + z)
        for _ in range(5):
            robot.step(np.zeros(29))
        self.assertTrue((robot.data.contact.geom == terrain).any())

    def test_player_dimensions_and_resets(self):
        with patch.object(player, "run_player") as launcher:
            player.main()
        parser = launcher.call_args.args[0]
        self.assertEqual(parser.parse_args([]).platform_height, H0)
        args = parser.parse_args(["--platform-length", "10", "--platform-width", "10", "--platform-height", ".6"])
        args.headless, args.friction = True, .6
        robot = player.make_robot(args)
        self.assertIn("10 x 10 x 0.6 m", robot.scene_label)
        np.testing.assert_allclose(robot.model.geom_size[robot.box] * 2, [10., 10., .6])
        np.testing.assert_allclose(robot.position, [-7.5, 0., INITIAL_Z])
        robot.reset("platform")
        self.assert_supported(robot, robot.box, .6)
        robot.reset("ground", start_xy=(-5.6, 0.))
        self.assertAlmostEqual(np.ptp(robot.height_scan()), .6)

    def test_independent_floors_and_scan(self):
        for rise, drop in ((.45, .70), (.70, .45), (H0, H0)):
            with self.subTest(rise=rise, drop=drop):
                # A narrow, translated test platform exposes both floors in the same scan.
                model = build_height_model(length=2., width=1.5, center=(1., -2.),
                                           height=rise, exit_height=drop)
                robot = HeightG1(model)
                top = max(rise, drop)
                np.testing.assert_allclose([robot.entry_z, robot.top_z, robot.exit_z],
                                           [top - rise, top, top - drop])
                self.assertTrue((model.geom_type[list(robot.terrain_ids)] == mj.mjtGeom.mjGEOM_BOX).all())
                self.assert_supported(robot, robot.ground, top - rise)
                robot.reset("ground", start_xy=(3., -2.))
                self.assert_supported(robot, robot.exit_ground, top - drop)
                robot.reset("platform")
                self.assert_supported(robot, robot.box, top)

                robot.reset("platform", start_xy=(1.02, -2.04), start_yaw=.19)
                origin = robot.data.xpos[robot.torso]
                model.geom_group[list(robot.terrain_ids)] = 5
                mask = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
                hit = np.empty(1, np.int32)
                seen, scan = set(), []
                for dy in np.linspace(-.8, .8, 17):
                    for dx in np.linspace(-1.5, 1.5, 31):
                        xy = robot.yaw_rotation() @ [dx, dy]
                        start = origin + [*xy, 20.]
                        distance = mj.mj_ray(model, robot.data, start, [0., 0., -1.], mask, True, -1, hit)
                        seen.add(hit[0])
                        scan.append(np.clip(distance - 20. - .5, -1., 1.))
                self.assertEqual(seen, set(robot.terrain_ids))
                np.testing.assert_allclose(robot.observe([.8, 0., 0.])[:527], scan, atol=1.e-6)
