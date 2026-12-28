"""CPU-only V3.1/V3.2 comparison, synthetic checkpoints and real MuJoCo geometry."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.sim2sim.keyboard import Keyboard
from scripts.sim2sim.play_height_995 import main
from scripts.sim2sim.policy import EmpiricalNormalization, MlpModel, STUDENT_SCHEMA, load_height_policy

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    import mujoco as mj
    from scripts.sim2sim.height_eval import SIZES, _Contacts
    from scripts.sim2sim.height_robot import HeightG1, PLATFORM_HEIGHT, build_height_model
    from scripts.sim2sim.robot import INITIAL_Z


@unittest.skipUnless(HAS_MUJOCO, "Requires MuJoCo")
class V32SimTests(unittest.TestCase):
    def test_flat_physics_and_keys(self):
        robot = HeightG1(build_height_model(flat=True), "flat", spawn_yaw_deg=-90)
        self.assertIsNone(robot.box)
        self.assertEqual(mj.mj_name2id(robot.model, mj.mjtObj.mjOBJ_GEOM, "platform"), -1)
        robot.data.qpos[2] += .07
        mj.mj_forward(robot.model, robot.data)
        np.testing.assert_allclose(robot.height_scan(), np.full(527, .3725))
        keyboard = Keyboard(1.2, spawn="flat", max_forward=1.2)
        keyboard.set_limit(0, 1.5)
        keyboard.press("T")
        self.assertFalse(keyboard.reset)
        keyboard.press("W")
        np.testing.assert_allclose(keyboard.command(), [1.2, 0., 0.])
        keyboard.press("R")
        robot.reset(keyboard.spawn)
        np.testing.assert_allclose(robot.rotation[:, 0], [0., -1., 0.], atol=1.e-9)
        np.testing.assert_allclose(robot.height_scan(), .3025)

    def test_rectangle_scan_recovery_and_exit(self):
        m = build_height_model(length=6., width=2.5, center=(2., -3.))
        robot = HeightG1(m, "ground", spawn_yaw_deg=90.)
        np.testing.assert_allclose(robot.position, [-3.5, -3., INITIAL_Z])
        np.testing.assert_allclose(m.geom_size[robot.box] * 2, [6., 2.5, PLATFORM_HEIGHT])
        robot.reset("platform")
        np.testing.assert_allclose(robot.position, [2., -3., INITIAL_Z + PLATFORM_HEIGHT])
        np.testing.assert_allclose(robot.rotation[:, 0], [0., 1., 0.], atol=1.e-9)
        # Facing +Y, only the 1.25 m half-width limits the x scan dimension.
        scan = robot.height_scan().reshape(17, 31)
        expected = np.full((17, 31), .3025 + PLATFORM_HEIGHT)
        expected[:, 3:28] = .3025
        np.testing.assert_allclose(scan, expected)
        # Script a ground approach that has just reached the top, followed by a
        # side exit. Keep the same recovered flag even though support is lost.
        robot.spawn = "ground"
        contacts = _Contacts(robot)
        for _ in range(5):
            robot.step(np.zeros(29))
            contacts.measure(robot)
        self.assertIsNotNone(contacts.recovered_s)
        self.assertIsNone(contacts.exit_s)
        robot.data.qpos[1] += 1.3
        robot.step(np.zeros(29))
        contacts.measure(robot)
        self.assertGreater(contacts.exit_s, contacts.recovered_s)

    def test_version_limits_and_headless_suites(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            file, output = Path(folder) / "model_1.pt", Path(folder) / "report.json"
            actor = MlpModel(995, [256, 128, 128], 29, torch.nn.ELU).model
            state = dict(student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                         policy_normalizer_state_dict=EmpiricalNormalization(995).state_dict(),
                         model_state_dict={"actor." + k: torch.zeros_like(v) for k, v in actor.state_dict().items()})

            def play(*args):
                with patch.object(sys, "argv", ["play_height_995.py", "--headless", "--checkpoint", str(file),
                                                "--output", str(output), *args]):
                    self.assertEqual(main(), 0)
                return json.loads(output.read_text())["trials"]

            torch.save(dict(state, stage3_v31_version=1), file)
            old = load_height_policy(file)
            self.assertEqual(play("--spawn", "flat", "--command", "1.3", "0", "0",
                                  "--seconds", ".12")[0]["command_steps"], 6)
            torch.save(dict(state, stage3_v32_version=1), file)
            new = load_height_policy(file)
            np.testing.assert_array_equal(old(np.ones(995)), new(np.ones(995)))
            self.assertEqual(new.max_forward, 1.2)
            with self.assertRaises(SystemExit):
                play("--spawn", "flat", "--command", "1.3", "0", "0")
            rows = play("--spawn", "flat", "--suite", "flat")
            self.assertEqual(len(rows), 7)
            self.assertEqual([s["command"][0] for s in rows[-1]["commands"]], [1.2] * 4)
            self.assertEqual([s["command"][2] for s in rows[-1]["commands"]], [0., -1., 1., 0.])
            self.assertEqual([s["command"][2] for s in rows[-2]["commands"]], [0., 1., -1., 0.])
            self.assertTrue(all(r["mean_sole_slip_mps"] is not None for r in rows))
            self.assertTrue(all(r["start_xyz"] == rows[0]["start_xyz"] for r in rows))
            rows = play("--suite", "platforms", "--seconds", ".1")
            self.assertEqual(tuple(tuple(r["platform_size_xy"]) for r in rows), SIZES)
            self.assertTrue(all(not r["ascent_recovered"] and not r["exited_after_recovery"] for r in rows))
