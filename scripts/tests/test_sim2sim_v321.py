"""Paired transition commands and CPU MuJoCo playback with a synthetic Actor."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.sim2sim.height_skills import FORWARD, STOP, skill_cases
from scripts.sim2sim.play_height_995 import EXPERIMENTS, main
from scripts.sim2sim.policy import EmpiricalNormalization, MlpModel, STUDENT_SCHEMA, load_height_policy


class SkillTests(unittest.TestCase):
    def test_paired_routes_and_event_gates(self):
        for spawn in ("ground", "platform"):
            robot = SimpleNamespace(spawn=spawn, box=0, data=SimpleNamespace(time=0.),
                                    model=SimpleNamespace(geom_pos=np.array([[3., 2., .3]]),
                                                          geom_size=np.array([[1.5, 1.5, .3]])))

            def reset(start_xy, start_yaw):
                robot.position = start_xy

            robot.reset = reset
            cases = {case.name: case for case in skill_cases()}
            self.assertEqual(len(cases), 16)
            starts = {}
            for name, case in cases.items():
                contacts = SimpleNamespace(hand_s=None, swing_s=None)
                case.reset(robot)
                starts[name] = (*robot.position, case.yaw)
                if case.approach[2]:
                    self.assertEqual(case.command(robot, contacts), FORWARD)
                    robot.position = case.arc_start
                self.assertEqual(case.command(robot, contacts), case.approach)
                robot.data.time = 1.
                if spawn == "ground":
                    contacts.hand_s = 1.
                else:
                    contacts.swing_s = 1.
                if case.cancel:
                    self.assertEqual(case.command(robot, contacts), FORWARD)
                    robot.position[0] = case.cancel_x
                self.assertEqual(case.command(robot, contacts), case.after)
                robot.data.time = 1.30
                self.assertEqual(case.command(robot, contacts), case.second or case.after)
                self.assertEqual(case.switch_s, 1.)
                if case.cancel:
                    robot.data.time = 2.
                    self.assertEqual(case.command(robot, contacts), STOP)
            self.assertEqual(cases["2_release_all"].after, STOP)
            for sign, label in ((1, "left"), (-1, "right")):
                self.assertEqual(starts["1_straight"], starts[f"3_add_{label}"])
                self.assertEqual(starts[f"4_hold_{label}"], starts[f"5_release_{label}"])
                self.assertEqual(cases[f"4_hold_{label}"].after, (.8, 0., sign * 1.57))
                self.assertEqual(cases[f"6_reverse_{label}"].after, (.8, 0., -sign * 1.57))
                self.assertEqual(cases[f"7_side_{label}"].after, (.8, sign * .2, 0.))

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
    def test_checkpoint_and_headless(self):
        self.assertIn("g1_composable_stage3_v321_ppo_995d", EXPERIMENTS)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            file, output = Path(folder) / "model_1.pt", Path(folder) / "report.json"
            actor = MlpModel(995, [256, 128, 128], 29, torch.nn.ELU).model
            torch.save(dict(stage3_v321_version=1, student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                            policy_normalizer_state_dict=EmpiricalNormalization(995).state_dict(),
                            model_state_dict={"actor." + k: torch.zeros_like(v) for k, v in actor.state_dict().items()}),
                       file)
            self.assertEqual(load_height_policy(file).max_forward, 1.2)
            for spawn in ("ground", "platform"):
                with patch.object(sys, "argv", ["play_height_995.py", "--checkpoint", str(file), "--headless",
                                               "--output", str(output), "--spawn", spawn, "--suite", "skills",
                                               "--seconds", ".10", "--yaw-rate", "1.57"]):
                    self.assertEqual(main(), 0)
                rows = json.loads(output.read_text())["trials"]
                self.assertEqual(len(rows), 16)
                self.assertTrue(all(row["command_steps"] == 5 and row["switch_s"] is None for row in rows))
                self.assertTrue(all(row["commands"][0]["seconds"] == .1 for row in rows))
                self.assertIn("hand_s" if spawn == "ground" else "swing_s", rows[0])
