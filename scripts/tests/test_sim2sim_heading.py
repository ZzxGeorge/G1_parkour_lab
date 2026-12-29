"""Flat heading tests with synthetic traces, native Actor formats and real MuJoCo physics."""

import csv
from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.sim2sim import eval_heading as ev
from scripts.sim2sim.play_height_995 import EXPERIMENTS
from scripts.sim2sim.policy import (AMP_POLICY_TERMS, EmpiricalNormalization, G1_JOINT_ORDER, MlpModel,
                                   STUDENT_SCHEMA, load_height_policy)


class HeadingTests(unittest.TestCase):
    def test_unwrap_start_frame_interpolation_and_incomplete_windows(self):
        # The robot finishes a left turn just below pi, then rotates another full revolution.
        dt, start = .02, 75
        t = np.arange(-start, 1101) * dt
        yaw = np.deg2rad(179.) + np.where(t >= 0., .45*t, t)
        x = .9*t
        y = -.1*x
        c, s = np.cos(yaw[start]), np.sin(yaw[start])
        trace = dict(yaw_rad=np.arctan2(np.sin(yaw), np.cos(yaw)),
                     world_x_m=3. + c*x - s*y, world_y_m=4. + s*x + c*y,
                     actual_wz_radps=np.where(t > 0., .45, 1.), time_s=t + start*dt,
                     actual_vx_mps=x*0 + .9, command_vx_mps=x*0 + 1.)
        partial = {k: v[:start+251] for k, v in trace.items()}
        full = ev.analyze(trace, start, dt, False)
        self.assertAlmostEqual(full["heading_drift_20s_deg"], math.degrees(9.))
        self.assertAlmostEqual(full["mean_signed_yaw_rate"], .45)
        self.assertAlmostEqual(full["vx_mae_mps"], .1)
        self.assertAlmostEqual(full["lateral_deviation_5m"], -.5)
        self.assertAlmostEqual(full["abs_lateral_deviation_10m"], 1.)
        fall = ev.analyze(partial, start, dt, True)
        self.assertIsNone(fall["heading_drift_5s_deg"])
        self.assertIsNone(fall["lateral_deviation_5m"])
        self.assertAlmostEqual(fall["heading_drift_2s_deg"], math.degrees(.9))
        self.assertAlmostEqual(ev.lateral_at(np.array([0., 4., 6., 2., 6.]), np.arange(5.), 5.), 1.5)

    def test_no_heading_feedback_left_right_schedules_and_single_reset(self):
        class Spinner:
            fallen = False
            position = np.zeros(3)
            resets = 0

            def reset(self):
                self.resets += 1
                self.angle = 0.

            @property
            def rotation(self):
                c, s = math.cos(self.angle), math.sin(self.angle)
                return np.array([[c, -s], [s, c]])

            def velocity(self):
                return (0., 0., -.4)

            def observe(self, cmd):
                return cmd

            def step(self, action):
                self.angle -= .4 * .02  # independent of the submitted command

        cfg = ev.parse_args(["--checkpoint", "dummy.pt", "--turn-speed", ".3"])
        robot = Spinner()
        for sign in (-1, 1):
            m, trace = ev.run_case(robot, lambda x: x, .8, sign, cfg, .02)
            steps = np.array(trace["phase"])
            self.assertEqual(m["straight_samples"], 1250)
            self.assertAlmostEqual(m["mean_signed_yaw_rate"], -.4)
            self.assertAlmostEqual(m["mean_abs_yaw_rate"], .4)
            self.assertIsNone(m["lateral_deviation_10m"])
            self.assertAlmostEqual(m["heading_drift_10s_deg"], math.degrees(-4.))
            np.testing.assert_equal(trace["command_wz_radps"][steps == "turn"], sign)
            np.testing.assert_equal(trace["command_wz_radps"][steps == "straight"], 0.)
            np.testing.assert_equal(trace["command_vx_mps"][steps == "straight"], .8)
        self.assertEqual(robot.resets, 2)

    @unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("matplotlib"),
                         "Install sim2sim dependencies")
    def test_multiple_checkpoints_native_fusion_and_outputs(self):
        def save(path, dim, **kwargs):
            actor = MlpModel(dim, [256, 128, 128], 29, torch.nn.ELU).model
            weights = {"actor." + k: torch.zeros_like(v) for k, v in actor.state_dict().items()}
            torch.save(dict(model_state_dict=weights,
                            policy_normalizer_state_dict=EmpiricalNormalization(dim).state_dict(), **kwargs), path)

        self.assertIn("g1_composable_stage3_v33a1_ppo_995d", EXPERIMENTS)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            v33, v2, fusion = (root / name for name in ("v33.pt", "v2.pt", "fusion.pt"))
            for path, key in ((v33, "stage3_v33a1_version"), (v2, "stage2_version")):
                save(path, 995, student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA, **{key: 1})
            save(fusion, 368, fusion_method="g1_amp_fusion_v1",
                 fusion_contract=dict(action="default+1.0*action", dt=.02, actions=29,
                                      joints=list(G1_JOINT_ORDER), policy=AMP_POLICY_TERMS,
                                      network=dict(actor_hidden_dims=[256, 128, 128], activation="elu")))
            self.assertEqual(load_height_policy(v33).max_forward, 1.2)
            self.assertEqual(ev.main(["--checkpoint", str(v2), str(v33), "--fusion-checkpoint", str(fusion),
                                      "--labels", "Stage2", "V33A1", "Fusion", "--speeds", ".8",
                                      "--output-dir", str(root / "eval")]), 0)
            out, = (root / "eval").iterdir()
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([item["obs_dim"] for item in summary["config"]["checkpoints"]], [995, 995, 368])
            self.assertEqual(len(summary["results"]), 9)
            with (out / "trajectories.csv").open() as f:
                initial = [row for row in csv.DictReader(f) if row["phase"] == "reset"]
            self.assertEqual(len(initial), 9)
            self.assertEqual(len({tuple(r[k] for k in ("world_x_m", "world_y_m", "heading_deg")) for r in initial}), 1)
            self.assertTrue((out / "summary.md").is_file() and (out / "summary.csv").is_file())
            for ext in ("png", "pdf"):
                self.assertEqual(len(list((out / "figures").glob("*." + ext))), 4)
