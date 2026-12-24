"""Numerical checks for same-state Fusion scan comparisons."""

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec
from instinct_rl.composable_parkour.fusion_scan_stats import FusionScanStats
from scripts.composable_parkour.diagnose_fusion_scan import collect, probe_layout
from scripts.tests.test_composable_dagger import teacher_files
from scripts.tests.test_height_995_env import _load_buffer, task_module


class FusionStatsTests(unittest.TestCase):
    def test_same_state_frozen_inference_and_executed_branch(self):
        task = task_module(_load_buffer()[1])
        n = 160
        platform, xy = probe_layout(torch.arange(n), 1.5)
        terrain = NS(cfg=NS(sizes=((3., 3.),)), top=torch.full((n,), .62), delta_h=torch.full((n,), .04))
        buffer = NS(terrain=terrain, platform_loco=platform)
        root = torch.zeros(n, 3)
        root[:, :2] = xy
        sensor = NS(pos_w=root.clone())
        sensor.pos_w[:, 2] = .9 + platform * .58
        # The final forward column of the physical scan sees a drop on platform rows.
        raw_rays = torch.full((n, 17, 31), .4)
        raw_rays[platform, :, -1] = 1.2
        task.mdp.height_scan = lambda env, sensor_cfg, offset: raw_rays.flatten(1)

        class Scene(dict):
            env_origins = torch.zeros(n, 3)
            sensors = {"torso": NS(data=sensor)}

        scene = Scene(robot=NS(data=NS(root_link_pos_w=root)), motion_reference=NS(motion_buffers={"mirror": buffer}))
        scan = NS(clip=(-1., 1.), params=dict(sensor_cfg=NS(name="torso")))
        policy = task.teacher_policy(NS(height_scan=scan), "loco")
        cfg = NS(observations=NS(teacher_loco=policy), fusion_height_scan_mode="support_plane")
        raw = NS(scene=scene, cfg=cfg)
        flat = torch.cat((scan.func(raw, **scan.params), torch.randn(n, 96)), dim=1)
        info = {"observations": {"teacher_loco": flat}}
        env = NS(unwrapped=raw, device="cpu", num_envs=n, reset=lambda: (None, info), step=Mock(return_value=(None,)*4))
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            specs, native = teacher_files(Path(folder))
            teacher = TeacherAdapter(TeacherSpec.from_config(specs[0]), "cpu")
        teacher.configure_action_order(list(G1_JOINT_ORDER))
        teacher.act = Mock(wraps=teacher.act)
        stats = FusionScanStats(G1_JOINT_ORDER)
        collect(env, teacher, stats, 1)
        real, virtual = [call.args[0] for call in teacher.act.call_args_list]
        torch.testing.assert_close(real[:, 272:], virtual[:, 272:], atol=0, rtol=0)
        torch.testing.assert_close(virtual, flat)
        self.assertEqual(real.max(dim=0).values[:272].max(), 1.)
        env.step.assert_called_once()
        actor, norm = native[0]
        torch.testing.assert_close(env.step.call_args.args[0], actor.act_inference(norm(flat)))
        result = stats.summary()
        for row in result.values():
            self.assertEqual(row["count"], 32)
            self.assertEqual(set(row["direction_counts"].values()), {4})
        self.assertLess(result["flat"]["overall_rms"], 1.e-6)
        self.assertGreater(result["0.55-0.6"]["overall_rms"], 0.)
        self.assertAlmostEqual(result["0.55-0.6"]["changed_ray_fraction"]["mean"], 1/16)

    def test_boundaries_and_snapshots(self):
        stats = FusionScanStats(G1_JOINT_ORDER)
        d = torch.tensor([0., 1.5000001, 1.5, 1.2, .9, .6, .55, .549, 1.51])
        platform = d > 0
        obs, action = torch.zeros(len(d), 368), torch.zeros(len(d), 29)
        stats.add(obs, obs, action, action, platform, d, torch.arange(len(d)) % 8)
        platform.zero_()
        d.zero_()
        result = stats.summary()
        self.assertEqual({k: v["count"] for k, v in result.items()},
                         {"flat": 1, "1.2-1.5": 3, "0.9-1.2": 1, "0.6-0.9": 1, "0.55-0.6": 1})
        self.assertEqual(result["0.55-0.6"]["direction_counts"]["pivot_right"], 1)
        self.assertEqual(result["flat"]["changed_ray_fraction"]["max"], 0)

    def test_paired_metrics(self):
        stats = FusionScanStats(G1_JOINT_ORDER)
        x = torch.zeros(1, 368)
        a = torch.zeros(1, 29)
        meta = (torch.tensor([True]), torch.tensor([.7]), torch.tensor([1]))
        stats.add(x, x, a, a, *meta)
        real = x.clone()
        real[:, :136] = .5
        real[:, 136:272] = 1.e-6
        real[:, 272:] = 1.
        altered = a.clone()
        altered[:, :2] = torch.tensor([-3., 4.])
        stats.add(real, x, a, altered, *meta)
        result = stats.summary()
        row = result["0.6-0.9"]
        self.assertAlmostEqual(row["action_rms"]["mean"], 2.5 / math.sqrt(29))
        self.assertAlmostEqual(row["overall_rms"], 5 / math.sqrt(58))
        self.assertAlmostEqual(row["action_mae"]["mean"], 3.5 / 29)
        self.assertAlmostEqual(row["max_joint_abs"]["p95"], 3.8)
        self.assertEqual(row["max_joint_abs"]["max"], 4)
        self.assertEqual(row["joint_abs"][G1_JOINT_ORDER[0]]["mean"], 1.5)
        self.assertEqual(row["changed_ray_fraction"]["mean"], .25)
        self.assertIsNone(result["flat"]["action_rms"]["mean"])
        json.dumps(result, allow_nan=False)
