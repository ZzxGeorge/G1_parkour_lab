"""Stage 4A.1 single-stream DR, clean teacher and outgoing event checks without Isaac Sim."""

import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests.test_depth_timing import load
from scripts.tests.test_stage4a_scene import load_scene
from scripts.tests.test_stage5a_sensors import G1, advance, fixture, sensors


def single_camera(**kwargs):
    env = fixture(**kwargs)
    env.cfg.observations = NS(teacher=env.cfg.observations.reference)
    env.cfg.sensors.curriculum_enabled = False
    sensors.init_sensor_state(env, env.cfg, with_reference=False)
    return env


class Stage4A1Sensors(unittest.TestCase):
    def test_single_stream_equals_5a1_online_and_preserves_timing(self):
        paired = fixture(completed=1500, delay=.04)
        single = single_camera(delay=.04)
        for env in (paired, single):
            env.raw[:, :, :20] = 2.4
            env.raw[:, 0, 1] = float("nan")

        def sample(env):
            torch.manual_seed(44)
            initial = sensors.tapped_depth(env)
            self.assertIs(initial, sensors.tapped_depth(env))
            for tick in range(1, 21):
                advance(env, 1. + .05 * tick)
                if tick == 15:
                    sensors.reset_sensors(env, torch.tensor([1]))
                    env.raw[1] = 2.5
                frames = sensors.tapped_depth(env)
            return initial, frames, env._depth_history.read()[1], sensors.sensor_metrics(env)

        initial, online, times, metrics = sample(paired)
        first, student, timestamps, report = sample(single)
        self.assertIsNone(single._reference_history)
        self.assertEqual(single._depth_delivery.image.shape, (3, 1, 32, 48))
        self.assertEqual(student.shape, (3, 4, 32, 48))
        self.assertTrue(torch.equal(initial, first) and torch.equal(online, student))
        self.assertTrue(torch.equal(times, timestamps))
        self.assertEqual(single._depth_capture_clock.frames, 12)
        self.assertEqual(report["Depth/alpha"], 1.)
        self.assertEqual(report["Depth/actor_invalid_fraction"], metrics["Depth/actor_invalid_fraction"])
        self.assertNotIn("Depth/reference_invalid_fraction", report)

    def test_student_noise_is_cached_and_teacher_is_unchanged(self):
        env = single_camera(n=8)
        clean = {key: value.clone() for key, value in env.proprio.items()}
        for name, width in zip(sensors.PROPRIO_NOISE_TERMS, (.05, .20, .01, 1.5), strict=True):
            noisy = sensors.noisy_proprio(env, name)
            self.assertFalse(torch.equal(noisy, clean[name]))
            self.assertLessEqual((noisy - clean[name]).abs().max().item(), width + 1.e-6)
            self.assertTrue(torch.equal(noisy, sensors.noisy_proprio(env, name)))
            term = getattr(env.cfg.observations.teacher, name)
            self.assertTrue(torch.equal(term.func(env, **term.params), clean[name]))
        env.common_step_counter += 1
        self.assertFalse(torch.equal(noisy, sensors.noisy_proprio(env, name)))

    def test_pre_reset_source_and_timeouts(self):
        with patch.dict(sys.modules, {
            "isaaclab.utils": NS(configclass=lambda c: c),
            "stage4a.composable_depth_stage4a_cfg": load_scene(),
            "stage4a.composable_depth_stage5a_cfg": NS(ComposableDepthStage5AEnvCfg_PLAY=object,
                                                      Stage5APolicyCfg=object),
            "stage4a.masked_transition_depth_ppo_cfg": NS(DepthPpoRandomizationCfg=object),
            "stage4a.stage5a_sensors": sensors,
        }):
            scene = load("stage4a.composable_depth_stage4a1_cfg", G1 / "composable_depth_stage4a1_cfg.py")
        env = single_camera()
        env.cfg.push = NS(enabled=True)
        with self.assertRaisesRegex(ValueError, "push.enabled=false"):
            scene.ComposableDepthStage4A1Env._init_depth(env, env.cfg)
        cls = scene.DepthStage4A1State
        stage = cls.__new__(cls)
        stage.group = torch.tensor([1, 2])
        off = stage.loco = stage.recovered = torch.tensor([False, False])
        stage.source = torch.tensor([0, 2])
        stage.commands = NS(requires_cross=~off)
        stage.core_timeout = torch.tensor([True, False])
        events = NS(core=stage.core_timeout, post=off, timeout=~stage.core_timeout, completed=off, fall=off)
        row = stage._step_info(events)
        stage.source.zero_()
        stage.core_timeout.zero_()
        self.assertEqual(row["phase"].tolist(), [2, 1])
        self.assertEqual(row["source"].tolist(), [0, 2])
        self.assertEqual(row["core_timeout"].tolist(), [True, False])
        self.assertEqual(row["timeout"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
