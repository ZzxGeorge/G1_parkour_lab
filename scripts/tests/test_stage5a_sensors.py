"""CPU tests of the production Stage 5A capture, delivery, reset and noise callbacks."""

import ast
import importlib
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


G1 = Path(__file__).resolve().parents[2] / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
# Load the simulator-free modules without running the G1 gym registration.
package = ModuleType("stage5a_sensor_tests")
package.__path__ = [str(G1)]
sys.modules[package.__name__] = package
sensors = importlib.import_module(".stage5a_sensors", package.__name__)
depth = importlib.import_module(".depth_distillation_utils", package.__name__)


def defaults(file, name):
    tree = ast.parse((G1 / file).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    scope = {"configclass": dataclass}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), file, "exec"), scope)
    return scope[name]()


def fixture(n=3, completed=0, delay=0., drop=0.):
    camera_cfg = defaults("d435i_camera.py", "D435iDepthCfg")
    camera_cfg.delay_range_s = (delay, delay)
    camera_cfg.frame_drop_prob, camera_cfg.delay_jitter_s = drop, 0.
    camera_cfg.randomize_capture_phase = False
    dr = defaults("masked_transition_depth_ppo_cfg.py", "DepthPpoRandomizationCfg")
    proprio = {name: torch.randn(n, width) for name, width in zip(sensors.PROPRIO_NOISE_TERMS, (3, 3, 29, 29))}
    reference = SimpleNamespace(**{
        name: SimpleNamespace(func=lambda env, key: env.proprio[key], params={"key": name})
        for name in proprio
    })
    cfg = SimpleNamespace(sensors=sensors.Stage5ASensorCfg(), depth_camera=camera_cfg, depth_dr=dr,
                          stage5a_iteration=completed, depth_update_period_s=1/30, depth_taps=(12, 6, 2, 0),
                          depth_near_m=.3, depth_far_m=3., depth_noise_std_m=.01, depth_dropout_prob=.01,
                          observations=SimpleNamespace(reference=reference), seed=1234)
    raw = torch.ones(n, 32, 48, 1)
    camera = SimpleNamespace(data=SimpleNamespace(output={"distance_to_image_plane": raw}))
    env = SimpleNamespace(cfg=cfg, scene={"depth_camera": camera}, raw=raw, num_envs=n,
                          common_step_counter=0, proprio=proprio)
    sensors.init_sensor_state(env, cfg)
    return env


def advance(env, z):
    for _ in range(4):
        if env._depth_capture_clock.tick(.005):
            env.raw.fill_(z)
            sensors.capture_depth_frame(env)
    env.common_step_counter += 1


class Stage5ASensors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_disabled_enhancements_match_all_6612_and_stage4a_pixels(self):
        env = fixture()
        env.cfg.depth_dr.enabled = env.cfg.sensors.proprio_enabled = False
        sensors.set_sensor_iteration(env, 1500)
        seed = torch.get_rng_state()
        ref = sensors.tapped_depth(env, reference=True)
        actor = sensors.tapped_depth(env)
        command, last_action = torch.randn(env.num_envs, 3), torch.randn(env.num_envs, 29)

        def pack(values, frames):
            history = [v.repeat(1, 5) for v in (*values, last_action)]
            return torch.cat([command, *history, frames.flatten(1)], dim=1)

        policy = pack([sensors.noisy_proprio(env, name) for name in env.proprio], actor)
        self.assertEqual(policy.shape, (3, 6612))
        self.assertTrue(torch.equal(policy, pack(env.proprio.values(), ref)))
        torch.set_rng_state(seed)
        old = depth.preprocess_depth(depth.remap_depth(env.raw, env._depth_ray_grid),
                                     noise_std_m=.01, dropout_prob=.01)
        self.assertTrue(torch.equal(ref[:, -1], old))

    def test_shared_gaussian_and_pixel_loss_with_range_dependent_sigma(self):
        env = fixture(completed=1500)
        dr = env._sensor_dr
        dr.edge_dropout_prob = dr.patch_dropout_prob = dr.blur_prob = dr.ood_frame_prob = 0.
        z = torch.linspace(.6, 2.7, 48).expand(8, 32, 48)
        image, invalid = sensors.paired_depth(z, env.cfg, dr)
        strong, weak = image.unbind(1)
        valid = weak < 1.
        self.assertTrue(torch.equal(valid, strong < 1.))
        self.assertTrue(torch.equal(invalid, (~valid).sum().expand(2)))
        sigma = .01 + .02 * (z - .3) / 2.7
        torch.testing.assert_close(((strong * 2.7 + .3 - z) / sigma)[valid],
                                   ((weak * 2.7 + .3 - z) / .01)[valid], rtol=0., atol=6e-5)

    def test_ood_affects_only_current_online_capture_and_counts_invalid(self):
        env = fixture(completed=1500)
        env._sensor_dr.enabled = False
        first = sensors.tapped_depth(env).clone()
        env._sensor_dr.enabled = True
        env._sensor_dr.ood_frame_prob = 1.
        sensors.sensor_metrics(env)
        advance(env, 1.5)
        self.assertTrue(torch.equal(first, sensors.tapped_depth(env)))
        advance(env, 1.5)
        reference = sensors.tapped_depth(env, reference=True)
        actor = sensors.tapped_depth(env)
        self.assertTrue(torch.equal(first[:, :-1], actor[:, :-1]))
        self.assertTrue(torch.equal(first[:, :-1], reference[:, :-1]))
        self.assertGreater(actor[:, -1].std(), .2)
        self.assertLess(reference[:, -1].std(), .10)
        rng = torch.get_rng_state()
        advance(env, 2.)
        self.assertTrue(torch.equal(actor, sensors.tapped_depth(env)))
        self.assertTrue(torch.equal(reference, sensors.tapped_depth(env, reference=True)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        logs = sensors.sensor_metrics(env)
        self.assertEqual(logs["Depth/actor_invalid_fraction"], 1.)
        self.assertLess(logs["Depth/reference_invalid_fraction"], .03)
        self.assertEqual(logs["Depth/timestamp_mismatches"], 0)

    def test_dropped_frames_and_four_control_taps_are_synchronous(self):
        env = fixture(drop=1.)
        first = sensors.tapped_depth(env).clone()
        for _ in range(4):
            advance(env, 1.3)
            self.assertTrue(torch.equal(first, sensors.tapped_depth(env)))
        env._depth_delivery.drop_prob = 0.
        for i in range(5, 21):
            advance(env, 1. + i * .05)
            for branch in (True, False, False, True):
                sensors.tapped_depth(env, reference=branch)
        # At t=.40, the four 50 Hz history slots were recorded at .16, .28, .36, .40.
        # Actual 30 Hz captures ceil to the next 5 ms physics tick.
        expected = torch.tensor([.135, .270, .335, .400], dtype=torch.float64)
        self.assertEqual(env._depth_capture_clock.frames, 12)
        for history in (env._depth_history, env._reference_history):
            self.assertEqual(history.length, 13)
            torch.testing.assert_close(history.read()[1], expected.expand(3, 4))
        self.assertEqual(sensors.sensor_metrics(env)["Depth/timestamp_mismatches"], 0)

    def test_partial_reset_clears_only_its_queue_and_prefills_both_histories(self):
        env = fixture(delay=.04)
        sensors.tapped_depth(env)
        advance(env, 1.8)
        sensors.tapped_depth(env)
        advance(env, 1.8)
        sensors.reset_sensors(env, torch.tensor([0]))
        env.raw[0] = 2.4
        for branch in (False, True):
            image = sensors.tapped_depth(env, reference=branch)
            self.assertGreater(image[0].mean(), .7)
            self.assertLess(image[1:].mean(), .35)
            self.assertTrue(torch.equal(image[0, 0], image[0, -1]))
        self.assertTrue(torch.isneginf(env._depth_delivery.captured[:, 0]).all())
        self.assertTrue(torch.isfinite(env._depth_delivery.captured[0, 1:]).all())
        for _ in range(2):
            advance(env, 1.3)
            sensors.tapped_depth(env, reference=True)
        for history in (env._depth_history, env._reference_history):
            times = history.read()[1]
            torch.testing.assert_close(times[0], times.new_full((4,), .04))
            torch.testing.assert_close(times[1:, -1], times.new_full((2,), .035))
        self.assertEqual(env._depth_capture_clock.frames, 2)

    def test_resume_curriculum_and_cached_proprioception(self):
        env = fixture(n=8, completed=999)
        self.assertEqual(env._sensor_alpha, .5)
        for i, a in ((0, .25), (499, .25), (500, .5), (1000, .75), (1499, .75), (1500, 1.)):
            sensors.set_sensor_iteration(env, i)
            self.assertEqual(env._sensor_alpha, a)
            self.assertAlmostEqual(env._sensor_dr.far_noise_std_m, .01 + a * .02)
            self.assertEqual(env._sensor_dr.blur_prob, a * .5)
            self.assertEqual(env._sensor_dr.ood_frame_prob, a * .002)
        sensors.set_sensor_iteration(env, 499)
        initial = {k: sensors.noisy_proprio(env, k) for k in env.proprio}
        sensors.set_sensor_iteration(env, 1500)
        for k, v in initial.items():
            self.assertTrue(torch.equal(sensors.noisy_proprio(env, k), v))
            self.assertFalse(torch.equal(v, env.proprio[k]))
            self.assertLessEqual((v - env.proprio[k]).abs().max(), .25 * getattr(env.cfg.sensors, k) + 1e-6)
        sensors.reset_sensors(env, torch.tensor([1, 2]))
        for k, v in initial.items():
            updated = sensors.noisy_proprio(env, k)
            self.assertTrue(torch.equal(updated[3:], v[3:]))
            self.assertFalse(torch.equal(updated[1:3], v[1:3]))
        env.cfg.sensors.curriculum_enabled, env.cfg.sensors.fixed_alpha = False, .8
        sensors.set_sensor_iteration(env, 0)
        self.assertEqual(env._sensor_alpha, .8)
        self.assertEqual(env.cfg.depth_dr.blur_prob, .5)

    def test_independent_camera_mounts_and_cross_reset_readback(self):
        env = fixture(n=32)

        class CameraView:
            count = env.num_envs
            prim_paths = [f"/World/envs/env_{i}/Robot/torso_link/unified_depth_camera" for i in range(count)]
            pos = torch.tensor(depth.D435_POSITION).repeat(count, 1)
            w, x, y, z = depth.D435_OPTICAL_ROTATION
            quat = torch.tensor([-x, w, z, -y]).repeat(count, 1)  # ROS optical -> USD OpenGL

            def get_local_poses(self):
                return self.pos.clone(), self.quat.clone()

            def set_local_poses(self, pos, quat):
                self.pos.copy_(pos)
                self.quat.copy_(quat)

        view = env.scene["depth_camera"]._view = CameraView()
        initial, orientation = view.get_local_poses()
        sensors.install_camera(env)
        pos, quat = view.get_local_poses()
        self.assertLessEqual((pos - initial).abs().max(), .002001)
        self.assertEqual(pos.unique(dim=0).size(0), env.num_envs)
        self.assertEqual(quat.unique(dim=0).size(0), env.num_envs)
        torch.testing.assert_close(quat.norm(dim=-1), torch.ones(env.num_envs))
        self.assertLess((quat - orientation).norm(dim=-1).max(), .006)
        env.common_step_counter += 1
        sensors.reset_sensors(env, torch.tensor([2]))
        sensors.install_camera(env)
        self.assertTrue(torch.equal(pos, view.pos) and torch.equal(quat, view.quat))
        self.assertTrue(env._mount_reset_checked)
        env._mount_reset_checked = False
        view.pos[2] = view.pos[0]
        with self.assertRaisesRegex(RuntimeError, "camera transforms"):
            sensors.reset_sensors(env, torch.tensor([2]))


if __name__ == "__main__":
    unittest.main()
