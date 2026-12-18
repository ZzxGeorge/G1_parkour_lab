"""CPU checks of ray geometry and actual phase-locked camera update method."""
import ast
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
spec = importlib.util.spec_from_file_location("depth_utils", FOLDER / "depth_distillation_utils.py")
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)
timing_spec = importlib.util.spec_from_file_location("depth_timing", FOLDER / "depth_timing.py")
timing = importlib.util.module_from_spec(timing_spec)
timing_spec.loader.exec_module(timing)


def cfg(**overrides):
    result = dict(source_width=848, source_height=480, fx=None, fy=None, ppx=None, ppy=None,
                  render_width=48, render_height=32, distortion_coeffs=(0,)*5)
    result.update(overrides)
    return SimpleNamespace(**result)


class CameraTests(unittest.TestCase):
    def camera_fixture(self):
        tree = ast.parse((FOLDER/"unified_depth_dagger_cfg.py").read_text(encoding="utf-8"))
        methods = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("depth_image", "capture_depth_frame")]
        namespace = {"torch": torch, "preprocess_depth": depth.preprocess_depth,
                     "depth_ray_grid": depth.depth_ray_grid, "remap_depth": depth.remap_depth,
                     "DepthDelivery": timing.DepthDelivery}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "depth_image", "exec"), namespace)
        camera = SimpleNamespace(frame=torch.ones(2, dtype=torch.long),
                                 data=SimpleNamespace(output={"distance_to_image_plane": torch.ones(2,32,48,1)}))
        env = SimpleNamespace(common_step_counter=0, scene={"depth_camera": camera},
                              _depth_capture_clock=timing.CaptureClock(1/30),
                              cfg=SimpleNamespace(depth_update_period_s=1/30,
                                  depth_camera=cfg(delay_range_s=(0,0), delay_jitter_s=0, frame_drop_prob=0), depth_near_m=.3, depth_far_m=3.,
                                  depth_noise_std_m=.01, depth_dropout_prob=.01,
                                  observations=SimpleNamespace(policy=SimpleNamespace(enable_corruption=True))))
        return env, camera, namespace

    def test_held_frame_noise_and_partial_reset_cache(self):
        env, camera, namespace = self.camera_fixture()
        observe = namespace["depth_image"]
        initial = observe(env).clone()
        # Held frames must not even invoke remapping or resample random numbers.
        def unexpected_remap(*args):
            self.fail("Held frame was remapped")
        namespace["remap_depth"] = unexpected_remap
        env.common_step_counter += 1
        torch.testing.assert_close(observe(env), initial, rtol=0, atol=0)
        namespace["remap_depth"] = depth.remap_depth
        env.common_step_counter += 1
        env._depth_frames[1] = -1  # Production reset invalidation.
        camera.data.output["distance_to_image_plane"][1] = 2
        new = observe(env)
        torch.testing.assert_close(new[0], initial[0], rtol=0, atol=0)
        self.assertGreater(new[1].mean(), initial[1].mean()+.2)

    def test_ppo_failure_is_cached_per_capture_and_play_bypasses_it(self):
        env, camera, namespace = self.camera_fixture()
        env.cfg.depth_dr = ppo_dr(ood_frame_prob=1.)
        observe = namespace["depth_image"]
        initial = observe(env).clone()
        self.assertGreater(initial.std(), .2)
        self.assertFalse(torch.equal(initial[0], initial[1]))
        rng = torch.get_rng_state()
        env.common_step_counter += 1
        torch.testing.assert_close(observe(env), initial, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        env._depth_frames[1] = -1
        env.common_step_counter += 1
        updated = observe(env).clone()
        self.assertTrue(torch.equal(updated[0], initial[0]))
        self.assertFalse(torch.equal(updated[1], initial[1]))
        env.cfg.observations.policy.enable_corruption = False
        env._depth_frames[:] = -1
        env.common_step_counter += 1
        expected = depth.preprocess_depth(camera.data.output["distance_to_image_plane"])
        torch.testing.assert_close(observe(env), expected, rtol=0, atol=0)

    def test_tiled_capture_preserves_other_environments(self):
        tree = ast.parse((FOLDER/"d435i_camera.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PhaseLockedTiledCamera")
        class FakeTiled:
            def _update_buffers_impl(self, env_ids):
                self._data.output["depth"][:] = 9  # Actual tiled annotator overwrites all tiles.
        namespace = {"torch": torch, "TiledCamera": FakeTiled}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "tiled_capture", "exec"), namespace)
        sensor = namespace["PhaseLockedTiledCamera"]()
        sensor.num_instances, sensor.device = 2, "cpu"
        sensor._data = SimpleNamespace(output={"depth": torch.tensor([[1.],[2.]])})
        sensor._update_buffers_impl(torch.tensor([1]))
        torch.testing.assert_close(sensor._data.output["depth"], torch.tensor([[1.],[9.]]))

    def test_nominal_fov_and_ray_coverage(self):
        settings = cfg()
        (fx, fy, cx, cy), focal = depth.depth_projection(settings)
        self.assertAlmostEqual(math.degrees(2*math.atan(848/2/fx)), 87)
        self.assertAlmostEqual(math.degrees(2*math.atan(480/2/fy)), 58)
        grid = depth.depth_ray_grid(settings, "cpu")
        self.assertEqual(grid.shape, (1, 32, 48, 2))
        self.assertLess(grid.abs().max(), 1)
        # A sloped plane encoded by ray X: wrong vertical FOV alone is not enough
        # to pass; check both ray axes against independently computed native rays.
        y, x = torch.meshgrid(torch.arange(32), torch.arange(48), indexing="ij")
        for raw, actual, center, target_f in [
            ((x-24)/focal, torch.floor((torch.arange(48)+.5)*848/48), cx, fx),
            ((y-16)/focal, torch.floor((torch.arange(32)+.5)*480/32), cy, fy)]:
            mapped = depth.remap_depth(raw.float()[None], grid)[0]
            expected = (actual-center)/target_f
            expected = expected[None, :] if len(actual) == 48 else expected[:, None]
            self.assertLessEqual((mapped-expected).abs().max(), .501/focal)

    def test_calibrated_offcenter_unequal_focal_lengths(self):
        settings = cfg(fx=430., fy=428., ppx=410., ppy=237.)
        self.assertEqual(depth.depth_projection(settings)[0], (430., 428., 410., 237.))
        self.assertLess(depth.depth_ray_grid(settings, "cpu").abs().max(), 1)
        mapped = depth.remap_depth(torch.full((2,32,48,1), 1.65), depth.depth_ray_grid(settings,"cpu"))
        torch.testing.assert_close(depth.preprocess_depth(mapped), torch.full((2,32,48), .5))

    def test_invalid_calibration(self):
        for settings in (cfg(fx=400.), cfg(source_width=640), cfg(distortion_coeffs=(.01,0,0,0,0)),
                         cfg(fx=-1, fy=400, ppx=400, ppy=240)):
            with self.assertRaises(ValueError):
                depth.depth_projection(settings)

    def test_sensor_does_not_capture_between_deadlines(self):
        tree = ast.parse((FOLDER/"d435i_camera.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PhaseLockedTiledCamera")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "update")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "camera_update", "exec"), namespace)
        sensor = SimpleNamespace(cfg=SimpleNamespace(update_period=1/30),
                                 _timestamp=torch.zeros(2,dtype=torch.float64),
                                 _timestamp_last_update=torch.zeros(2,dtype=torch.float64),
                                 _is_outdated=torch.zeros(2,dtype=torch.bool))
        sensor._update_outdated_buffers = lambda: self.fail("Unscheduled capture")
        for tick in range(400):
            namespace["update"](sensor, .005, force_recompute=True)
        self.assertFalse(sensor._is_outdated.any())


def ppo_dr(**kwargs):
    # Load the actual defaults without importing Isaac Lab.
    tree = ast.parse((FOLDER/"masked_transition_depth_ppo_cfg.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DepthPpoRandomizationCfg")
    scope = {"configclass": dataclass}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "depth_dr", "exec"), scope)
    return scope[cls.name](**kwargs)


class DepthRandomizationTests(unittest.TestCase):
    def test_disparity_shadows_only_on_background_and_valid_range(self):
        raw = torch.ones(2, 7, 13)
        raw[:, :, 6:] = 2.
        raw[1, :, :3] = torch.tensor([float("inf"), float("nan"), .1])
        dr = ppo_dr(edge_dropout_prob=1., patch_dropout_prob=0., far_noise_std_m=0.,
                    blur_prob=0., ood_frame_prob=0.)
        expected = depth.preprocess_depth(raw)
        expected[:, :, 6:8] = 1.
        torch.testing.assert_close(depth.preprocess_depth(raw, dr=dr), expected)

    def test_blur_preserves_holes_and_constant_surfaces(self):
        raw = torch.full((3, 32, 48), 1.5)
        raw[0, 7:15, 9:20] = 0
        raw[1] = float("nan")
        raw[2, :, 24:] = 2.0
        dr = ppo_dr(blur_prob=1., edge_dropout_prob=0., far_noise_std_m=0.,
                    patch_dropout_prob=0., ood_frame_prob=0.)
        out = depth.preprocess_depth(raw, dr=dr)
        clean = depth.preprocess_depth(raw)
        torch.testing.assert_close(out[:2], clean[:2])
        self.assertGreater(out[2, 0, 23], clean[2, 0, 23])
        self.assertLess(out[2, 0, 24], clean[2, 0, 24])

    def test_range_noise_and_legacy_opt_out(self):
        torch.manual_seed(17)
        raw = torch.tensor([.6, 2.7])[:, None, None].expand(2, 128, 128)
        dr = ppo_dr(blur_prob=0., edge_dropout_prob=0., patch_dropout_prob=0., ood_frame_prob=0.)
        residual = depth.preprocess_depth(raw, noise_std_m=.01, dr=dr) * 2.7 + .3 - raw
        self.assertGreater(residual[1].std(), 2 * residual[0].std())
        dr.enabled = False
        torch.manual_seed(29)
        baseline = depth.preprocess_depth(raw, noise_std_m=.01, dropout_prob=.01)
        torch.manual_seed(29)
        torch.testing.assert_close(depth.preprocess_depth(raw, noise_std_m=.01, dropout_prob=.01, dr=dr),
                                   baseline, rtol=0, atol=0)

    def test_patch_masks_and_bad_config(self):
        torch.manual_seed(33)
        raw = torch.ones(4, 32, 48, 1)
        dr = ppo_dr(patch_dropout_prob=.5, ood_frame_prob=0.)
        out = depth.preprocess_depth(raw, dr=dr)
        dropped = (out == 1).reshape(4, 16, 2, 16, 3)
        self.assertTrue(torch.equal(dropped.any((2,4)), dropped.all((2,4))))
        self.assertTrue(.4 < dropped.float().mean() < .6)
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        for bad in (dict(blur_sigma_px=0), dict(far_noise_std_m=-.1), dict(ood_frame_prob=1.1)):
            with self.assertRaises(ValueError):
                depth.preprocess_depth(raw, dr=ppo_dr(**bad))


if __name__ == "__main__":
    unittest.main()
