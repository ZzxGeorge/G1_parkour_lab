"""CPU integration checks: geometry, depth preprocessing, CNN DAgger and checkpoint loading."""

import contextlib
import ast
import importlib.util
import io
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl import modules
from instinct_rl.algorithms.heterogeneous_dagger import HeterogeneousMultiExpertDagger, TeacherAdapter, TeacherSpec

PATH = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
spec = importlib.util.spec_from_file_location("depth_math", PATH / "depth_distillation_utils.py")
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)
torch.set_num_threads(1)


class DepthTests(unittest.TestCase):
    def test_mount_matches_official_urdf_and_points_forward_down(self):
        urdf = ROOT / "source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf"
        joint = ET.parse(urdf).getroot().find("joint[@name='d435_joint']")
        self.assertEqual(joint.find("parent").get("link"), "torso_link")
        self.assertEqual(tuple(map(float, joint.find("origin").get("xyz").split())), depth.D435_POSITION)
        self.assertEqual(float(joint.find("origin").get("rpy").split()[1]), depth.D435_PITCH)
        q = torch.tensor(depth.D435_OPTICAL_ROTATION, dtype=torch.float64)
        self.assertAlmostEqual(q.norm().item(), 1.)
        optical_z = torch.tensor([0., 0., 1.], dtype=q.dtype)
        v = optical_z + 2 * torch.cross(q[1:], torch.cross(q[1:], optical_z, dim=0) + q[0] * optical_z, dim=0)
        torch.testing.assert_close(v, torch.tensor([math.cos(depth.D435_PITCH), 0., -math.sin(depth.D435_PITCH)], dtype=q.dtype))

    def test_fov(self):
        p = depth.pinhole_parameters()
        self.assertAlmostEqual(math.degrees(2 * math.atan(p['horizontal_aperture'] / (2*p['focal_length']))), 87.)
        self.assertAlmostEqual(math.degrees(2 * math.atan(p['vertical_aperture'] / (2*p['focal_length']))), 58.)

    def test_invalid_depth_and_z_scaling(self):
        raw = torch.tensor([[[[0.3], [1.65], [3.0], [0.0], [float('inf')], [float('nan')], [0.2], [4.0]]]])
        result = depth.preprocess_depth(raw)
        torch.testing.assert_close(result, torch.tensor([[[0., .5, 1., 1., 1., 1., 1., 1.]]]))
        self.assertTrue(torch.isnan(raw[0, 0, 5, 0]))  # Input is untouched.

    def test_noise_dropout_and_validation(self):
        raw = torch.ones(4, 32, 48)
        self.assertTrue((depth.preprocess_depth(raw, dropout_prob=1.) == 1).all())
        noisy = depth.preprocess_depth(raw, noise_std_m=.01)
        self.assertTrue(torch.isfinite(noisy).all() and (noisy >= 0).all() and (noisy <= 1).all())
        self.assertGreater(noisy.std().item(), 0.)
        with self.assertRaises(ValueError): depth.preprocess_depth(raw, far=.1)

    def test_pixel_normalization_passthrough(self):
        norm = modules.EmpiricalNormalizationWithPassthrough(6624, passthrough_slices=[(480, 6624)])
        raw = torch.rand(8, 6624)
        result = norm(raw)
        torch.testing.assert_close(result[:, 480:], raw[:, 480:])

    def test_preview_preserves_policy_depth_and_fixed_grayscale(self):
        images = torch.tensor([[[0., .5, 1., float('nan')]]])
        original = images.clone()
        rgba = depth.depth_preview_rgba(images)
        self.assertEqual(rgba.shape, (1, 1, 4, 4))
        self.assertEqual(rgba.dtype, torch.uint8)
        self.assertEqual(rgba[0, 0, :, 0].tolist(), [255, 128, 0, 0])
        self.assertTrue((rgba[..., 3] == 255).all())
        torch.testing.assert_close(images, original, equal_nan=True)

    def test_preview_enum_and_one_environment_from_each_group(self):
        # Strict UI doubles catch the original wrong-enum crash without claiming
        # to exercise Kit's native renderer on this CPU-only machine.
        expected_policy = object()
        widgets = []

        class Layout:
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass

        class Window:
            def __init__(self, *args, **kwargs):
                self.frame = Layout(); self.visible = True; self.destroyed = False
            def destroy(self): self.destroyed = True

        class Provider:
            def set_bytes_data(self, pixels, size): self.pixels = pixels; self.size = size

        def image_widget(provider, **kwargs):
            self.assertIs(kwargs['fill_policy'], expected_policy)
            widgets.append(provider)

        ui = types.ModuleType('omni.ui')
        ui.Window = Window; ui.VStack = ui.HStack = ui.Label = Layout
        ui.ByteImageProvider = Provider; ui.ImageWithProvider = image_widget
        ui.IwpFillPolicy = types.SimpleNamespace(IWP_PRESERVE_ASPECT_FIT=expected_policy)
        ui.FillPolicy = types.SimpleNamespace(PRESERVE_ASPECT_FIT=object())
        omni = types.ModuleType('omni'); omni.ui = ui
        package = types.ModuleType('_depth_preview_cpu'); package.__path__ = [str(PATH)]
        task_spec = importlib.util.spec_from_file_location('preview_masks', PATH/'masked_transition_utils.py')
        masks = importlib.util.module_from_spec(task_spec); task_spec.loader.exec_module(masks)
        tree = ast.parse((PATH/'unified_depth_dagger_cfg.py').read_text(encoding='utf8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'G1UnifiedDepthDaggerEnv')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_update_depth_preview')
        namespace = {'__package__': '_depth_preview_cpu', 'task': masks}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<preview-method>', 'exec'), namespace)
        with patch.dict(sys.modules, {'omni': omni, 'omni.ui': ui, '_depth_preview_cpu': package,
                        '_depth_preview_cpu.depth_distillation_utils': depth}):
            for count, fraction, expected_ids in ((2,.3,[0,1]), (8,.3,[0,2]), (8,.9,[0,7])):
                cfg = types.SimpleNamespace(show_depth_camera=True, depth_preview_max_envs=2,
                    loco_env_fraction=fraction, depth_near_m=.3, depth_far_m=3., depth_update_period_s=.04)
                env = types.SimpleNamespace(cfg=cfg, num_envs=count, sim=types.SimpleNamespace(has_gui=lambda:True),
                    common_step_counter=1, max_episode_length=1000, step_dt=.02)
                images = torch.zeros(count,32,48); images[expected_ids[1]] = 1.
                namespace['_update_depth_preview'](env, images)
                preview = env._depth_preview
                self.assertEqual(preview.env_ids, expected_ids)
                self.assertEqual(len(preview.providers), 2)
                self.assertEqual(preview.providers[0].size, [48,32])
                self.assertEqual(preview.providers[0].pixels[:4], [255]*4)
                self.assertEqual(preview.providers[1].pixels[:4], [0,0,0,255])
                window = preview.window; preview.close()
                self.assertTrue(window.destroyed)
        self.assertEqual(len(widgets),6)

    def test_real_cnn_dagger_rollin_labels_training_and_student_rollout(self):
        self._check_cnn_dagger(480)

    def test_hist5_teacher_with_single_frame_student(self):
        self._check_cnn_dagger(96)

    def _check_cnn_dagger(self, proprio_dim):
        torch.manual_seed(42)
        student_dim = proprio_dim + 6144
        fmt = {"policy": {"proprio": (proprio_dim,), "depth_image": (4, 32, 48)}, "critic": {"proprio": (proprio_dim,)},
               "teacher_route": {"route": (1,)}, "teacher_valid_mask": {"valid": (1,)},
               "teacher_height": {"height": (3115,)}}
        encoder = {"depth": dict(class_name="Conv2dHeadModel", component_names=["depth_image"],
                    takeout_input_components=True, channels=[16, 32, 64], kernel_sizes=[3]*3,
                    strides=[2]*3, paddings=[1]*3, hidden_sizes=[], nonlinearity="ELU", output_size=64)}
        teacher_cfg = dict(class_name="ActorCritic", actor_hidden_dims=[32, 16], critic_hidden_dims=[32, 16],
                           activation="elu", init_noise_std=.1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp); (folder / "params").mkdir()
            teacher = modules.build_actor_critic("ActorCritic", {k:v for k,v in teacher_cfg.items() if k!='class_name'},
                {"policy": {"height": (3115,)}, "critic": {"state": (667,)}}, 29, 1)
            norm = modules.EmpiricalNormalization(3115)
            norm(torch.randn(8, 3115)); norm.eval()
            torch.save({"model_state_dict": teacher.state_dict(), "policy_normalizer_state_dict": norm.state_dict()}, folder/'model_1.pt')
            (folder/'params/agent.yaml').write_text(yaml.safe_dump(dict(policy=teacher_cfg, algorithm={"class_name":"PPO"},
                normalizers={"policy": {"class_name": "EmpiricalNormalization"}})), encoding='utf8')
            student = modules.build_actor_critic("EncoderActorCritic", dict(encoder_configs=encoder,
                actor_hidden_dims=[64, 32], critic_hidden_dims=[32], activation="elu", init_noise_std=.05), fmt, 29, 1)
            algo = HeterogeneousMultiExpertDagger(student,
                teachers=[dict(name="unified", route_id=0, checkpoint=str(folder/'model_1.pt'),
                    obs_group="teacher_height", expected_obs_dim=3115, expected_action_dim=29,
                    expected_algorithm_class="PPO", require_normalizer=True)],
                student_obs_dim=student_dim, student_obs_schema=[("proprio",proprio_dim),("depth_image",6144)],
                rollout_mode="teacher_rollin", teacher_rollin_decay_iterations=2,
                num_learning_epochs=2, num_mini_batches=1, learning_rate=.003)
            algo.teacher_adapters[0].configure_action_order([f"joint_{i}" for i in range(29)])
            algo.init_storage(8, 2, fmt, 29)
            obs = torch.rand(8, student_dim); critic = torch.zeros(8,proprio_dim); raw_teacher = torch.randn(8,3115)
            pack = dict(teacher_route=torch.zeros(8,1), teacher_valid_mask=torch.ones(8,1), teacher_height=raw_teacher)
            with torch.no_grad(): labels = teacher.act_inference(norm(raw_teacher))
            before = (student.act_inference(obs)-labels).square().mean().item()
            encoder_before = next(student.encoders.parameters()).detach().clone()
            for iteration in range(10):
                for _ in range(2):
                    with torch.no_grad():
                        executed = algo.act_with_obs_pack(obs, critic, pack)
                        if iteration == 0: torch.testing.assert_close(executed, labels)
                        if iteration >= 2: torch.testing.assert_close(executed, student.act_inference(obs))
                        algo.process_env_step(torch.zeros(8,1), torch.zeros(8), {"observations":{},"step":{}}, obs,critic)
                losses, stats = algo.update(iteration)
                self.assertTrue(torch.isfinite(losses['distillation_loss']))
            after = (student.act_inference(obs)-labels).square().mean().item()
            self.assertLess(after, before)
            self.assertFalse(torch.equal(encoder_before, next(student.encoders.parameters())))
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in algo.teacher_adapters[0].actor.parameters()))
            # A student checkpoint reconstructs without loading its teacher.
            state = student.state_dict()
            restored = modules.build_actor_critic("EncoderActorCritic", dict(encoder_configs=encoder,
                actor_hidden_dims=[64,32],critic_hidden_dims=[32],activation="elu",init_noise_std=.05),fmt,29,1)
            restored.load_state_dict(state, strict=True)
            torch.testing.assert_close(restored.act_inference(obs), student.act_inference(obs))
            spec = TeacherSpec.from_config(dict(name="unified", route_id=0, checkpoint=str(folder/'model_1.pt'),
                obs_group="teacher_height", expected_obs_dim=3115, expected_action_dim=29,
                expected_algorithm_class="PPO", require_normalizer=True))
            torch.save({"model_state_dict": teacher.state_dict()}, folder/'model_1.pt')
            with self.assertRaisesRegex(ValueError, "normalizer"):
                TeacherAdapter(spec, "cpu")
            agent = yaml.safe_load((folder/'params/agent.yaml').read_text(encoding='utf8'))
            agent['algorithm']['class_name'] = 'HeterogeneousMultiExpertDagger'
            (folder/'params/agent.yaml').write_text(yaml.safe_dump(agent), encoding='utf8')
            with self.assertRaisesRegex(ValueError, "PPO"):
                TeacherAdapter(spec, "cpu")


if __name__ == '__main__':
    unittest.main()
