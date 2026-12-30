"""CPU checks with native actor, encoder, optimizer and checkpoint keys. No simulator required."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))
from instinct_rl import modules
from instinct_rl.algorithms import ComposableDepthDagger
from instinct_rl.composable_parkour.depth_stage4a import (
    DEPTH_DIM, DEPTH_SCHEMA, DEPTH_SHAPE, FrozenC2, apply_camera_settings, export_student, load_student,
)
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from scripts.sim2sim.policy import load_height_policy


def schema(terms):
    return {key: (width,) for key, width in terms}


class Stage4ADaggerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.teacher_path = self.folder / "model_3000.pt"
        self.fmt = dict(policy=dict(schema(DEPTH_SCHEMA), depth_image=DEPTH_SHAPE),
                        teacher=schema(STUDENT_SCHEMA))
        self.camera = dict(depth_taps=[12, 6, 2, 0], depth_camera=dict(fx=442., play_delay_s=.02),
                           depth_noise_std_m=.01, depth_dropout_prob=.01, depth_update_period_s=1/30,
                           depth_near_m=.3, depth_far_m=3.)
        with contextlib.redirect_stdout(io.StringIO()):
            teacher = modules.build_actor_critic("ActorCritic", dict(actor_hidden_dims=[256, 128, 128],
                                                critic_hidden_dims=[16]), {"policy": self.fmt["teacher"]}, 29, 1)
        norm = modules.EmpiricalNormalization(995)
        norm(torch.randn(8, 995))
        torch.save(dict(iter=3000, stage3_v33c2_version=1, student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA,
                        model_state_dict=teacher.state_dict(), policy_normalizer_state_dict=norm.state_dict(),
                        fusion_teacher={"unused": 42}, optimizer_state_dict={"unused": 42}), self.teacher_path)
        self.raw = torch.rand(8, DEPTH_DIM)
        self.pack = {"teacher": torch.cat((torch.randn(8, 527), self.raw[:, :468]), dim=-1)}
        self.spec = dict(name="c2", route_id=0, checkpoint=str(self.teacher_path), obs_group="teacher",
                         expected_obs_dim=995, expected_action_dim=29, require_normalizer=True)

    def build(self):
        encoder = dict(depth=dict(class_name="Conv2dHeadModel", component_names=["depth_image"],
                                  takeout_input_components=True, channels=[16, 32, 64], kernel_sizes=[3]*3,
                                  strides=[2]*3, paddings=[1]*3, hidden_sizes=[], nonlinearity="ELU", output_size=64))
        with contextlib.redirect_stdout(io.StringIO()):
            model = modules.build_actor_critic("EncoderActorCritic", dict(encoder_configs=encoder,
                actor_hidden_dims=[256, 128, 128], critic_hidden_dims=[128, 128], init_noise_std=.05), self.fmt, 29, 1)
            alg = ComposableDepthDagger(model, teachers=[self.spec], student_obs_dim=6612,
                student_obs_schema=DEPTH_SCHEMA, camera_metadata=self.camera, rollout_mode="teacher_rollin",
                teacher_rollin_decay_iterations=2000, learning_rate=3e-4, num_learning_epochs=1, num_mini_batches=2)
        norm = modules.EmpiricalNormalizationWithPassthrough(6612, [(468, 6612)])
        alg.configure_policy_normalizer(norm, self.fmt)
        alg.init_storage(8, 2, self.fmt, 29)
        return alg, norm

    def test_frozen_batch_agrees_with_c2_player(self):
        teacher = FrozenC2(SimpleNamespace(**self.spec), "cpu")
        player = load_height_policy(self.teacher_path)
        raw = self.pack["teacher"]
        expected = torch.stack([torch.from_numpy(player(row.numpy())) for row in raw])
        torch.testing.assert_close(teacher.act(raw), expected)
        self.assertFalse(teacher.normalizer.training)
        self.assertFalse(any(p.requires_grad for p in teacher.actor.parameters()))
        self.assertEqual(teacher.normalizer.count.item(), 8)

    def test_collection_loss_rollin_and_resume(self):
        alg, norm = self.build()
        self.assertEqual(alg.actor_critic.actor[0].in_features, 532)
        before = next(alg.actor_critic.encoders.parameters()).detach().clone()
        labels = alg.teacher_adapters[0].act(self.pack["teacher"])
        group = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
        done = torch.arange(8) == 5
        rows = dict(group=group, phase=torch.tensor([0, 0, 0, 1, 2, 3, 1, 2]), requires_cross=group > 0,
                    fall=~done, recovered=done, success=done, age_ms=group * 0 + 32., distinct_frames=group * 0 + 4.)
        with torch.inference_mode():
            for _ in range(2):
                obs = norm(self.raw)
                torch.testing.assert_close(obs[:, 468:], self.raw[:, 468:])
                action = alg.act_with_obs_pack(obs, None, self.pack)
                torch.testing.assert_close(action, labels)
                alg.process_env_step(torch.zeros(8, 1), done.long(), {"observations": {}, "stage4a": rows}, obs, None)
                alg.prepare_observation_pack(dict(self.pack, policy=self.raw))
        self.assertTrue(alg._checked_shared_inputs)
        self.assertEqual(tuple(alg.storage.observations.shape), (2, 8, 6612))
        batch = next(alg.storage.mini_batch_generator(1, 1))
        expected = (alg.actor_critic.act_inference(batch.obs) - batch.action_labels).square().mean()
        torch.testing.assert_close(alg.compute_losses(batch)[0]["distillation_loss"], expected)
        losses, stats = alg.update(0)
        self.assertTrue(torch.isfinite(losses["distillation_loss"]))
        self.assertFalse(torch.equal(before, next(alg.actor_critic.encoders.parameters())))
        self.assertEqual(stats["Distill/up/training_success_rate"].item(), 1)
        self.assertEqual(stats["Distill/down/core_samples"].item(), 2)
        self.assertEqual(stats["Distill/rollin_rate"].item(), 1)
        self.assertEqual(stats["Distill/depth_age_ms"].item(), 32.)
        saved = dict(alg.state_dict(), iter=1000, policy_normalizer_state_dict=norm.state_dict())
        resumed, rms = self.build()
        resumed.load_state_dict(saved)
        rms.load_state_dict(saved["policy_normalizer_state_dict"])
        self.assertEqual(resumed._teacher_rollin_prob(), .5)
        self.assertTrue(resumed.optimizer.state)
        resumed.current_learning_iteration = 2000
        with torch.inference_mode():
            obs = rms.eval()(self.raw)
            action = resumed.act_with_obs_pack(obs, None, self.pack)
            torch.testing.assert_close(action, alg.actor_critic.act_inference(obs))
            torch.testing.assert_close(resumed.transition.action_labels, labels)
            self.assertFalse(resumed.transition.teacher_rollin.any())

    def test_export_is_standalone_and_matches_runner(self):
        alg, norm = self.build()
        norm(self.raw)
        expected = alg.actor_critic.act_inference(norm.eval()(self.raw))
        state = dict(alg.state_dict(), policy_normalizer_state_dict=norm.state_dict())
        path, jit = self.folder / "student.pt", self.folder / "学生.jit"
        torch.save(state, path)
        self.teacher_path.unlink()
        self.assertLess(export_student(path, jit), 1e-5)
        for file in (path, jit):
            actor, metadata = load_student(file)
            cfg = SimpleNamespace(depth_camera=SimpleNamespace())
            apply_camera_settings(cfg, metadata)
            self.assertEqual(cfg.depth_taps, (12, 6, 2, 0))
            self.assertEqual(cfg.depth_camera.fx, 442.)
            torch.testing.assert_close(actor(self.raw), expected)

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "ONNX is required for export")
    def test_play_exports_onnx_without_sim_or_teacher(self):
        from onnx.reference import ReferenceEvaluator

        alg, norm = self.build()
        norm(self.raw)
        expected = alg.actor_critic.act_inference(norm.eval()(self.raw))
        checkpoint = self.folder / "model_7000.pt"
        torch.save(dict(alg.state_dict(), policy_normalizer_state_dict=norm.state_dict()), checkpoint)
        self.teacher_path.unlink()
        subprocess.run([
            sys.executable, str(ROOT / "scripts/instinct_rl/play.py"),
            "--task", "Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-Play-v0",
            "--checkpoint", str(checkpoint), "--exportonnx", "--headless",
        ], check=True)
        out = self.folder / "exported/model_7000.onnx"
        meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["depth_shape"], list(DEPTH_SHAPE))
        session = ReferenceEvaluator(out.read_bytes())
        for n in (1, 8):
            actions = session.run(["actions"], {"obs": self.raw[:n].numpy()})[0]
            torch.testing.assert_close(torch.from_numpy(actions), expected[:n], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
