"""Stage 5A pre-gym binding, runner lifecycle and standalone CPU deployment."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_stage5a_ppo import MANIFEST, OnPolicyRunner, run, source_weights
from instinct_rl.algorithms import ComposableDepthStage5APPO
from instinct_rl.composable_parkour.depth_stage4a import DEPTH_DIM, load_student
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.joint_gait import GaitCfg
from instinct_rl.composable_parkour.stage5a_checkpoint import ROOT, configure_stage5a
from instinct_rl.composable_parkour.transition_sampling import TransitionSettings
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings


def settings(visual=None):
    env = NS(group_fractions=(.40, .30, .30), transition=TransitionSettings(fixed_levels=(2, 2)),
             v3=V33C2Settings(), gait=GaitCfg(), depth_camera=NS(),
             scene=NS(motion_reference=NS(motion_buffers={"mirror": NS()})))
    algo = NS(fusion_manifest=str(MANIFEST), learning_rate=1.e-5,
              **dict.fromkeys(ComposableDepthStage5APPO.switches))
    agent = NS(init_checkpoint=visual, amp_source_checkpoint=None, algorithm=algo)
    return env, agent


class Stage5AEntry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            self.visual, self.amp = source_weights(self.folder)

    def test_source_precedence_and_missing_amp(self):
        env, agent = settings(self.visual)
        with self.assertRaisesRegex(FileNotFoundError, "--amp_source_checkpoint"):
            configure_stage5a(env, agent, amp_source=self.folder / "missing.pt")
        with self.assertRaisesRegex(ValueError, "V3.3-C.2"):
            configure_stage5a(env, agent, amp_source=self.visual)
        with self.assertRaisesRegex(ValueError, "resume"):
            configure_stage5a(env, agent, resume=self.visual)

    def test_resume_and_export_online_actor(self):
        env, agent = settings(self.visual)
        # Checksum binding does not parse the IK bank. Stand in for an external asset on a fresh checkout.
        cache = self.folder / "bank.npz"
        cache.write_bytes(b"test cache identity")
        env.v3.reference.ik_path = str(cache)
        with patch.dict(os.environ, G1_FUSION_MANIFEST=str(MANIFEST)):
            configure_stage5a(env, agent)
        self.assertEqual(Path(agent.amp_source_checkpoint), self.amp)
        self.assertEqual(env.stage5a_iteration, 0)
        self.assertTrue(env.fusion_loco_rewards_enabled)
        self.assertIn("track_lin_vel_xy_exp", env.fusion_rewards)
        self.assertEqual(env.depth_camera.fx, 442.)
        self.assertEqual(env.depth_taps, (12, 6, 2, 0))
        self.assertEqual(env.scene.motion_reference.motion_buffers["mirror"].group_fractions, env.group_fractions)
        with contextlib.redirect_stdout(io.StringIO()), patch("torch.cuda.mem_get_info", return_value=(0, 0)), \
                patch.dict(OnPolicyRunner.learn.__globals__, store_code_state=Mock()):
            runner = run(self.folder, agent.amp_source_checkpoint, critic_warmup_iterations=1)
            runner.env.joint_config = environment_options(env)
            completed = []
            runner.env.set_stage5a_iteration = completed.append
            runner.initialize_from_student(self.visual)
            runner.learn(2)
            self.assertEqual(completed, [0, 1])
            self.visual.unlink()
            self.amp.unlink()
            model = self.folder / "model_2.pt"
            restored, opts = settings()
            relocated = cache.rename(self.folder / "relocated.npz")
            restored.v3.reference.ik_path = str(relocated)
            configure_stage5a(restored, opts, resume=model, overrides=[f"env.v3.reference.ik_path={relocated}"])
            self.assertEqual(restored.stage5a_iteration, 2)
            self.assertEqual(restored.v3.reference.ik_sha256, env.v3.reference.ik_sha256)
            self.assertEqual(opts.algorithm.critic_warmup_iterations, 1)
            self.assertIsNone(opts.amp_source_checkpoint)
            resumed = run(self.folder)
            resumed.env.set_stage5a_iteration = completed.append
            resumed.load(model)
            resumed.learn(1)
            self.assertEqual(completed, [0, 1, 2])

        model = self.folder / "model_3.pt"
        raw = torch.rand(5, DEPTH_DIM, generator=torch.Generator().manual_seed(42))
        expected = resumed.get_inference_policy()(raw).detach()
        frozen = resumed.alg.reference_policy(raw)
        self.assertGreater((expected - frozen).abs().max().item(), 1.e-5)
        online, _ = load_student(model)
        torch.testing.assert_close(online(raw), expected)
        if importlib.util.find_spec("onnx") is None:
            self.skipTest("ONNX is required for the final export comparison")
        from onnx.reference import ReferenceEvaluator

        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/instinct_rl/play.py"),
                        "--task", "Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-Play-v0",
                        "--load_run", str(self.folder), "--exportonnx"], check=True)
        target = self.folder / "exported/model_3.onnx"
        meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["depth_taps"], [12, 6, 2, 0])
        exported = ReferenceEvaluator(target.read_bytes())
        actual = torch.from_numpy(exported.run(["actions"], {"obs": raw.numpy()})[0])
        torch.testing.assert_close(actual, expected, rtol=1.e-4, atol=1.e-5)
        print("Stage 5A runner vs ONNX max abs error", (expected - actual).abs().max().item())


if __name__ == "__main__":
    unittest.main()
