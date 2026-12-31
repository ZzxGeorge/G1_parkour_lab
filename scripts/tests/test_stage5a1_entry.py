"""Stage 5A.1 registration and deterministic visual deployment without a simulator."""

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
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_stage5a_ppo import DEPTH_DIM, OnPolicyRunner, run, source_weights
from scripts.tests.test_stage5a_sensors import G1
from scripts.sim2sim import play_stage5a1, play_stage5a2
from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT, EXPERIMENT_5A1, ROOT


class Stage5A1Entry(unittest.TestCase):
    def test_registration_and_mujoco_menu(self):
        entries = {}
        gym = SimpleNamespace(register=lambda id, **spec: entries.update({id: spec}))
        package = importlib.util.spec_from_file_location("g1_stage5a1_tests", G1 / "__init__.py")
        module = importlib.util.module_from_spec(package)
        module.agents = SimpleNamespace(__name__="agents")
        with patch.dict(sys.modules, {"gymnasium": gym, package.name: module}):
            package.loader.exec_module(module)
        for version in ("Stage5A", "Stage5A1"):
            task = f"Instinct-Composable-{version}-Depth-PPO-6612D-G1"
            train, play = entries[task + "-v0"], entries[task + "-Play-v0"]
            self.assertTrue(train["entry_point"].endswith(":ComposableDepthStage5AEnv"))
            self.assertTrue(play["entry_point"].endswith(":ComposableDepthStage4AEnv"))
            self.assertTrue(train["kwargs"]["env_cfg_entry_point"].endswith(f":ComposableDepth{version}EnvCfg"))
            self.assertTrue(play["kwargs"]["instinct_rl_cfg_entry_point"].endswith(f":{version}PlayRunnerCfg"))
        with patch.object(play_stage5a1, "run_depth_player") as player:
            play_stage5a1.main()
        self.assertEqual(player.call_args.kwargs["experiment"], EXPERIMENT_5A1)
        self.assertNotEqual(EXPERIMENT, EXPERIMENT_5A1)

    def test_stage5a2_uses_separate_menu_and_shared_policy_loader(self):
        from scripts.sim2sim import play_depth_6612

        with patch.object(play_depth_6612, "run_player") as player:
            play_stage5a2.main()
        kwargs = player.call_args.kwargs
        self.assertEqual(kwargs["experiments"], ("g1_composable_stage5a2_depth_ppo_6612d",))
        self.assertIs(kwargs["policy_loader"], play_depth_6612.load_policy)

    def test_play_export_and_sim2sim_use_online_actor(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(OnPolicyRunner.learn.__globals__, store_code_state=Mock()))
            stack.enter_context(patch("torch.cuda.mem_get_info", return_value=(0, 0)))
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            torch.manual_seed(51)
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            folder = root / "logs/instinct_rl" / EXPERIMENT_5A1 / "test_run"
            folder.mkdir(parents=True)
            source, amp = source_weights(root)
            runner = run(folder, amp, class_name="ComposableDepthStage5A1PPO", critic_warmup_iterations=0)
            runner.initialize_from_student(source)
            runner.learn(1)
            raw = torch.rand(3, DEPTH_DIM)
            expected = runner.get_inference_policy()(raw).detach()
            self.assertFalse(torch.allclose(expected, runner.alg.reference_policy(raw)))

            # Exercise the shared CPU loader only. No simulation or GL context is created.
            with patch.dict(sys.modules, {"mujoco": Mock()}):
                from scripts.sim2sim.play_depth_6612 import load_policy
                actor = load_policy(folder / "model_1.pt")
                torch.testing.assert_close(torch.from_numpy(actor(raw[0].numpy())), expected[0])
            if importlib.util.find_spec("onnx") is None:
                self.skipTest("ONNX required for the final export comparison")
            from onnx.reference import ReferenceEvaluator

            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/instinct_rl/play.py"),
                            "--task", "Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-Play-v0",
                            "--load_run", folder.name, "--exportonnx"], cwd=root, check=True)
            target = folder / "exported/model_1.onnx"
            meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(meta["depth_taps"], [12, 6, 2, 0])
            actual = ReferenceEvaluator(target.read_bytes()).run(["actions"], {"obs": raw.numpy()})[0]
            torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1.e-4, atol=1.e-5)
            print("Stage 5A.1 runner vs ONNX max abs error", (expected - torch.from_numpy(actual)).abs().max().item(),
                  file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
