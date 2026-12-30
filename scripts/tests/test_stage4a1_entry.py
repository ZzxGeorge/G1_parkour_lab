"""Exercise the 4A.1 visual inference interfaces without Isaac Sim or MuJoCo."""

import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.sim2sim import eval_stage4a, play_depth_6612, play_stage4a1
from scripts.tests import test_stage4a_dagger as base
from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT, EXPERIMENT_4A1


class Stage4A1Entry(unittest.TestCase):
    def test_registration_and_menu(self):
        entries = {}
        gym = SimpleNamespace(register=lambda id, **spec: entries.update({id: spec}))
        g1 = base.ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
        spec = importlib.util.spec_from_file_location("g1_stage4a1_tests", g1 / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        module.agents = SimpleNamespace(__name__="agents")
        with patch.dict(sys.modules, {"gymnasium": gym, spec.name: module}):
            spec.loader.exec_module(module)
        for version in ("Stage4A", "Stage4A1"):
            task = f"Instinct-Composable-{version}-Depth-DAgger-6612D-G1"
            train, play = entries[task + "-v0"], entries[task + "-Play-v0"]
            self.assertTrue(train["entry_point"].endswith(f":ComposableDepth{version}Env"))
            self.assertTrue(play["entry_point"].endswith(":ComposableDepthStage4AEnv"))
            self.assertTrue(play["kwargs"]["env_cfg_entry_point"].endswith(f":ComposableDepth{version}EnvCfg_PLAY"))
            self.assertTrue(train["kwargs"]["instinct_rl_cfg_entry_point"].endswith(f":{version}RunnerCfg"))
        with patch.object(play_stage4a1, "run_depth_player") as player:
            play_stage4a1.main()
        self.assertEqual(player.call_args.kwargs["experiment"], EXPERIMENT_4A1)
        self.assertNotEqual(EXPERIMENT_4A1, EXPERIMENT)

    def test_student_only_sim2sim_evaluation_and_onnx(self):
        # Reuse the production 4A layout with no critic, exploration std or teacher weights.
        base.Stage4ADaggerTest.setUp(self)
        alg, rms = base.Stage4ADaggerTest.build(self)
        rms(self.raw)
        expected = alg.actor_critic.act_inference(rms.eval()(self.raw)).detach()
        folder = self.folder / "logs/instinct_rl" / EXPERIMENT_4A1 / "test_run"
        folder.mkdir(parents=True)
        model = folder / "model_10.pt"
        weights = {k: v for k, v in alg.actor_critic.state_dict().items() if k.startswith(("actor.", "encoders."))}
        torch.save(dict(stage4a1_version=1, stage4a=alg.metadata, model_state_dict=weights,
                        policy_normalizer_state_dict=rms.state_dict()), model)
        self.teacher_path.unlink()
        with patch.dict(sys.modules, {"mujoco": Mock()}):
            self.addCleanup(eval_stage4a._student.cache_clear)
            for policy in (play_depth_6612.load_policy(model), eval_stage4a._student(str(model))):
                actual = torch.from_numpy(policy(self.raw[0].numpy()))
                torch.testing.assert_close(actual, expected[0])

        if importlib.util.find_spec("onnx") is None:
            self.skipTest("ONNX required for the final export comparison")
        from onnx.reference import ReferenceEvaluator

        subprocess.run([sys.executable, "-B", str(base.ROOT / "scripts/instinct_rl/play.py"),
                        "--task", "Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-Play-v0",
                        "--load_run", folder.name, "--exportonnx"], cwd=self.folder, check=True)
        path = folder / "exported/model_10.onnx"
        self.assertEqual(json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["depth_taps"], [12, 6, 2, 0])
        actual = ReferenceEvaluator(path.read_bytes()).run(["actions"], {"obs": self.raw.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1.e-4, atol=1.e-5)


if __name__ == "__main__":
    unittest.main()
