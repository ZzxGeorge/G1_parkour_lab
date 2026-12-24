"""Compare the MuJoCo policy loader with real Runner snapshots on CPU."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.tests.test_amp_fusion_learner import FusionFixture, fusion_config
from scripts.tests.test_omni_loco_amp import CommandFixture, OnPolicyRunner, config, rollout
from scripts.sim2sim.policy import load_height_policy, load_policy
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.modules import ActorCritic, EmpiricalNormalization


class HeightStudentPolicyTests(unittest.TestCase):
    def test_student_matches_frozen_actor_and_normalizer(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "model_3000.pt"
            obs_format = {"policy": {name: (size,) for name, size in STUDENT_SCHEMA}}
            actor = ActorCritic(obs_format, 29, actor_hidden_dims=[256, 128, 128],
                                critic_hidden_dims=[256, 128, 128], activation="elu").eval()
            norm = EmpiricalNormalization(STUDENT_DIM)
            norm(torch.randn(32, STUDENT_DIM) * 2. + .4)
            norm.eval()
            state = dict(stage2_version=1, student_obs_dim=STUDENT_DIM, student_obs_schema=STUDENT_SCHEMA,
                         model_state_dict=actor.state_dict(), policy_normalizer_state_dict=norm.state_dict())
            torch.save(state, path)
            policy = load_height_policy(path)
            raw = torch.randn(1, STUDENT_DIM)
            with torch.inference_mode():
                expected = actor.act_inference(norm(raw))[0].numpy()
            action = policy(raw[0].numpy())
            np.testing.assert_allclose(action, expected, atol=1.e-6, rtol=1.e-5)
            np.testing.assert_array_equal(action, policy(raw[0].numpy()))
            with self.assertRaises(ValueError):
                load_policy(path)
            with self.assertRaises(ValueError):
                policy(np.zeros(368))

            # Same layer shapes but a different term order must be rejected.
            bad_schema = list(STUDENT_SCHEMA)
            bad_schema[2], bad_schema[3] = bad_schema[3], bad_schema[2]
            torch.save(dict(state, student_obs_schema=bad_schema), path)
            with self.assertRaisesRegex(ValueError, "995D"):
                load_height_policy(path)
            del state["policy_normalizer_state_dict"]
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "policy_normalizer"):
                load_height_policy(path)


class Sim2SimPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.runner = OnPolicyRunner(FusionFixture(), fusion_config(steps=6))
            rollout(cls.runner)
            cls.runner.alg.update(0)
            cls.fusion = cls.root / "model_1.pt"
            cls.runner.save(cls.fusion)

    def _compare(self, path, runner):
        policy = load_policy(path)
        play = runner.get_inference_policy()
        rng = np.random.default_rng(42)
        for raw in (np.zeros(368), rng.normal(size=368), rng.normal(size=368)[::-1]):
            with torch.inference_mode():
                expected = play(torch.tensor(raw.copy(), dtype=torch.float32)[None])[0].numpy()
            actual = policy(raw)
            self.assertEqual(actual.shape, (29,))
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=1.e-5)
            np.testing.assert_array_equal(actual, policy(raw))

    def test_fusion_matches_play_without_training_directory(self):
        self._compare(self.fusion, self.runner)
        with self.assertRaisesRegex(ValueError, "995D"):
            load_height_policy(self.fusion)

    def test_walkandrun_and_mixed_match_play(self):
        for name in ("walkandrun", "mixed"):
            with self.subTest(dataset=name), contextlib.redirect_stdout(io.StringIO()):
                cfg = config(steps=6)
                cfg["algorithm"]["amp_dataset"] = name
                runner = OnPolicyRunner(CommandFixture(), cfg)
                rollout(runner)
                runner.alg.update(0)
                path = self.root / f"{name}.pt"
                runner.save(path)
                self._compare(path, runner)

    def test_reject_wrong_contract_and_invalid_weights(self):
        state = torch.load(self.fusion, map_location="cpu", weights_only=True)
        base = {k: state[k] for k in ("fusion_method", "fusion_contract", "model_state_dict",
                                      "policy_normalizer_state_dict")}
        path = self.root / "invalid.pt"
        for field, corrupt in (
            ("other task", lambda s: s.pop("fusion_method")),
            ("scale", lambda s: s["fusion_contract"].update(action="default+0.25*action")),
            ("joints", lambda s: s["fusion_contract"]["joints"].reverse()),
            ("observations", lambda s: s["fusion_contract"].update(policy=())),
            ("dt", lambda s: s["fusion_contract"].update(dt=.01)),
            ("activation", lambda s: s["fusion_contract"]["network"].update(activation="relu")),
            ("width", lambda s: s["model_state_dict"].update({"actor.0.weight": torch.zeros(256, 623)})),
            ("corrupt actor", lambda s: s["model_state_dict"]["actor.6.bias"].fill_(float("inf"))),
            ("missing RMS", lambda s: s.pop("policy_normalizer_state_dict")),
            ("invalid RMS", lambda s: s["policy_normalizer_state_dict"]["_std"].fill_(-1)),
        ):
            with self.subTest(field=field):
                bad = copy.deepcopy(base)
                corrupt(bad)
                torch.save(bad, path)
                with self.assertRaises(ValueError):
                    load_policy(path)

    def test_reject_invalid_observations(self):
        policy = load_policy(self.fusion)
        for obs in (np.zeros(623), np.zeros((1, 368)), np.full(368, np.nan)):
            with self.assertRaises(ValueError):
                policy(obs)


if __name__ == "__main__":
    unittest.main()
