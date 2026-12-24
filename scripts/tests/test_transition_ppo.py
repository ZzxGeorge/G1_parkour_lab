"""Stage 3A runner checks with a standalone, native-width Stage 2 snapshot."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.modules import ActorCritic, EmpiricalNormalization
from scripts.sim2sim.policy import load_height_policy

with patch.dict(sys.modules, {"tensorboardX": SimpleNamespace(SummaryWriter=None),
                              "instinct_rl.utils.ckpt_manipulator": SimpleNamespace()}):
    from instinct_rl.runners.on_policy_runner import OnPolicyRunner


class Scene:
    """Synthetic transitions, including a later window with degraded flat tracking."""

    num_actions, num_rewards, num_envs = 29, 1, 8

    def __init__(self):
        self.unwrapped = self.transition = self
        self.windows = 0

    def get_obs_format(self):
        return dict(policy={name: (width,) for name, width in STUDENT_SCHEMA},
                    critic={"privileged": (73,)}, action_keep={"weights": (2,)})

    def get_observations(self):
        raw = torch.randn(self.num_envs, STUDENT_DIM)
        weights = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]] * 2)
        return raw, {"observations": dict(policy=raw, critic=torch.randn(self.num_envs, 73), action_keep=weights)}

    reset = get_observations

    def step(self, action):
        obs, info = self.get_observations()
        return obs, torch.rand(self.num_envs, 1), torch.zeros(self.num_envs), info

    def set_warmup(self, active):
        self.warmup = active

    def metrics(self):
        if not self.warmup:
            self.windows += 1
        return {"Transition/up/level": torch.tensor(self.windows)}

    def selection(self):
        return (.61, .41, .22) if self.windows == 1 else (.82, .75, .38)

    def state_dict(self):
        return {"windows": self.windows}

    def load_state_dict(self, state):
        self.windows = state["windows"]


def runner(directory):
    config = dict(
        num_steps_per_env=4, save_interval=2, student_obs_schema=list(STUDENT_SCHEMA),
        frozen_normalizers=["policy"],
        policy=dict(class_name="ActorCritic", actor_hidden_dims=[256, 128, 128],
                    critic_hidden_dims=[256, 128, 128], activation="elu", init_noise_std=.10),
        normalizers={key: {"class_name": "EmpiricalNormalization"} for key in ("policy", "critic")},
        algorithm=dict(class_name="ComposableTransitionPPO", critic_warmup_iterations=2,
                       action_keep_coef=1., action_keep_late_weight=.25, learning_rate=3.e-5,
                       schedule="fixed", num_mini_batches=2, clip_min_std=.03),
    )
    result = OnPolicyRunner(Scene(), config, log_dir=str(directory))
    result.writer = Mock()
    return result


class TransitionPpoTests(unittest.TestCase):
    def test_student_warmup_selection_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(OnPolicyRunner.learn.__globals__, {"store_code_state": Mock()}), \
                patch("torch.cuda.mem_get_info", return_value=(0, 0)), torch.random.fork_rng(devices=[]):
            torch.manual_seed(60)
            directory = Path(tmp)
            source = directory / "model_3000.pt"
            policy = ActorCritic({"policy": Scene().get_obs_format()["policy"]}, 29,
                                 actor_hidden_dims=[256, 128, 128], init_noise_std=.8)
            rms = EmpiricalNormalization(STUDENT_DIM)
            rms(torch.randn(40, STUDENT_DIM) * 1.7 + .5)
            rms.eval()
            torch.save(dict(stage2_version=1, student_obs_dim=STUDENT_DIM, student_obs_schema=STUDENT_SCHEMA,
                            policy_normalizer_state_dict=rms.state_dict(), model_state_dict=policy.state_dict()), source)
            run = runner(directory)
            critic = run.alg.actor_critic.critic[0].weight.detach().clone()
            run.initialize_from_student(source)
            raw = torch.randn(4, STUDENT_DIM)
            expected = policy.act_inference(rms(raw))
            torch.testing.assert_close(run.get_inference_policy()(raw), expected)
            torch.testing.assert_close(run.alg.actor_critic.critic[0].weight, critic)
            self.assertFalse(run.alg.optimizer.state)
            run.learn(1)
            self.assertTrue(run.env.warmup)
            self.assertEqual(run.env.windows, 0)
            storage = run.alg.storage
            self.assertFalse(torch.equal(storage.actions, storage.mu))
            torch.testing.assert_close(storage.sigma, torch.full_like(storage.sigma, .10))
            logs = {c.args[0]: c.args[1] for c in run.writer.add_scalar.call_args_list}
            expected_ev = 1. - (storage.returns - storage.values).var() / storage.returns.var()
            self.assertAlmostEqual(logs["Critic/explained_variance"], expected_ev.item(), places=5)
            self.assertEqual(logs["Critic/value_loss"], logs["Loss/value_loss"])
            self.assertFalse(torch.equal(run.alg.actor_critic.critic[0].weight, critic))
            torch.testing.assert_close(run.alg.actor_critic.std, torch.full((29,), .10))
            torch.testing.assert_close(run.get_inference_policy()(raw), expected)

            resumed = runner(directory)
            resumed.load(directory / "model_1.pt")
            self.assertEqual(resumed.alg.critic_warmup_completed, 1)
            self.assertTrue(resumed.alg.optimizer.state)
            resumed.learn(2)
            self.assertEqual(resumed.env.windows, 1)
            self.assertFalse(resumed.env.warmup)
            self.assertEqual(resumed.alg.learning_rate, 3.e-5)
            self.assertTrue((directory / "model_2.pt").is_file())
            best = torch.load(directory / "best_natural.pt", weights_only=True)
            self.assertEqual((best["iter"], best["stage3a_version"]), (2, 1))
            self.assertEqual(best["transition_selection"]["best_min"], .41)
            self.assertTrue(all(torch.equal(v, best["model_state_dict"]["actor." + k])
                                for k, v in policy.actor.state_dict().items()))
            torch.testing.assert_close(resumed.normalizers["policy"].state_dict(), rms.state_dict())
            self.assertTrue(resumed.normalizers["critic"].count > 0)
            self.assertFalse(torch.equal(resumed.get_inference_policy()(raw), expected))
            tags = {c.args[0] for c in resumed.writer.add_scalar.call_args_list}
            for tag in ("Critic/explained_variance", "Critic/value_loss"):
                self.assertEqual([c.args[2] for c in resumed.writer.add_scalar.call_args_list
                                  if c.args[0] == tag], [1, 2])
            self.assertTrue({"Loss/action_keep", "Transition/keep/walk_loss", "Transition/keep/ref_loss",
                             "Transition/up/level", "Transition/selection/improved"} <= tags)

            final = runner(directory)
            final.load(directory / "model_3.pt")
            self.assertEqual(final.env.windows, 1)
            self.assertFalse(final.env.warmup)
            anchor = final.alg.reference_policy.act_inference(final.alg.reference_normalizer(raw))
            torch.testing.assert_close(anchor, expected)
            torch.testing.assert_close(final.get_inference_policy()(raw), resumed.get_inference_policy()(raw))
            playback = load_height_policy(directory / "model_3.pt")
            torch.testing.assert_close(torch.from_numpy(playback(raw[0].numpy())), final.get_inference_policy()(raw)[0])
            final.learn(1)
            self.assertFalse(final.alg.save_best_natural)
            self.assertEqual(final.alg.best_min, .41)
            with self.assertRaisesRegex(ValueError, "Stage 3A"):
                final.load(source)
            with self.assertRaisesRegex(ValueError, "Stage 2"):
                final.initialize_from_student(directory / "model_3.pt")


if __name__ == "__main__":
    unittest.main()
