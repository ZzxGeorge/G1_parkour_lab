"""Stage 3 CPU checks using real Fusion expert windows, synthetic weights and a short PPO rollout."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_transition_ppo import (
    ActorCritic, EmpiricalNormalization, OnPolicyRunner, Scene, STUDENT_DIM, STUDENT_SCHEMA, load_height_policy,
    runner as v1_runner,
)
from instinct_rl.amp_features import AMP_POLICY_DIM, AMP_POLICY_TERMS, G1_JOINT_ORDER
from instinct_rl.amp_fusion.features import FEATURE_VERSION
from instinct_rl.amp_fusion.learner import FusionDiscriminator
from instinct_rl.amp_fusion.sampling import DEFAULT_BUCKET_PROBS
from instinct_rl.composable_parkour.joint_learner import (
    WalkingHistory, grouped_advantages, keep_losses, walking_input,
)


MANIFEST = Path(__file__).resolve().parents[2] / "data/amp_fusion/v1/manifest.json"


class JointScene(Scene):
    step_dt = .02
    joint_config = {"erem": {"enabled": True}}

    def __init__(self):
        super().__init__()
        self.group = torch.arange(self.num_envs) % 3
        self.record = []
        self.generation = 0

    def get_obs_format(self):
        return dict(super().get_obs_format(), joint_state={"state": (39,)})

    def reset(self):
        self.generation += 1
        return self.get_observations()

    def get_observations(self):
        self.raw, info = super().get_observations()
        frame = torch.zeros(self.num_envs, 39)
        frame[:, :35] = len(self.record) * .002
        frame[:, 35:] = torch.tensor([.9, 1, self.generation, 1])
        info["observations"]["joint_state"] = frame
        return self.raw, info

    def step(self, action):
        self.record.append(self.raw.clone())
        raw, info = self.get_observations()
        info["time_outs"] = (torch.arange(self.num_envs) == 0)[:, None]
        return raw, torch.full((self.num_envs, 1), .125), torch.zeros(self.num_envs), info

    def warmup_remaining(self, n):
        self.remaining = n

    def balanced(self):
        return True


def run(folder, fusion=None, **options):
    algorithm = dict(class_name="ComposableJointPPO", critic_warmup_iterations=1, num_learning_epochs=1,
                     action_keep_coef=0., num_mini_batches=2, learning_rate=3.e-5, clip_min_std=.03,
                     fusion_checkpoint=fusion, fusion_manifest=str(MANIFEST))
    algorithm.update(options)
    config = dict(num_steps_per_env=4, save_interval=1, frozen_normalizers=["policy"],
                  student_obs_schema=list(STUDENT_SCHEMA), algorithm=algorithm,
                  policy=dict(class_name="ActorCritic", actor_hidden_dims=[256, 128, 128], init_noise_std=.10),
                  normalizers={k: {"class_name": "EmpiricalNormalization"} for k in ("policy", "critic")})
    result = OnPolicyRunner(JointScene(), config, log_dir=str(folder))
    result.writer = Mock()
    return result


def source_weights(folder):
    def actor(schema, width):
        net = ActorCritic({"policy": {k: (n,) for k, n in schema}}, 29, actor_hidden_dims=[256, 128, 128])
        rms = EmpiricalNormalization(width)
        rms(torch.randn(40, width) * .7 - .8)
        return dict(model_state_dict=net.state_dict(), policy_normalizer_state_dict=rms.state_dict())

    student, fusion = folder / "stage2.pt", folder / "fusion.pt"
    torch.save(dict(actor(STUDENT_SCHEMA, STUDENT_DIM), stage2_version=1, student_obs_dim=STUDENT_DIM,
                    student_obs_schema=STUDENT_SCHEMA), student)
    # D emits +1 on the preloaded statistics. Tiny D and minibatches keep the check CPU-only.
    disc = FusionDiscriminator([16])
    optimizer = torch.optim.Adam(disc.parameters(), lr=1.e-4)
    disc(torch.zeros(2, 232)).sum().backward()
    optimizer.step()
    with torch.no_grad():
        disc.count.fill_(256)
        disc.net[-1].weight.zero_()
        disc.net[-1].bias.fill_(1.)
    contract = dict(features=FEATURE_VERSION, dt=.02, actions=29, action="default+1.0*action",
                    joints=list(G1_JOINT_ORDER), policy=AMP_POLICY_TERMS,
                    network=dict(actor_hidden_dims=[256, 128, 128], activation="elu", mu_activation=None),
                    sampling=dict(expert_sampling="stratified", beta=.5, bucket_probs=list(DEFAULT_BUCKET_PROBS)),
                    fingerprint=json.loads(MANIFEST.read_text(encoding="utf-8"))["fingerprint"],
                    discriminator=dict(disc_hidden_dims=[16], disc_learning_rate=1.e-4, disc_updates=2,
                                       disc_batch_size=8, disc_gp=10., disc_grad_clip=1., replay_capacity=128))
    torch.save(dict(actor(AMP_POLICY_TERMS, AMP_POLICY_DIM), fusion_method="g1_amp_fusion_v1",
                    fusion_contract=contract, fusion_discriminator=disc.state_dict(),
                    fusion_disc_optimizer=optimizer.state_dict()), fusion)
    return student, fusion


class JointTests(unittest.TestCase):
    def test_history_and_independent_progress(self):
        h = WalkingHistory(2, "cpu")

        def frame(t, gate=1., generation=1, progress=1.):
            state = torch.full((2, 39), float(t))
            state[:, 36:] = torch.tensor([gate, generation, progress])
            return state

        ended = torch.zeros(2, dtype=torch.bool)
        states = [frame(0, .4), frame(1), frame(2), frame(3), frame(4, progress=0.), frame(5, 0.),
                  frame(6), frame(7), frame(8), frame(9)]
        for t, (a, b) in enumerate(zip(states, states[1:])):
            _, valid, gain = h.step(a, b, ended)
            self.assertEqual(valid.tolist(), [t in (2, 3, 8)] * 2)
            self.assertAlmostEqual(gain[0].item(), {2: .4, 8: 1.}.get(t, 0.))
        # An explicit generation change and a timeout break independent rows.
        start = frame(10)
        start[0, 37] = 2
        self.assertFalse(h.step(states[-1], start, torch.tensor([False, True]))[1].any())
        self.assertEqual(h.depth.sum(), 0)

    def test_observation_losses_and_advantages(self):
        raw = torch.arange(995.).expand(2, -1)
        scan = walking_input(raw, torch.tensor([.88, .88 + .585843]) - torch.tensor([0., .585843]))
        torch.testing.assert_close(scan[:, :272], torch.full((2, 272), .38))
        self.assertEqual(scan[0, [272, 275, 278, 281, 310, 339]].tolist(), [527., 542., 557., 676., 821., 966.])
        means = torch.tensor([[2.], [3.], [7.]]).expand(-1, 29)
        weights = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
        torch.testing.assert_close(keep_losses(means, torch.zeros_like(means), weights), torch.tensor([4., 9.]))
        self.assertEqual(keep_losses(means, means + 1, weights * 0).sum(), 0.)
        targets = torch.tensor([[.3, .4, 15., 13., 7.], [1., 2., 11., 10., 7.]])[:, :, None]
        store = NS(step=2, returns=targets.clone(), values=torch.zeros_like(targets), advantages=targets.clone())
        ids = torch.arange(5).split([2, 2, 1])
        grouped_advantages(store, ids, False)
        torch.testing.assert_close(store.advantages, targets)
        stats = grouped_advantages(store, ids, True)
        for name in ("loco", "up"):
            self.assertAlmostEqual(stats[f"Transition/advantage/{name}/mean"].item(), 0., places=6)
            self.assertAlmostEqual(stats[f"Transition/advantage/{name}/std"].item(), 1., places=6)
        self.assertEqual(store.advantages[:, -1].count_nonzero(), 0)
        torch.testing.assert_close(store.returns, targets)

    def test_warmup_two_targets_discriminator_resume_and_play(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(OnPolicyRunner.learn.__globals__, {"store_code_state": Mock()}), \
                patch("torch.cuda.mem_get_info", return_value=(0, 0)), torch.random.fork_rng(devices=[]):
            torch.manual_seed(51)
            folder = Path(tmp)
            student, fusion = source_weights(folder)
            runner = run(folder, fusion)
            runner.initialize_from_student(student)
            a = runner.alg
            raw = torch.randn(4, STUDENT_DIM)
            expected = runner.get_inference_policy()(raw)
            initial_d = a.prior.model.net[-1].weight.detach().clone()
            a.selection_flat_tolerance = .08
            self.assertTrue(a.prior.optimizer.state)
            self.assertFalse(any(p.requires_grad for p in a.prior.model.parameters()))
            self.assertEqual(runner.env.remaining, 1)
            runner.learn(1)
            self.assertEqual(runner.env.remaining, 0)
            self.assertEqual(runner.env.windows, 0)
            self.assertTrue(all(p.requires_grad for p in a.prior.model.parameters()))
            self.assertEqual(a.prior.model.count, 256)
            torch.testing.assert_close(initial_d, a.prior.model.net[-1].weight)
            torch.testing.assert_close(expected, runner.get_inference_policy()(raw))
            torch.testing.assert_close(a.actor_critic.std, torch.full((29,), .1))
            self.assertFalse(a.storage.keep_weights.any())
            # Style is active during warmup, with no extra 0.7 multiplier on the task.
            torch.testing.assert_close(a.storage.rewards[:, 1, 0], torch.tensor([.125, .125, .149, .149]))
            torch.testing.assert_close(a.storage.rewards[:, 0], .125 + a.gamma * a.storage.values[:, 0])
            runner.learn(1)
            self.assertTrue((folder / "best_balanced.pt").is_file())
            self.assertTrue(a.valid[:, 1:].all())  # includes windows straddling the two rollouts
            self.assertEqual(a.prior.replay.size, 28)
            self.assertEqual(a.prior.model.count, 256 + 2*8*2*4)
            self.assertFalse(torch.equal(initial_d, a.prior.model.net[-1].weight))
            self.assertFalse(torch.equal(expected, runner.get_inference_policy()(raw)))
            for model in (a.fusion_actor, a.fusion_rms, a.reference_policy, a.reference_normalizer):
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))
            # The label at step 0 must come from the observation before the fifth action.
            decision = runner.env.record[4]
            walk = walking_input(decision[:1], torch.tensor([.9]))
            torch.testing.assert_close(a.storage.keep_actions[0, :1], a.fusion_actor(a.fusion_rms(walk)))
            torch.testing.assert_close(a.storage.keep_actions[0, 1:2],
                                       a.reference_policy.act_inference(a.reference_normalizer(decision[1:2])))
            tags = {v.args[0] for v in runner.writer.add_scalar.call_args_list}
            self.assertTrue({"Loss/walk_bc", "Loss/skill_keep", "Fusion/D_expert", "Fusion/D_policy",
                             "Transition/keep/ref_mse", "Transition/reward/final"} <= tags)
            self.assertNotIn("Loss/action_keep", tags)
            checkpoint = folder / "model_2.pt"
            self.assertNotIn("stage3a_version", torch.load(checkpoint, weights_only=True))
            v1 = v1_runner(folder)
            with self.assertRaisesRegex(ValueError, "Stage 3A"):
                v1.load(checkpoint)
            with self.assertRaisesRegex(ValueError, "Stage 3 joint"):
                a.load_state_dict(v1.alg.state_dict())
            resumed = run(folder)
            resumed.load(checkpoint)
            self.assertFalse(resumed.alg.in_critic_warmup)
            self.assertEqual(resumed.alg.selection_flat_tolerance, .08)
            self.assertEqual(resumed.alg.best_balanced, .41)
            self.assertEqual(resumed.alg.prior.replay.size, 0)
            self.assertEqual(resumed.alg.history.depth.sum(), 0)
            self.assertTrue(resumed.alg.prior.optimizer.state)
            torch.testing.assert_close(resumed.alg.prior.model.state_dict(), a.prior.model.state_dict())
            torch.testing.assert_close(resumed.alg.fusion_rms.state_dict(), a.fusion_rms.state_dict())
            torch.testing.assert_close(resumed.alg.fusion_actor.state_dict(), a.fusion_actor.state_dict())
            anchor = resumed.alg.reference_policy.act_inference(resumed.alg.reference_normalizer(raw))
            torch.testing.assert_close(anchor, expected)
            playback = load_height_policy(checkpoint)
            torch.testing.assert_close(torch.from_numpy(playback(raw[0].numpy())), resumed.get_inference_policy()(raw)[0])
            resumed.learn(1)
            self.assertFalse(resumed.alg.save_best_balanced)  # ground tracking error outside tolerance
            disabled = run(folder, loco_amp_enabled=False, walk_teacher="stage2", fusion_manifest="missing",
                           group_adv_norm=False, critic_warmup_iterations=0, skill_keep_coef=0.)
            disabled.initialize_from_student(student)
            disabled.learn(1)
            self.assertIsNone(disabled.alg.prior)
            self.assertFalse(disabled.alg.storage.keep_weights[:, :, 1].any())
            torch.testing.assert_close(disabled.alg.storage.keep_actions[0, :1],
                                       disabled.alg.reference_policy.act_inference(
                                           disabled.alg.reference_normalizer(disabled.env.record[0][:1])))


if __name__ == "__main__":
    unittest.main()
