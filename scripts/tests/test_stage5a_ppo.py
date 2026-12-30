"""CPU rollouts through the real depth CNN, PPO runner and Fusion learner, without Isaac."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_joint_ppo import (
    G1_JOINT_ORDER, MANIFEST, JointScene, OnPolicyRunner, source_weights as joint_weights,
)
from instinct_rl import modules
from instinct_rl.algorithms.composable_depth_stage5a_ppo import SEGMENTS, depth_keep_loss, keep_segments
from instinct_rl.composable_parkour.depth_stage4a import (
    DEPTH_DIM, DEPTH_SCHEMA, DEPTH_SHAPE, PROPRIO_DIM, deployment_metadata, load_student,
)


class DepthScene(JointScene):
    def __init__(self):
        super().__init__()
        self.group = torch.tensor([0, 0, 0, 1, 1, 2, 2, 0])
        self.core_timeout = torch.zeros_like(self.group, dtype=torch.bool)
        action = NS(_joint_names=G1_JOINT_ORDER, _scale=1., _offset=torch.zeros(8, 29),
                    cfg=NS(use_default_offset=True, clip=None))
        self.action_manager = NS(get_term=lambda name: action)
        self.weak_record, self.context_record = [], []
        self.joint_config = {}

    def get_obs_format(self):
        policy = {name: (width,) for name, width in DEPTH_SCHEMA}
        policy["depth_image"] = DEPTH_SHAPE
        return dict(policy=policy, reference=policy.copy(), critic={"privileged": (73,)},
                    joint_state={"state": (39,)}, keep_context={"context": (4,)})

    def get_observations(self):
        t = len(self.record)
        self.raw = torch.rand(8, DEPTH_DIM)
        self.raw[:, :3] = 0.
        self.raw[1, 0] = 1.
        self.raw[2, :3] = torch.tensor([.4, 0., -.35])
        self.weak = self.raw.clone()
        self.weak[:, 3:PROPRIO_DIM] -= .1
        self.weak[:, PROPRIO_DIM:] *= .7
        self.context = torch.zeros(8, 4)
        self.context[:, 0] = self.group
        self.context[[4, 5], 1] = 1.
        self.context[6, 2] = 1.
        self.context[7, 3] = float(t % 2 == 0)
        frame = torch.full((8, 39), t * .002)
        frame[:, 35:] = torch.tensor([.9, 1, self.generation, 1])
        return self.raw, {"observations": dict(policy=self.raw, reference=self.weak, critic=torch.randn(8, 73),
                                                joint_state=frame, keep_context=self.context)}

    def step(self, action):
        self.weak_record.append(self.weak.clone())
        self.context_record.append(self.context.clone())
        return super().step(action)


def policy_config():
    encoder = dict(depth=dict(class_name="Conv2dHeadModel", component_names=["depth_image"],
                              takeout_input_components=True, channels=[16, 32, 64], kernel_sizes=[3]*3,
                              strides=[2]*3, paddings=[1]*3, hidden_sizes=[], nonlinearity="ELU", output_size=64))
    return dict(encoder_configs=encoder, actor_hidden_dims=[256, 128, 128], critic_hidden_dims=[32], init_noise_std=.05)


def source_weights(folder):
    """Use incompatible old critic widths and exploratory std to detect accidental transfers."""
    _, fusion = joint_weights(folder)
    amp = torch.load(fusion, map_location="cpu", weights_only=True)
    amp["fusion_contract"].update(rewards={"track_lin_vel_xy_exp": {"weight": 1.}}, task_weight=.70, style_scale=4.)
    amp.update(stage3_v33c2_version=1, iter=3000, successful_motion_replay={"unused": True},
               action_keep_reference={"unused": True}, optimizer_state_dict={"unused": True})
    c2, student = folder / "model_3000.pt", folder / "model_7000.pt"
    torch.save(amp, c2)
    cfg = dict(policy_config(), critic_hidden_dims=[16], init_noise_std=.8)
    net = modules.build_actor_critic("EncoderActorCritic", cfg, DepthScene().get_obs_format(), 29, 1)
    norm = modules.EmpiricalNormalizationWithPassthrough(DEPTH_DIM, [(PROPRIO_DIM, DEPTH_DIM)])
    norm(torch.randn(12, DEPTH_DIM) * 1.5 + .25)
    camera = dict(depth_taps=[12, 6, 2, 0], depth_camera=dict(fx=442., play_delay_s=.02), depth_noise_std_m=.01,
                  depth_dropout_prob=.01, depth_update_period_s=1/30, depth_near_m=.3, depth_far_m=3.)
    meta = dict(deployment_metadata(camera), default_joint_pos=[0.] * 29)
    torch.save(dict(stage4a=meta, stage4a_teacher=dict(checkpoint=str(c2)), iter=7000,
                    model_state_dict=net.state_dict(), policy_normalizer_state_dict=norm.state_dict(),
                    optimizer_state_dict={"unused": True}), student)
    return student, c2


def run(folder, amp_source=None, **options):
    algo = dict(class_name="ComposableDepthStage5APPO", critic_warmup_iterations=2, num_learning_epochs=2,
                num_mini_batches=2, gamma=.99, clip_param=.15, learning_rate=1.e-5, entropy_coef=.0005,
                clip_min_std=.03, fusion_manifest=str(MANIFEST))
    algo.update(options)
    cfg = dict(num_steps_per_env=4, save_interval=1, frozen_normalizers=["policy"],
               amp_source_checkpoint=amp_source, algorithm=algo,
               policy=dict(class_name="EncoderActorCritic", **policy_config()),
               normalizers=dict(policy=dict(class_name="EmpiricalNormalizationWithPassthrough",
                                            passthrough_slices=[(PROPRIO_DIM, DEPTH_DIM)]),
                                critic=dict(class_name="EmpiricalNormalization")))
    runner = OnPolicyRunner(DepthScene(), cfg, log_dir=str(folder))
    runner.writer = Mock()
    return runner


class Stage5APPOTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(OnPolicyRunner.learn.__globals__, {"store_code_state": Mock()}))
        stack.enter_context(patch("torch.cuda.mem_get_info", return_value=(0, 0)))
        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(503)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))

    def test_segments_and_full_minibatch_mean(self):
        command = torch.tensor([[0., 0., 0.], [1., 0., 0.], [.4, 0., -.35], [.4, 0., .349],
                                [.399, 0., .35]] + [[1.2, 0., .6]] * 5)
        context = torch.tensor([[0., 0., 0., 0.]] * 5 + [[1., 0., 0., 0.], [1., 1., 0., 0.],
                               [2., 1., 0., 0.], [2., 0., 1., 0.], [0., 0., 0., 1.]])
        self.assertEqual(keep_segments(command, context).tolist(), [0, 1, 1, 0, 0, 2, 3, 4, 5, 6])
        mean, ref = torch.ones(3, 29, requires_grad=True), torch.zeros(3, 29, requires_grad=True)
        weight = torch.tensor([.25, .5, 0.])
        loss, errors = depth_keep_loss(mean, ref, weight)
        self.assertEqual(loss.item(), .25)
        torch.testing.assert_close(errors, torch.ones(3))
        loss.backward()
        self.assertIsNone(ref.grad)
        torch.testing.assert_close(mean.grad, 2 * weight[:, None].expand_as(mean) / mean.numel())
        with self.assertRaisesRegex(ValueError, "scalar"):
            depth_keep_loss(mean, ref, weight[:, None])

    def test_transfer_warmup_resume_ppo_and_frozen_reference(self):
        student, c2 = source_weights(self.folder)
        teacher, _ = load_student(student)
        runner = run(self.folder, c2)
        alg = runner.alg
        critic = deepcopy(alg.actor_critic.critic.state_dict())
        runner.initialize_from_student(student)
        raw = torch.rand(8, DEPTH_DIM)
        expected = teacher(raw)
        rms = runner.normalizers["policy"]
        torch.testing.assert_close(alg.actor_critic.act_inference(rms(raw)), expected)
        torch.testing.assert_close(alg.reference_policy(raw), expected)
        torch.testing.assert_close(alg.actor_critic.critic.state_dict(), critic)
        torch.testing.assert_close(alg.actor_critic.std, torch.full((29,), .05))
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertEqual(runner.normalizers["critic"].count, 0)
        self.assertFalse(alg.optimizer.state)
        self.assertTrue(alg.prior.optimizer.state)
        self.assertIsNone(alg.fusion_actor)
        self.assertFalse(hasattr(alg, "replay"))
        self.assertFalse(any(p.requires_grad for p in alg.prior.model.parameters()))
        self.assertEqual(alg.learning_rate, 1.e-4)
        frozen = deepcopy(alg.reference_policy.state_dict())
        original_disc = deepcopy(alg.prior.model.state_dict())
        runner.learn(1)
        self.assertGreater(runner.normalizers["critic"].count.item(), 0)
        self.assertFalse(torch.equal(alg.actor_critic.critic[0].weight, critic["0.weight"]))
        self.assertEqual(alg.critic_warmup_completed, 1)
        self.assertTrue(alg.in_critic_warmup)
        # D scores the third and fourth eligible frames without updating during warmup.
        torch.testing.assert_close(alg.storage.rewards[:, 1, 0], torch.tensor([.125, .125, .149, .149]))
        torch.testing.assert_close(alg.prior.model.state_dict(), original_disc)
        torch.testing.assert_close(alg.actor_critic.act_inference(rms(raw)), expected)
        torch.testing.assert_close(alg.reference_policy.state_dict(), frozen)
        torch.testing.assert_close(alg.actor_critic.std, torch.full((29,), .05))
        self.assertEqual(alg.prior.replay.size, 0)
        self.assertFalse(rms.training)
        self.assertEqual(rms.emp_norm.count, 12)

        student.unlink()
        c2.unlink()
        resumed = run(self.folder, critic_warmup_iterations=0)
        resumed.load(self.folder / "model_1.pt")
        alg = resumed.alg
        self.assertTrue(alg.in_critic_warmup)
        self.assertEqual(resumed.env.remaining, 1)
        self.assertTrue(alg.optimizer.state)
        torch.testing.assert_close(resumed.normalizers["critic"].state_dict(),
                                   runner.normalizers["critic"].state_dict())
        resumed.learn(1)
        self.assertFalse(alg.in_critic_warmup)
        self.assertEqual(alg.learning_rate, 1.e-5)
        for module in ("actor", "encoders"):
            model = getattr(alg.actor_critic, module)
            torch.testing.assert_close(model.state_dict(), getattr(alg.reference_policy, module).state_dict())
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
        torch.testing.assert_close(alg.prior.model.state_dict(), original_disc)
        self.assertTrue(all(p.requires_grad for p in alg.prior.model.parameters()))
        resumed.learn(1)
        self.assertGreater(alg.prior.replay.size, 0)
        self.assertGreater(alg.prior.model.count, original_disc["count"])
        self.assertFalse(torch.equal(alg.prior.model.net[-1].weight, original_disc["net.2.weight"]))
        self.assertTrue((alg.actor_critic.std >= .03).all())
        for module in (alg.actor_critic.actor, alg.actor_critic.encoders):
            self.assertGreater(next(module.parameters()).grad.norm().item(), 0.)
        self.assertFalse(alg.reference_policy.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in alg.reference_policy.parameters()))
        torch.testing.assert_close(alg.reference_policy.state_dict(), frozen, atol=0, rtol=0)
        self.assertEqual(resumed.normalizers["policy"].emp_norm.count, 12)

        s = alg.storage
        self.assertEqual(s.keep_weights.shape, (4, 8))
        self.assertFalse(torch.equal(s.mu, s.actions))
        self.assertEqual([t.shape for t in vars(s).values() if isinstance(t, torch.Tensor)
                          and t.ndim and t.shape[-1] == DEPTH_DIM], [(4, 8, DEPTH_DIM)])
        weak = torch.stack(resumed.env.weak_record[-4:])
        torch.testing.assert_close(s.keep_actions, teacher(weak.flatten(0, 1)).reshape_as(s.keep_actions))
        for t in range(4):
            weights = [.25, .15, .15, .25, .5, .5, .25, .25 if t % 2 else 0.]
            torch.testing.assert_close(s.keep_weights[t], torch.tensor(weights))
        logs = {call.args[0]: call.args[1] for call in resumed.writer.add_scalar.call_args_list}
        self.assertTrue({"Loss/keep", "Loss/surrogate_loss", "Loss/fusion_disc_total"} <= logs.keys())
        self.assertFalse({"Loss/walk_bc", "Loss/action_keep", "Loss/skill_keep", "Loss/replay"} & logs.keys())
        self.assertEqual(logs["Stage5A/keep/push/samples"], 2)
        self.assertEqual(logs["Stage5A/keep/push/weighted_loss"], 0.)
        total = sum(logs[f"Stage5A/keep/{name}/weighted_loss"] for name in SEGMENTS)
        self.assertGreater(total, 0.)
        self.assertAlmostEqual(total, logs["Loss/keep"], places=7)
        batch = next(s.mini_batch_generator(1, 1))
        losses, _, _ = alg.compute_losses(batch)
        alg.optimizer.zero_grad()
        losses["keep"].backward()
        self.assertGreater(next(alg.actor_critic.encoders.parameters()).grad.norm().item(), 0.)
        self.assertGreater(next(alg.actor_critic.actor.parameters()).grad.norm().item(), 0.)
        self.assertIsNone(alg.actor_critic.std.grad)

        path = self.folder / "model_3.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(state["stage5a_version"], 1)
        self.assertFalse({"action_keep_reference", "successful_motion_replay", "fusion_teacher"} & state.keys())
        stored = state["fusion_replay"]["data"]
        self.assertEqual(len(stored), alg.prior.replay.size)
        self.assertEqual(stored.untyped_storage().nbytes(), stored.numel() * stored.element_size())
        online, _ = load_student(path)
        self.assertFalse(torch.allclose(online(raw), expected))
        loaded = run(self.folder, critic_warmup_iterations=300)
        loaded.load(path)
        self.assertFalse(loaded.alg.in_critic_warmup)
        self.assertEqual(loaded.current_learning_iteration, 3)
        self.assertEqual(loaded.alg.prior.replay.cursor, alg.prior.replay.cursor)
        torch.testing.assert_close(loaded.alg.prior.replay.data[:len(stored)], stored)
        torch.testing.assert_close(loaded.alg.reference_policy(raw), expected)
        torch.testing.assert_close(loaded.get_inference_policy()(raw), online(raw))

    def test_ablation_and_real_failure_overrides_bootstrap(self):
        student, c2 = source_weights(self.folder)
        runner = run(self.folder, c2, critic_warmup_iterations=0, reference_obs_mode="same_as_actor")
        runner.initialize_from_student(student)
        runner.env.core_timeout[0] = True
        runner.learn(1)
        s = runner.alg.storage
        torch.testing.assert_close(s.rewards[:, 0, 0], torch.full((4,), .125))
        torch.testing.assert_close(s.keep_actions, s.mu)
        runner = run(self.folder, c2, critic_warmup_iterations=0, keep_enabled=False)
        runner.initialize_from_student(student)
        with patch.object(runner.alg.reference_policy, "forward", side_effect=AssertionError):
            runner.learn(1)
        self.assertFalse(runner.alg.storage.keep_weights.any())
        self.assertNotIn("Loss/keep", {v.args[0] for v in runner.writer.add_scalar.call_args_list})

    def test_schema_and_fusion_fingerprint_guard(self):
        student, c2 = source_weights(self.folder)
        runner = run(self.folder, c2)
        amp = torch.load(c2, weights_only=True)
        amp["fusion_contract"]["fingerprint"] = "wrong library"
        torch.save(amp, c2)
        with self.assertRaisesRegex(ValueError, "manifest"):
            runner.initialize_from_student(student)
        state = torch.load(student, weights_only=True)
        state["stage4a"]["obs_schema"] = list(reversed(DEPTH_SCHEMA))
        torch.save(state, student)
        with self.assertRaisesRegex(ValueError, "Stage 4A"):
            runner.initialize_from_student(student)
        with self.assertRaisesRegex(ValueError, "Stage 5A"):
            runner.alg.load_state_dict(amp)


if __name__ == "__main__":
    unittest.main()
