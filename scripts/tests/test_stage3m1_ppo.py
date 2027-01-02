"""CPU runner checks with synthetic states, different critic sizes and real Fusion expert windows."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_joint_ppo as joint, test_v31_ppo as old, test_step35_teacher
from scripts.tests.test_joint_stage3 import environment_options, settings
from instinct_rl.algorithms import ComposableStage3M1PPO
from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.joint_learner import grouped_advantages, walking_input
from instinct_rl.composable_parkour.stage2m1_scene import partition
from instinct_rl.composable_parkour.stage3m1_config import FRACTIONS, configure_stage3m1
from instinct_rl.composable_parkour.stage3m1_step import StepPPOSettings
from instinct_rl.composable_parkour.step35_motion import reference_config
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings


BALANCE = (.30, .175, .175, .175, .175)


class MixedScene(joint.JointScene):
    num_envs = 40
    dt = .02

    def __init__(self, cfg):
        super().__init__()
        term = NS(_joint_names=G1_JOINT_ORDER, _scale=1., cfg=NS(use_default_offset=True, clip=None))
        self.action_manager = NS(get_term=lambda name: term)
        self.task_group = partition(torch.arange(self.num_envs), cfg.task_fractions)
        self.group = self.task_group.masked_fill(self.task_group >= 3, 0)  # stale C.2 grouping
        self.stats = NS(levels=torch.tensor([2, 2]))
        self.v3 = cfg.v3
        self.joint_config = environment_options(cfg)
        self.core_duration = torch.full_like(self.group, 133)
        self.core_ticks = torch.zeros_like(self.group)
        self.core_timeout = torch.zeros_like(self.group, dtype=torch.bool)
        self.root_error = self.joint_rmse = torch.zeros(self.num_envs)
        self.blocked = (self.task_group >= 3) & (torch.arange(self.num_envs) % 2 == 0)

    def get_obs_format(self):
        return dict(super().get_obs_format(), critic={"privileged": (101,)},
                    walk_bc_scale={"scale": (1,)}, v3_state={"state": (5,)})

    def get_observations(self):
        n = self.num_envs
        self.raw = torch.randn(n, 995)
        self.raw[:, 527:530] = torch.tensor([0., -.4, 0.])
        aux = torch.tensor([.8, 0., 0., 2., 0.]).repeat(n, 1)
        aux[:, 4] = (self.group > 0) | self.blocked
        frame = torch.zeros(n, 39)
        frame[:, 35:] = torch.tensor([.9, 1., self.generation, 1.])
        frame[self.group > 0, 36] = 0.
        # Deliberately leave a stale AMP gate and trust bit on all Step35 rows.
        pack = dict(policy=self.raw, critic=torch.randn(n, 101), v3_state=aux,
                    action_keep=torch.ones(n, 2), joint_state=frame, walk_bc_scale=torch.full((n, 1), .25))
        return self.raw, {"observations": pack}

    def selection(self):
        return None


class Stage3M1Tests(unittest.TestCase):
    setUp = old.V31PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.buffer = test_step35_teacher.load_modules()[1]

    def config(self, fractions=FRACTIONS):
        cfg = settings(v3=V33C2Settings(), step=StepPPOSettings(), task_fractions=fractions,
                       step35_teacher=self.buffer.Step35BufferCfg(terrain="late"))
        cfg.scene.num_envs = MixedScene.num_envs
        return cfg

    def sources(self):
        student, fusion = joint.source_weights(self.folder)
        run = old.make_runner(self.folder, fusion)
        run.initialize_from_student(student)
        run.learn(1)
        # V3.1 already uses C.2's auxiliary format. Supply its later settings and version.
        state = torch.load(self.folder / "model_1.pt", weights_only=True)
        del state["stage3_v31_version"]
        cfg = self.config()
        ik = self.folder / "test_ik.npz"
        ik.write_bytes(b"hash-only fixture")
        cfg.v3.reference.ik_path = str(ik)
        state.update(stage3_v33c2_version=1, iter=3000)
        state["joint_config"]["env"] = environment_options(cfg)
        state["joint_config"]["algorithm"].update(learning_rate=1.e-5, replay_collect_during_warmup=False)
        state["fusion_contract"]["rewards"] = {"feet_slide": {"weight": -.3}}
        c2 = self.folder / "c2.pt"
        torch.save(state, c2)
        init = torch.load(student, weights_only=True)
        del init["stage2_version"]
        init["model_state_dict"]["actor.6.bias"].add_(.4)
        init["policy_normalizer_state_dict"]["_mean"].add_(.3)
        init.update(stage2m1_version=1, iter=10000, stage2m1_teachers=dict(c2=str(c2)),
                    stage2m1_config=dict(step35_config=reference_config(cfg.step35_teacher), coordinate_frame="edge",
                                         legacy_link_velocity=False, task_fractions=(.4, .15, .15, .15, .15),
                                         step={"source_fractions": (.4, .4, .2)}))
        torch.save(init, student)
        return student, init, state

    def runner(self, source=None, *, resume=None, fractions=None):
        cfg = self.config(fractions or FRACTIONS)
        keys = ComposableStage3M1PPO.switches + (ComposableStage3M1PPO.ppo_options if resume else ())
        algorithm = NS(**dict.fromkeys(keys))
        algorithm.learning_rate = 1.e-5
        algorithm.critic_warmup_iterations, algorithm.critic_warmup_learning_rate = 2, 1.e-4
        agent = NS(algorithm=algorithm, init_checkpoint=source)
        overrides = (f"env.task_fractions={list(fractions)}",) if fractions else ()
        configure_stage3m1(cfg, agent, resume=resume, overrides=overrides)
        self.assertEqual(tuple(cfg.step.source_fractions), (.15, .15, .70))
        with patch.dict(joint.run.__globals__, {"JointScene": lambda: MixedScene(cfg)}):
            runner = joint.run(self.folder, class_name="ComposableStage3M1PPO", **vars(algorithm))
        if resume:
            runner.load(resume)
        else:
            runner.initialize_from_student(source)
        return runner

    def test_transfer_warmup_ppo_repartition_and_resume(self):
        student, init, source = self.sources()
        runner = self.runner(student)
        a = runner.alg
        self.assertEqual(tuple(map(len, a.rows)), (12, 6, 6, 8, 8))
        self.assertFalse(a.optimizer.state)
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertEqual(runner.normalizers["critic"].count, 0)
        self.assertTrue(a.replay.frozen)
        self.assertFalse(any(p.requires_grad for p in a.prior.model.parameters()))
        torch.testing.assert_close(a.actor_critic.std, torch.full((29,), .1))
        torch.testing.assert_close(a.prior.optimizer.state_dict(), source["fusion_disc_optimizer"])
        for key, value in a.reference_policy.state_dict().items():
            torch.testing.assert_close(value, source["action_keep_reference"]["policy"][key])
        torch.testing.assert_close(a.reference_normalizer.state_dict(), source["action_keep_reference"]["normalizer"])
        torch.testing.assert_close(a.fusion_actor.state_dict(), source["fusion_teacher"]["actor"])
        torch.testing.assert_close(a.fusion_rms.state_dict(), source["fusion_teacher"]["normalizer"])
        critic = a.actor_critic.critic[0].weight.detach().clone()
        runner.learn(1)
        self.assertEqual(a.initial_action_delta, 0.)
        self.assertTrue(runner.normalizers["critic"].count > 0)
        self.assertFalse(torch.equal(critic, a.actor_critic.critic[0].weight))
        self.assertFalse(a.storage.keep_weights.any())
        self.assertEqual(a.critic_warmup_completed, 1)
        self.assertEqual(a.learning_rate, 1.e-4)
        self.assertEqual(a.state_dict()["joint_config"]["algorithm"]["learning_rate"], 1.e-5)
        for key, value in a.actor_critic.actor.state_dict().items():
            torch.testing.assert_close(value, init["model_state_dict"]["actor." + key])
        torch.testing.assert_close(a.prior.model.state_dict(), source["fusion_discriminator"])
        torch.testing.assert_close(a.prior.optimizer.state_dict(), source["fusion_disc_optimizer"])
        runner = self.runner(resume=self.folder / "model_1.pt")
        a = runner.alg
        self.assertEqual(a.critic_warmup_completed, 1)
        self.assertEqual(a.learning_rate, 1.e-4)
        self.assertFalse(a.history.depth.any())
        runner.learn(1)
        self.assertFalse(a.in_critic_warmup)
        self.assertTrue(all(p.requires_grad for p in a.actor_critic.parameters()))
        self.assertEqual(a.learning_rate, 1.e-5)
        torch.testing.assert_close(a.prior.model.state_dict(), source["fusion_discriminator"])
        runner.learn(1)
        self.assertFalse((self.folder / "best_balanced.pt").exists())
        self.assertFalse(a.storage.keep_weights[:, a.step35, 1].any())
        self.assertFalse(a.storage.keep_weights[:, runner.env.blocked].any())
        self.assertFalse(a.valid[:, runner.env.blocked].any())
        self.assertTrue(a.valid[:, a.step35 & ~runner.env.blocked].all())
        self.assertTrue((a.core_source[:, a.step35] == -1).all())
        self.assertEqual(a.transition_metrics()["V3/bc/ref/core_samples"], 12 * 4)
        for ids in a.rows:
            advantages = a.storage.advantages[:, ids]
            self.assertAlmostEqual(advantages.mean().item(), 0., places=5)
            self.assertAlmostEqual(advantages.std(unbiased=False).item(), 1., places=5)
        self.assertGreater(a.prior.model.count, 256)
        self.assertFalse(torch.equal(a.actor_critic.actor[0].weight, init["model_state_dict"]["actor.0.weight"]))
        torch.testing.assert_close(runner.normalizers["policy"].state_dict(), init["policy_normalizer_state_dict"])
        torch.testing.assert_close(a.replay.state_dict(), source["successful_motion_replay"])
        raw = runner.env.record[4]
        ids = a.rows[1]
        target = raw[ids].clone()
        target[:, 527:530] = torch.tensor([.8, 0., 0.])
        teacher = a.reference_policy.act_inference(a.reference_normalizer(target))
        torch.testing.assert_close(a.storage.keep_actions[0, ids], teacher)
        torch.testing.assert_close(a.storage.observations[0], runner.normalizers["policy"](raw))
        walk = a.step35 & ~runner.env.blocked
        inputs = walking_input(raw[walk], torch.full((int(walk.sum()),), .9))
        torch.testing.assert_close(a.storage.keep_actions[0, walk], a.fusion_actor(a.fusion_rms(inputs)))
        path = self.folder / "model_3.pt"
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["stage3m1_version"], 1)
        self.assertEqual(state["iter"], 3)
        self.assertNotIn("stage3_v33c2_version", state)
        self.assertEqual(state["stage3m1_settings"]["task_fractions"], FRACTIONS)
        with patch.object(torch, "load", wraps=torch.load) as reads:
            changed = self.runner(resume=path, fractions=BALANCE)
        self.assertEqual({str(call.args[0]) for call in reads.call_args_list}, {str(path)})
        b = changed.alg
        self.assertEqual(changed.current_learning_iteration, 3)
        self.assertEqual(b.critic_warmup_completed, 2)
        self.assertEqual(tuple(map(len, b.rows)), (12, 7, 7, 7, 7))
        self.assertEqual(b.replay.up_ids.tolist(), list(range(12, 19)))
        self.assertEqual(b.storage.step, 0)
        self.assertFalse(b.history.depth.any())
        snapshot = b.state_dict()
        for key in ("optimizer_state_dict", "model_state_dict", "successful_motion_replay", "action_keep_reference",
                    "fusion_teacher", "fusion_discriminator", "fusion_disc_optimizer", "fusion_replay"):
            torch.testing.assert_close(snapshot[key], state[key])
        for name in ("policy", "critic"):
            torch.testing.assert_close(changed.normalizers[name].state_dict(), state[name + "_normalizer_state_dict"])
        changed.learn(1)
        latest = self.folder / "model_4.pt"
        restored = self.runner(resume=latest)
        self.assertEqual(restored.current_learning_iteration, 4)
        self.assertEqual(restored.alg.training_settings["task_fractions"], BALANCE)
        self.assertEqual(tuple(map(len, restored.alg.rows)), (12, 7, 7, 7, 7))
        reverted = self.runner(resume=latest, fractions=FRACTIONS)
        self.assertEqual(tuple(map(len, reverted.alg.rows)), (12, 6, 6, 8, 8))

    def test_play_uses_only_actor_and_rms(self):
        student, init, _ = self.sources()
        runner = self.runner(student)
        cfg = dict(num_steps_per_env=1, save_interval=1, stage3m1_student_only=True,
                   student_obs_schema=joint.STUDENT_SCHEMA, algorithm=dict(class_name="PPO"),
                   policy=dict(class_name="ActorCritic", actor_hidden_dims=[256, 128, 128], critic_hidden_dims=[4]),
                   normalizers={"policy": dict(class_name="EmpiricalNormalization")})
        play = joint.OnPolicyRunner(joint.Scene(), cfg)
        raw = torch.randn(4, 995)
        for path in (student, self.folder / "model_0.pt"):
            if path != student:
                with torch.no_grad():
                    runner.alg.actor_critic.actor[-1].bias.add_(.1)
                runner.save(path)
            play.load(path)
            self.assertFalse(play.alg.optimizer.state)
            torch.testing.assert_close(play.get_inference_policy()(raw), runner.get_inference_policy()(raw))
        with self.assertRaisesRegex(ValueError, "stage2m1"):
            play.load(init["stage2m1_teachers"]["c2"])

    def test_taper_valid_count_and_empty_group(self):
        cfg = self.config((0., 0., 0., 1., 0.))
        with patch.dict(joint.run.__globals__, {"JointScene": lambda: MixedScene(cfg)}):
            a = joint.run(self.folder, class_name="ComposableStage3M1PPO", critic_warmup_iterations=0,
                          replay_capacity=4, loco_amp_enabled=False).alg
        batch = next(a.storage.mini_batch_generator(1))
        a.walk_scene.zero_()
        a.walk_scale[:, ::2] = 0.
        a.walk_scale[:, 1::2] = .5
        batch.keep_weights[:, 0] = 1.
        batch.keep_actions.copy_(a.actor_critic.act_inference(batch.obs).detach() + 2.)
        losses, _, _ = a.compute_losses(batch)
        self.assertAlmostEqual(losses["walk_bc"].item(), 1., places=5)
        self.assertEqual(losses["up_bc"].item() + losses["down_bc"].item(), 0.)
        a.storage.step = 4
        a.storage.returns.normal_()
        targets = a.storage.returns.clone()
        stats = grouped_advantages(a.storage, a.rows, True)
        self.assertEqual(stats["Transition/advantage/up/count"], 0)
        self.assertEqual(stats["Transition/advantage/step35_up/count"], 160)
        torch.testing.assert_close(a.storage.returns, targets)

    def test_wrong_source_and_first_batch_mismatch(self):
        student, init, _ = self.sources()
        runner = self.runner(student)
        with self.assertRaisesRegex(ValueError, "stage3m1"):
            runner.load(student)
        with self.assertRaisesRegex(ValueError, "stage2m1"):
            runner.initialize_from_student(init["stage2m1_teachers"]["c2"])
        runner.normalizers["policy"]._mean.add_(1.)
        with self.assertRaisesRegex(ValueError, "initial action mean"):
            runner.learn(1)


if __name__ == "__main__":
    unittest.main()
