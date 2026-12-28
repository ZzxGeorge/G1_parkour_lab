"""Full V3.1 -> V3.2 -> resume lifecycle on CPU with a real Fusion manifest."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v31_ppo as old
from scripts.tests.test_joint_stage3 import settings
from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, build_cache
from instinct_rl.algorithms import ComposableV32PPO
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.transition_sampling import fixed_groups
from instinct_rl.composable_parkour.transition_metrics import TransitionMetrics
from instinct_rl.composable_parkour.v31_stage3 import V31Settings
from instinct_rl.composable_parkour.v32_checkpoint import check_source, configure_v32
from instinct_rl.composable_parkour.v32_stage3 import V32Settings, V32State
from instinct_rl.composable_parkour.v32_walk import WalkBCCfg, walk_loss, walk_scene


class V32PolicyTests(unittest.TestCase):
    setUp = old.V31PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)

    def source(self):
        student, fusion = old.source_weights(self.folder)
        run = old.make_runner(self.folder, fusion)
        run.initialize_from_student(student)
        run.learn(2)
        path = self.folder / "v31.pt"
        state = torch.load(self.folder / "model_2.pt", weights_only=True)
        cfg = settings(v3=V31Settings(up_early_entry=True, up_core_grace_s=.7))
        cfg.transition.loco_fractions = (.8, .1, .1)
        state["joint_config"]["env"] = environment_options(cfg)
        state["joint_config"]["algorithm"]["walk_bc_coef"] = .1
        state["fusion_contract"]["rewards"] = {"feet_slide": {"weight": -.3}}
        stage = state["transition_state"] = TransitionMetrics("cpu").state_dict()
        stage.update(levels=torch.tensor([1, 2]), attempts=[34, 72], windows=[3, 4],
                     gait=dict(baseline=torch.arange(1., 7.), recent=torch.ones(6)))
        state["best_balanced"] = .9
        state["transition_selection"] = {"best_min": .8, "flat_baseline": .3}
        state["iter"] = 1700
        torch.save(state, path)
        return path, state

    def runner(self, path, resume=False):
        cfg = settings(v3=V32Settings(up_core_grace_s=.6), group_fractions=(.4, .3, .3))
        if not resume:
            cfg.v3.loco.repeat_fraction = .15
            cfg.v3.walk_bc.fast_turn = .2
        defaults = dict.fromkeys(ComposableV32PPO.switches) if resume else {}
        agent = NS(algorithm=NS(**defaults))
        agent.algorithm.learning_rate = 2.e-5 if not resume else 3.e-5
        configure_v32(cfg, agent, source=None if resume else path, resume=path if resume else None,
                      overrides=("env.v3.up_core_grace_s=.6",))
        self.assertTrue(cfg.v3.up_early_entry)
        self.assertEqual(cfg.v3.trigger_m, (.58, .2))
        self.assertEqual(cfg.v3.up_core_grace_s, .6)
        self.assertEqual(cfg.transition.loco_fractions, (.5, .25, .25))
        self.assertEqual(cfg.fusion_rewards["feet_slide"]["weight"], -.3)
        self.assertEqual(cfg.episode_length_s, 16.)
        self.assertEqual(cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions, (.4, .3, .3))
        self.assertEqual(cfg.v3.loco.repeat_fraction, .15)
        self.assertEqual(cfg.v3.walk_bc.fast_turn, .2)
        self.assertEqual(fixed_groups(torch.arange(2048), cfg.group_fractions).bincount().tolist(), [820, 614, 614])
        cache = self.cache

        class Scene(old.V31Scene):
            def __init__(self):
                super().__init__()
                self.group = fixed_groups(torch.arange(self.num_envs), cfg.group_fractions)
                buf = NS(sample_group=self.group, cache=cache, link_of_interests=LINKS)
                self.transition = V32State(buf, cfg, .02, None, torch.zeros(self.num_envs),
                                           NS(), environment_options(cfg))

            def reset(self):
                self.reset_levels = self.transition.stats.levels.tolist()
                return super().reset()

            def get_observations(self):
                raw, info = super().get_observations()
                raw[self.group == 0, 527:530] = torch.tensor([1., 0., 1.]) if len(self.record) % 2 else 0.
                return raw, info

        with patch.dict(old.run.__globals__, {"JointScene": Scene}):
            runner = old.run(self.folder, class_name="ComposableV32PPO", **vars(agent.algorithm))
        runner.load(path, finetune_from_v31=not resume)
        self.assertEqual(runner.env.reset_levels, [1, 2])
        return runner

    def test_migration_first_actor_update_and_resume(self):
        path, src = self.source()
        runner = self.runner(path)
        a = runner.alg
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertFalse(a.in_critic_warmup)
        self.assertEqual(a.v31_source, {"path": str(path.resolve()), "iteration": 1700})
        self.assertEqual(a.walk_bc_coef, 1.)
        self.assertEqual(a.replay_batch_size, 256)
        self.assertEqual(a.replay_capacity, 32)
        self.assertTrue(a.replay.frozen)
        self.assertEqual(a.prior.replay.size, 0)
        self.assertEqual(a.stage.stats.attempts, [0, 0])
        self.assertEqual(a.stage.stats.windows, [0, 0])
        self.assertEqual(a.stage.baseline_remaining, 0)
        self.assertFalse(a.stage.gait.recent.any())
        self.assertEqual((a.best_min, a.best_balanced, a.flat_baseline), (0., 0., None))
        self.assertEqual(a._ppo_learning_rate, 2.e-5)
        self.assertEqual(a.optimizer.param_groups[0]["lr"], 2.e-5)
        snapshot = a.state_dict()
        for field in ("action_keep_reference", "fusion_teacher", "model_state_dict", "successful_motion_replay",
                      "fusion_discriminator", "fusion_disc_optimizer"):
            torch.testing.assert_close(snapshot[field], src[field])
        torch.testing.assert_close(snapshot["optimizer_state_dict"]["state"], src["optimizer_state_dict"]["state"])
        for key in ("policy", "critic"):
            torch.testing.assert_close(runner.normalizers[key].state_dict(), src[key + "_normalizer_state_dict"])
        raw = torch.randn(1, 995)
        torch.testing.assert_close(runner.get_inference_policy()(raw)[0],
                                   torch.from_numpy(old.load_height_policy(path)(raw[0].numpy())))
        a.stage.stats.attempts[0] = 12
        a.best_balanced = .42
        runner.learn(1)
        self.assertTrue(runner.normalizers["critic"].training)
        self.assertFalse(runner.normalizers["policy"].training)
        self.assertTrue(any(not torch.equal(v, src["model_state_dict"][k])
                            for k, v in a.actor_critic.state_dict().items() if k.startswith("actor.")))
        logs = a.transition_metrics()
        self.assertGreater(logs["V32/walk_bc/stand/valid_samples"], 0)
        self.assertGreater(logs["V32/walk_bc/fast_turn/valid_samples"], 0)
        self.assertGreater(logs["V31/replay/replay_mse"], 0.)
        self.assertAlmostEqual(sum(v for k, v in logs.items() if k.startswith("V32/walk_bc/")
                                   and k.endswith("weighted_loss")), logs["Transition/keep/walk_loss"])
        resumed = self.runner(self.folder / "model_1.pt", resume=True)
        self.assertEqual(resumed.current_learning_iteration, 1)
        self.assertEqual(resumed.alg.stage.stats.attempts, [12, 0])
        self.assertEqual(resumed.alg.best_balanced, .42)
        self.assertEqual(resumed.alg.v31_source, a.v31_source)
        self.assertEqual(resumed.alg.optimizer.param_groups[0]["lr"], 2.e-5)
        torch.testing.assert_close(resumed.alg.replay.state_dict(), a.replay.state_dict())
        torch.testing.assert_close(resumed.alg.optimizer.state_dict(), a.optimizer.state_dict())
        resumed.learn(1)
        self.assertEqual(resumed.current_learning_iteration, 2)

    def test_missing_pool_and_baseline(self):
        path, state = self.source()
        with self.assertRaisesRegex(ValueError, "post-warmup"):
            check_source(dict(state, successful_motion_replay={}))
        with self.assertRaisesRegex(ValueError, "post-warmup"):
            check_source(dict(state, critic_warmup_state={"iterations": 300, "completed": 299}))
        with self.assertRaisesRegex(ValueError, "V3.2 resume"):
            configure_v32(None, NS(algorithm=None), resume=path)
        del state["transition_state"]["gait"]
        torch.save(state, path)
        a = self.runner(path).alg
        self.assertFalse(a.in_critic_warmup)
        self.assertEqual(a.stage.baseline_remaining, 50)
        for _ in range(50):
            a.stage.gait.rows[-1].fill_(1.)
            a.stage.metrics()
        self.assertEqual(a.stage.baseline_remaining, 0)
        self.assertTrue((a.stage.gait.baseline == 50).all())

    def test_walk_weights_denominator_and_uniform(self):
        cfg = WalkBCCfg()
        command = torch.tensor([[1.1, 0, 1], [1., 0, 0], [0., 0, 0], [.4, .1, -.35],
                                [1., -.4, 0], [.9, 0, .1], [-.5, 0, 0], [0, 0, 1.]])
        scene = walk_scene(command, torch.tensor([1, 2, 0, 0, 0, 0, 0, 0]), cfg)
        self.assertEqual(scene.tolist(), [0, 0, 1, 2, 2, 3, 3, 3])
        error = torch.arange(1., 9., requires_grad=True)
        valid = torch.tensor([1., 1., 1., 1., 1., 0., 0., 1.])
        loss = walk_loss(error, valid, scene, cfg.weights("cpu"))
        self.assertAlmostEqual(loss.item(), (1 + 2 + 3 + 1 + 1.25 + 4) / 6, places=6)
        torch.testing.assert_close(torch.autograd.grad(loss, error)[0],
                                   torch.tensor([1, 1, 1, .25, .25, 0, 0, .5]) / 6)
        self.assertEqual(walk_loss(error, valid * 0, scene, cfg.weights("cpu")).item(), 0.)
        cfg.uniform = True
        torch.testing.assert_close(walk_loss(error, valid, scene, cfg.weights("cpu")), error[valid.bool()].mean())


if __name__ == "__main__":
    unittest.main()
