"""Exercise the real V3.2 -> V3.2.1 transfer and self-contained resume without Isaac Sim."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v32_ppo as v32
from instinct_rl.algorithms import ComposableV321PPO
from instinct_rl.composable_parkour.v32_checkpoint import check_source, configure_v321
from instinct_rl.composable_parkour.v321_stage3 import V321Settings, V321State


class V321CheckpointTests(unittest.TestCase):
    setUp = v32.V32PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.cache = v32.build_cache(v32.G1_JOINT_ORDER, v32.LINKS)

    def runner(self, path, resume=False):
        cfg = v32.settings(v3=V321Settings(), group_fractions=(.4, .3, .3))
        agent = NS(algorithm=NS(**dict.fromkeys(ComposableV321PPO.switches)))
        if not resume:
            cfg.v3.commands.core_probs.update(hold=.4, stop=.1)
            cfg.v3.replay_augmentation_probability = .8
            cfg.v3.up_core_grace_s = .8
            agent.algorithm.learning_rate = 3.e-5
        configure_v321(cfg, agent, source=None if resume else path, resume=path if resume else None,
                       overrides=("env.v3.up_core_grace_s=.8", "agent.algorithm.learning_rate=3e-5"))
        self.assertEqual(cfg.v3.up_core_grace_s, .8)
        self.assertEqual(cfg.v3.trigger_m, (.58, .2))
        self.assertEqual(cfg.v3.loco.repeat_fraction, .15)
        self.assertEqual(cfg.v3.walk_bc.fast_turn, .2)
        self.assertEqual(cfg.v3.replay_augmentation_probability, .8)
        self.assertEqual(len(cfg.v3.commands.core_probs), 9)
        self.assertEqual(cfg.v3.commands.core_probs["hold"], .4)
        self.assertEqual(cfg.fusion_rewards["feet_slide"]["weight"], -.3)
        cache = self.cache

        class Scene(v32.old.V31Scene):
            def __init__(self):
                super().__init__()
                self.group = v32.fixed_groups(torch.arange(self.num_envs), cfg.group_fractions)
                buf = NS(sample_group=self.group, cache=cache, link_of_interests=v32.LINKS)
                self.transition = V321State(buf, cfg, .02, None, torch.zeros(self.num_envs),
                                            NS(), v32.environment_options(cfg))

            def reset(self):
                self.reset_levels = self.transition.stats.levels.tolist()
                return super().reset()

            def get_observations(self):
                raw, info = super().get_observations()
                raw[:, 527:530] = torch.tensor([.6, -.14, -1.57])
                info["observations"]["v3_state"][:, :3] = torch.tensor([.8, .2, 1.57])
                return raw, info

        with patch.dict(v32.old.run.__globals__, {"JointScene": Scene}):
            runner = v32.old.run(self.folder, class_name="ComposableV321PPO", **vars(agent.algorithm))
        runner.load(path, finetune_from_v32=not resume)
        self.assertEqual(runner.env.reset_levels, [1, 2])
        return runner

    def test_resume_yaw_probability_and_explicit_override(self):
        path = self.folder / "yaw.pt"
        for field, value, expected in (("yaw_atom_probability", .10, .20),
                                       ("yaw_full_scale_probability", .08, .08)):
            env = {"v3": {"commands": {field: value}}}
            torch.save(dict(stage3_v321_version=1, iter=100, joint_config=dict(env=env, algorithm={}),
                            fusion_contract=dict(rewards={})), path)
            for args in ((), ("env.v3.commands.yaw_full_scale_probability=0.05",)):
                cfg = v32.settings(v3=V321Settings())
                configure_v321(cfg, NS(algorithm=NS()), resume=path, overrides=args)
                self.assertEqual(cfg.v3.commands.yaw_full_scale_probability, .05 if args else expected)

    def test_transfer_update_and_standalone_resume(self):
        v31_path, _ = v32.V32PolicyTests.source(self)
        v32.V32PolicyTests.runner(self, v31_path).learn(1)
        path = self.folder / "v32.pt"
        src = torch.load(self.folder / "model_1.pt", weights_only=True)
        src.update(iter=512, best_balanced=.7)
        src["transition_state"].update(attempts=[12, 8], windows=[2, 4])
        torch.save(src, path)
        with self.assertRaisesRegex(ValueError, "V3.2.1 resume"):
            configure_v321(None, NS(algorithm=None), resume=path)
        with self.assertRaisesRegex(ValueError, "post-warmup"):
            check_source(dict(src, successful_motion_replay={}), "v32")

        runner = self.runner(path)
        alg = runner.alg
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertFalse(alg.in_critic_warmup)
        self.assertEqual(alg.v31_source, src["v31_source"])
        self.assertEqual(alg.v32_source, {"path": str(path.resolve()), "iteration": 512})
        self.assertEqual(alg.stage.stats.attempts, [0, 0])
        self.assertEqual(alg.stage.stats.windows, [0, 0])
        self.assertEqual(alg.best_balanced, 0.)
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], 3.e-5)
        torch.testing.assert_close(alg.stage.gait.baseline, src["transition_state"]["gait"]["baseline"])
        saved = alg.state_dict()
        self.assertEqual(saved["stage3_v321_version"], 1)
        self.assertNotIn("stage3_v32_version", saved)
        for key in ("model_state_dict", "fusion_teacher", "fusion_discriminator", "fusion_disc_optimizer",
                    "action_keep_reference", "successful_motion_replay"):
            torch.testing.assert_close(saved[key], src[key])
        torch.testing.assert_close(saved["optimizer_state_dict"]["state"], src["optimizer_state_dict"]["state"])
        for name in ("policy", "critic"):
            torch.testing.assert_close(runner.normalizers[name].state_dict(), src[name + "_normalizer_state_dict"])

        alg.stage.stats.attempts[0] = 7
        alg.best_balanced = .45
        runner.learn(1)
        raw = runner.env.record[0]
        torch.testing.assert_close(alg.storage.observations[0], alg.reference_normalizer(raw))
        valid = alg.storage.keep_weights[0, :, 1].bool()
        self.assertEqual(set(alg.groups[valid].tolist()), {1, 2})
        target = raw[valid]
        target[:, 527:530] = torch.tensor([.8, 0., 0.])
        expected = alg.reference_policy.act_inference(alg.reference_normalizer(target))
        torch.testing.assert_close(alg.storage.keep_actions[0, valid], expected)
        self.assertTrue(any(not torch.equal(v, src["model_state_dict"][k])
                            for k, v in alg.actor_critic.state_dict().items() if k.startswith("actor.")))
        path.unlink()  # Resume must use embedded weights and config, never reopen V3.2.
        checkpoint = self.folder / "model_1.pt"
        resumed = self.runner(checkpoint, resume=True)
        player = v32.old.load_height_policy(checkpoint)
        torch.testing.assert_close(torch.from_numpy(player(raw[0].numpy())), resumed.get_inference_policy()(raw)[0])
        self.assertEqual(resumed.current_learning_iteration, 1)
        self.assertEqual(resumed.alg.best_balanced, .45)
        self.assertEqual(resumed.alg.stage.stats.attempts, [7, 0])
        self.assertEqual(resumed.alg.v32_source, alg.v32_source)
        torch.testing.assert_close(resumed.alg.optimizer.state_dict(), alg.optimizer.state_dict())
        torch.testing.assert_close(resumed.alg.replay.state_dict(), src["successful_motion_replay"])


if __name__ == "__main__":
    unittest.main()
