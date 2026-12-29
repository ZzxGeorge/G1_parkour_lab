"""CPU integration for the V3.2.1 -> V3.3-A.1 handoff and standalone continuation."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v321_checkpoint as v321
from scripts.tests import test_v32_ppo as v32
from instinct_rl.algorithms import ComposableV33A1PPO
from instinct_rl.composable_parkour.v32_checkpoint import configure_v33a1
from instinct_rl.composable_parkour.v33a1_stage3 import V33A1Settings, V33A1State


class V33A1CheckpointTests(unittest.TestCase):
    setUp = v32.V32PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.cache = v32.build_cache(v32.G1_JOINT_ORDER, v32.LINKS)

    def runner(self, path, resume=False):
        cfg = v32.settings(v3=V33A1Settings(), group_fractions=(.4, .3, .3))
        agent = NS(algorithm=NS(**dict.fromkeys(ComposableV33A1PPO.switches)))
        if not resume:
            agent.algorithm.learning_rate = 1.e-5
            cfg.v3.drift.weights = (.18, .28)
        configure_v33a1(cfg, agent, source=None if resume else path, resume=path if resume else None)
        self.assertEqual(cfg.v3.drift.weights, (.18, .28))
        self.assertEqual(cfg.v3.commands.yaw_full_scale_probability, .2)
        self.assertEqual(cfg.v3.replay_augmentation_probability, .8)
        self.assertEqual(cfg.v3.commands.core_probs["hold"], .4)
        self.assertEqual(cfg.v3.walk_bc.fast_turn, .2)
        self.assertEqual(cfg.v3.trigger_m, (.58, .2))
        self.assertEqual(cfg.scene.motion_reference.motion_buffers["mirror"].group_fractions, (.4, .3, .3))
        self.assertEqual(cfg.fusion_rewards["feet_slide"]["weight"], -.3)
        cache = self.cache

        class Scene(v32.old.V31Scene):
            def __init__(self):
                super().__init__()
                self.group = v32.fixed_groups(torch.arange(self.num_envs), cfg.group_fractions)
                buf = NS(sample_group=self.group, cache=cache, link_of_interests=v32.LINKS)
                self.transition = V33A1State(buf, cfg, .02, None, torch.zeros(self.num_envs),
                                             NS(), v32.environment_options(cfg))

        with patch.dict(v32.old.run.__globals__, {"JointScene": Scene}):
            runner = v32.old.run(self.folder, class_name="ComposableV33A1PPO", **vars(agent.algorithm))
        runner.load(path, finetune_from_v321=not resume)
        self.assertFalse(runner.alg.in_critic_warmup)
        self.assertEqual(runner.alg.learning_rate, 1.e-5)
        self.assertTrue(all(group["lr"] == 1.e-5 for group in runner.alg.optimizer.param_groups))
        self.assertEqual(runner.alg.stage.stats.levels.tolist(), [1, 2])
        return runner

    def test_migrate_preserving_anchors_moments_and_replay(self):
        # Start with a real compact checkpoint, including Adam, both teachers and AMP.
        v31_path, _ = v32.V32PolicyTests.source(self)
        v32.V32PolicyTests.runner(self, v31_path).learn(1)
        v321.V321CheckpointTests.runner(self, self.folder / "model_1.pt").learn(1)
        src = torch.load(self.folder / "model_1.pt", weights_only=True)
        src.update(iter=8000, best_balanced=.78)
        src["transition_state"]["attempts"] = [12, 18]
        commands = src["joint_config"]["env"]["v3"]["commands"]
        del commands["yaw_full_scale_probability"]
        commands["yaw_atom_probability"] = .1
        path = self.folder / "model_8000.pt"
        torch.save(src, path)
        with self.assertRaisesRegex(ValueError, "V3.3-A.1 resume"):
            configure_v33a1(None, NS(algorithm=None), resume=path)
        runner = self.runner(path)
        alg = runner.alg
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertEqual(alg.stage.stats.attempts, [0, 0])
        self.assertEqual(alg.best_balanced, 0.)
        self.assertEqual(alg.v321_source, {"path": str(path.resolve()), "iteration": 8000})
        saved = alg.state_dict()
        self.assertEqual(saved["stage3_v33a1_version"], 1)
        self.assertNotIn("stage3_v321_version", saved)
        for key in ("v31_source", "v32_source"):
            self.assertEqual(saved[key], src[key])
        for key in ("model_state_dict", "fusion_teacher", "fusion_discriminator", "fusion_disc_optimizer",
                    "action_keep_reference", "successful_motion_replay"):
            torch.testing.assert_close(saved[key], src[key])
        torch.testing.assert_close(saved["optimizer_state_dict"]["state"], src["optimizer_state_dict"]["state"])
        for name in ("policy", "critic"):
            torch.testing.assert_close(runner.normalizers[name].state_dict(), src[name + "_normalizer_state_dict"])

        alg.stage.stats.attempts[0] = 7
        alg.best_balanced = .45
        runner.learn(1)
        self.assertTrue(any(not torch.equal(v, src["model_state_dict"][k])
                            for k, v in alg.actor_critic.state_dict().items() if k.startswith("actor.")))
        path.unlink()
        resumed = self.runner(self.folder / "model_1.pt", resume=True)
        self.assertEqual(resumed.current_learning_iteration, 1)
        self.assertEqual(resumed.alg.best_balanced, .45)
        self.assertEqual(resumed.alg.stage.stats.attempts, [7, 0])
        self.assertEqual(resumed.alg.v321_source, alg.v321_source)
        torch.testing.assert_close(resumed.alg.optimizer.state_dict(), alg.optimizer.state_dict())
        torch.testing.assert_close(resumed.alg.replay.state_dict(), src["successful_motion_replay"])


if __name__ == "__main__":
    unittest.main()
