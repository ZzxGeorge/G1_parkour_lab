"""CPU lifecycle using a complete miniature A.1 checkpoint, without Kit or IK at inference."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v33a1_checkpoint as a1
from scripts.tests import test_v32_ppo as v32
from instinct_rl.algorithms import ComposableV33BPPO
from instinct_rl.composable_parkour.v32_checkpoint import _bind_reference, configure_v33b
from instinct_rl.composable_parkour.v33b_stage3 import V33BSettings, V33BState


class V33BCheckpointTests(unittest.TestCase):
    setUp = v32.V32PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.cache = v32.build_cache(v32.G1_JOINT_ORDER, v32.LINKS)

    def source_a1(self):
        path, _ = v32.V32PolicyTests.source(self)
        v32.V32PolicyTests.runner(self, path).learn(1)
        model = self.folder / "model_1.pt"
        a1.v321.V321CheckpointTests.runner(self, model).learn(1)
        state = torch.load(model, weights_only=True)
        state["joint_config"]["env"]["v3"]["commands"]["yaw_full_scale_probability"] = .2
        torch.save(state, model)
        a1.V33A1CheckpointTests.runner(self, model).learn(1)
        state = torch.load(model, weights_only=True)
        state.update(iter=2000, best_balanced=.62)
        state["transition_state"]["attempts"] = [32, 87]
        path = self.folder / "model_2000.pt"
        torch.save(state, path)
        return path, state

    def runner(self, path, resume=False):
        cfg = v32.settings(v3=V33BSettings(), group_fractions=(.4, .3, .3))
        agent = NS(algorithm=NS(**dict.fromkeys(ComposableV33BPPO.switches)))
        if not resume:
            agent.algorithm.learning_rate = 1.7e-5
            cfg.v3.reference.up_mode = "support_linear"
            cfg.v3.height.min_iterations = 123
            cfg.v3.drift.min_vx = .42
        configure_v33b(cfg, agent, source=None if resume else path, resume=path if resume else None,
                       overrides=() if resume else ("env.v3.drift.min_vx=.42",))
        self.assertEqual(cfg.v3.drift.weights, (.18, .28))
        self.assertEqual(cfg.v3.drift.min_vx, .42)
        self.assertEqual(cfg.v3.reference.up_mode, "support_linear")
        self.assertEqual(cfg.v3.height.min_iterations, 123)
        self.assertEqual(cfg.v3.commands.core_probs["hold"], .4)
        self.assertEqual(cfg.v3.replay_augmentation_probability, .8)
        self.assertEqual(cfg.fusion_rewards["feet_slide"]["weight"], -.3)
        self.assertEqual(cfg.height_initial_levels, (2, 1) if resume else (0, 0))
        cache = self.cache

        class Scene(v32.old.V31Scene):
            def __init__(self):
                super().__init__()
                self.group = v32.fixed_groups(torch.arange(self.num_envs), cfg.group_fractions)
                buf = NS(sample_group=self.group, cache=cache, link_of_interests=v32.LINKS)
                self.transition = V33BState(buf, cfg, .02, None, torch.zeros(self.num_envs),
                                           NS(), v32.environment_options(cfg))
                self.first_levels = tuple(buf.heights.levels)

        with patch.dict(v32.old.run.__globals__, {"JointScene": Scene}):
            runner = v32.old.run(self.folder, class_name="ComposableV33BPPO", **vars(agent.algorithm))
        self.assertEqual(runner.env.first_levels, cfg.height_initial_levels)
        runner.load(path, finetune_from_v33a1=not resume)
        self.assertFalse(runner.alg.in_critic_warmup)
        self.assertTrue(all(group["lr"] == 1.7e-5 for group in runner.alg.optimizer.param_groups))
        self.assertEqual(runner.alg.stage.stats.levels.tolist(), [1, 2])
        return runner

    def test_transfer_update_resume_and_deployment(self):
        path, src = self.source_a1()
        with self.assertRaisesRegex(ValueError, "V3.3-B resume"):
            configure_v33b(None, NS(algorithm=None), resume=path)
        runner = self.runner(path)
        alg = runner.alg
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertEqual(alg.stage.stats.attempts, [0, 0])
        self.assertEqual(alg.best_balanced, 0.)
        self.assertEqual(alg.v33a1_source, {"path": str(path.resolve()), "iteration": 2000})
        saved = alg.state_dict()
        self.assertEqual(saved["stage3_v33b_version"], 1)
        self.assertNotIn("stage3_v33a1_version", saved)
        for key in ("model_state_dict", "fusion_teacher", "fusion_discriminator", "fusion_disc_optimizer",
                    "action_keep_reference", "successful_motion_replay"):
            torch.testing.assert_close(saved[key], src[key])
        torch.testing.assert_close(saved["optimizer_state_dict"]["state"], src["optimizer_state_dict"]["state"])
        for name in ("policy", "critic"):
            torch.testing.assert_close(runner.normalizers[name].state_dict(), src[name + "_normalizer_state_dict"])
        h = alg.stage.heights
        state = h.state_dict()
        state.update(levels=[2, 1], attempts=[5, 18], successes=[3, 15], streak=[0, 1], dwell=[6, 62])
        h.load_state_dict(state)
        alg.best_balanced = .63
        runner.learn(1)
        path.unlink()
        checkpoint = self.folder / "model_1.pt"
        resumed = self.runner(checkpoint, resume=True)
        self.assertEqual(resumed.current_learning_iteration, 1)
        self.assertEqual(resumed.alg.stage.heights.state_dict(), h.state_dict())
        self.assertEqual(resumed.alg.v33a1_source, alg.v33a1_source)
        self.assertEqual(resumed.alg.best_balanced, .63)
        torch.testing.assert_close(resumed.alg.optimizer.state_dict(), alg.optimizer.state_dict())
        torch.testing.assert_close(resumed.alg.replay.state_dict(), src["successful_motion_replay"])
        policy = v32.old.load_height_policy(checkpoint)
        self.assertEqual(policy.max_forward, 1.2)
        self.assertEqual(policy(torch.zeros(995).numpy()).shape, (29,))

    def test_resume_relocated_ik_requires_identical_content(self):
        ref = V33BSettings().reference
        old, new = self.folder / "original.npz", self.folder / "relocated.npz"
        old.write_bytes(b"offline IK table")
        ref.ik_path = str(old)
        _bind_reference(ref)
        env = {"v3": {"reference": vars(ref)}}
        path = self.folder / "model_500.pt"
        torch.save(dict(stage3_v33b_version=1, iter=500, joint_config=dict(env=env, algorithm={}),
                        transition_state={"height": {"levels": [1, 0]}}, fusion_contract=dict(rewards={})), path)
        old.rename(new)
        cfg = v32.settings(v3=V33BSettings(), group_fractions=(.4, .3, .3))
        cfg.v3.reference.ik_path = str(new)
        options = dict(resume=path, overrides=(f"env.v3.reference.ik_path={new}",))
        configure_v33b(cfg, NS(algorithm=NS()), **options)
        self.assertEqual(cfg.v3.reference.ik_path, str(new.resolve()))
        self.assertEqual(cfg.v3.reference.ik_sha256, ref.ik_sha256)
        new.write_bytes(b"a different table")
        with self.assertRaisesRegex(ValueError, "cache differs"):
            configure_v33b(cfg, NS(algorithm=NS()), **options)
