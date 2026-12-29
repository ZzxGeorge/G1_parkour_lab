"""B -> C.2 transfer, isolated resume and parser checks without Kit."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.instinct_rl import cli_args
from scripts.tests import test_v32_ppo as v32
from scripts.tests import test_v33b_checkpoint as b
from instinct_rl.algorithms import ComposableV33C2PPO
from instinct_rl.composable_parkour.v32_checkpoint import _bind_reference, configure_v33c2


class V33C2CheckpointTests(unittest.TestCase):
    setUp = v32.V32PolicyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.cache = v32.build_cache(v32.G1_JOINT_ORDER, v32.LINKS)

    def source_b(self):
        a1, _ = b.V33BCheckpointTests.source_a1(self)
        b.V33BCheckpointTests.runner(self, a1).learn(1)
        src = torch.load(self.folder / "model_1.pt", weights_only=True)
        src.update(iter=2500, best_balanced=.72)
        src["transition_state"]["attempts"] = [71, 12]
        src["transition_state"]["height"].update(levels=[2, 1], attempts=[17, 28], streak=[0, 1], dwell=[111, 78])
        path = self.folder / "model_2500.pt"
        torch.save(src, path)
        return path, src

    def runner(self, path, resume=False):
        from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings, V33C2State

        cfg = v32.settings(v3=V33C2Settings(), group_fractions=(.4, .3, .3))
        agent = NS(algorithm=NS(**dict.fromkeys(ComposableV33C2PPO.switches)))
        if not resume:
            agent.algorithm.learning_rate = 1.e-5
            cfg.v3.size.min_iterations = 109
            cfg.v3.drift.min_vx = .32
        configure_v33c2(cfg, agent, source=None if resume else path, resume=path if resume else None,
                        overrides=() if resume else ("env.v3.drift.min_vx=.32",))
        self.assertEqual(cfg.v3.drift.min_vx, .32)
        self.assertEqual(cfg.v3.size.min_iterations, 109)
        self.assertEqual(cfg.v3.height.min_iterations, 123)
        self.assertEqual(cfg.v3.commands.core_probs["hold"], .4)
        self.assertEqual(cfg.v3.replay_augmentation_probability, .8)
        self.assertEqual(cfg.fusion_rewards["feet_slide"]["weight"], -.3)
        cache = self.cache

        class Scene(v32.old.V31Scene):
            def __init__(self):
                super().__init__()
                self.group = v32.fixed_groups(torch.arange(self.num_envs), cfg.group_fractions)
                extent = torch.full((self.num_envs,), 3.)
                buf = NS(sample_group=self.group, cache=cache, link_of_interests=v32.LINKS,
                         terrain=NS(depth=extent, span=extent))
                self.transition = V33C2State(buf, cfg, .02, None, torch.zeros(self.num_envs),
                                            NS(), v32.environment_options(cfg))
                self.first_levels = (self.transition.stats.levels.tolist(), buf.heights.levels.copy(),
                                     buf.sizes.levels.copy())

        with patch.dict(v32.old.run.__globals__, {"JointScene": Scene}):
            runner = v32.old.run(self.folder, class_name="ComposableV33C2PPO", **vars(agent.algorithm))
        self.assertEqual(runner.env.first_levels, ([1, 2], [2, 1], [1, 2] if resume else [0, 0]))
        runner.load(path, finetune_from_v33b=not resume)
        self.assertFalse(runner.alg.in_critic_warmup)
        self.assertTrue(all(group["lr"] == 1.e-5 for group in runner.alg.optimizer.param_groups))
        return runner

    def test_transfer_updates_and_resume(self):
        path, src = self.source_b()
        with self.assertRaisesRegex(ValueError, "V3.3-C.2 resume"):
            configure_v33c2(None, NS(algorithm=None), resume=path)
        runner = self.runner(path)
        alg = runner.alg
        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertEqual(alg.best_balanced, 0.)
        self.assertEqual(alg.v33b_source, {"path": str(path.resolve()), "iteration": 2500})
        saved = alg.state_dict()
        self.assertEqual(saved["stage3_v33c2_version"], 1)
        self.assertNotIn("stage3_v33b_version", saved)
        for key in ("model_state_dict", "fusion_teacher", "fusion_discriminator", "fusion_disc_optimizer",
                    "action_keep_reference", "successful_motion_replay"):
            torch.testing.assert_close(saved[key], src[key])
        torch.testing.assert_close(saved["optimizer_state_dict"]["state"], src["optimizer_state_dict"]["state"])
        for name in ("policy", "critic"):
            torch.testing.assert_close(runner.normalizers[name].state_dict(), src[name + "_normalizer_state_dict"])
        transition = saved["transition_state"]
        torch.testing.assert_close(transition["gait"]["baseline"], src["transition_state"]["gait"]["baseline"])
        self.assertEqual(transition["attempts"], [0, 0])
        self.assertEqual(transition["height"]["levels"], [2, 1])
        for key in ("height", "size"):
            for counter in ("attempts", "streak", "dwell"):
                self.assertEqual(transition[key][counter], [0, 0])
        course = alg.stage.sizes
        state = course.state_dict()
        state.update(levels=[1, 2], attempts=[37, 10], successes=[23, 4], streak=[1, 0], dwell=[96, 11])
        course.load_state_dict(state)
        runner.learn(1)
        path.unlink()
        checkpoint = self.folder / "model_1.pt"
        resume = self.runner(checkpoint, resume=True)
        self.assertEqual(resume.current_learning_iteration, 1)
        self.assertEqual(resume.alg.stage.sizes.state_dict(), course.state_dict())
        self.assertEqual(resume.alg.stage.heights.state_dict(), alg.stage.heights.state_dict())
        self.assertEqual(resume.alg.v33b_source, alg.v33b_source)
        torch.testing.assert_close(resume.alg.optimizer.state_dict(), alg.optimizer.state_dict())
        torch.testing.assert_close(resume.alg.replay.state_dict(), src["successful_motion_replay"])
        playback = v32.old.load_height_policy(checkpoint)
        self.assertEqual(playback.max_forward, 1.2)
        self.assertEqual(playback(torch.zeros(995).numpy()).shape, (29,))

    def test_ik_relocation(self):
        path, src = self.source_b()
        ref = b.V33BSettings().reference
        old, new = self.folder / "a.npz", self.folder / "b.npz"
        old.write_bytes(b"IK bank")
        ref.ik_path = str(old)
        _bind_reference(ref)
        src["joint_config"]["env"]["v3"]["reference"] = vars(ref)
        torch.save(src, path)
        old.rename(new)
        cfg = v32.settings(v3=b.V33BSettings(), group_fractions=(.4, .3, .3))
        cfg.v3.reference.ik_path = str(new)
        kwargs = dict(source=path, overrides=(f"env.v3.reference.ik_path={new}",))
        agent = NS(algorithm=NS(**dict.fromkeys(ComposableV33C2PPO.switches)))
        configure_v33c2(cfg, agent, **kwargs)
        self.assertEqual(cfg.v3.reference.ik_sha256, ref.ik_sha256)
        self.assertEqual(cfg.v3.reference.ik_path, str(new.resolve()))
        new.write_bytes(b"wrong IK bank")
        with self.assertRaisesRegex(ValueError, "cache differs"):
            configure_v33c2(cfg, agent, **kwargs)


class C2CliTests(unittest.TestCase):
    def test_task_and_paths(self):
        class Parsed(Exception):
            pass

        def stop(args):
            raise Parsed(args)

        stop.add_app_launcher_args = lambda parser: None
        train = str(Path(cli_args.__file__).with_name("train.py"))
        task = "Instinct-Composable-Stage3-V33C2-PPO-995D-G1-v0"
        flags = ["--finetune_from_v33b", "model_2500.pt"]
        with patch.dict(sys.modules, {"isaaclab.app": NS(AppLauncher=stop), "cli_args": cli_args}):
            for params in (flags, ["--resume"]):
                with patch.object(sys, "argv", [train, "--task", task, *params]), self.assertRaises(Parsed):
                    runpy.run_path(train)
            for params in ([], [*flags, "--resume"], ["--finetune_from_v33a1", "model_2000.pt"]):
                with patch.object(sys, "argv", [train, "--task", task, *params]), \
                        redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runpy.run_path(train)
        self.assertEqual(cli_args.override_suffix(["env.v3.reference.up_mode=support_ik",
                                                   "env.v3.reference.ik_path=/root/climb58_up_ik.npz",
                                                   r"env.file=C:\data\bank.npz", "env.v3.size.fixed_levels=[2,2]"]),
                         "_up_mode-support_ik_fixed_levels-[2,2]")
