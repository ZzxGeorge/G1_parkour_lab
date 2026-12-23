"""Fusion-only switch, real reward factories and learner round trips without Kit."""

import contextlib
from copy import deepcopy
import inspect
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.instinct_rl import cli_args, eval_amp_fusion as ev
from scripts.tests.test_amp_fusion_env import LOCO, rewards
from scripts.tests.test_amp_fusion_learner import FusionFixture, OnPolicyRunner, fusion_config, rollout
from scripts.tests.test_fusion_step_rewards import ROBOT, SENSOR, _scene
from scripts.tools.compare_tienkung_rewards import definitions, g1_config
from instinct_rl.amp_fusion.metrics import STEP_TERMS, _step_rows, _step_stats


G1 = LOCO / "config/g1"
FEET = definitions(G1 / "omni_loco_amp_env_cfg.py", {"_feet"},
                   SceneEntityCfg=lambda name, **kw: NS(name=name, **kw))._feet
with patch.dict(sys.modules, {
    "isaaclab.managers": NS(RewardTermCfg=NS),
    "instinctlab.tasks.locomotion.mdp": NS(fusion_rewards=rewards),
    "fixture.omni_loco_amp_env_cfg": NS(_feet=FEET),
}):
    tune = NS(**runpy.run_path(str(G1 / "fusion_step_tune.py"), run_name="fixture.tune"))


def base_rewards():
    # Execute the actual two reward configurations, replacing only the Kit term types.
    class Term(NS):
        def replace(self, **kw):
            return Term(**{**vars(self), **kw})

    parent = g1_config()
    for name in ("feet_slide", "foot_clearance_reward"):
        setattr(parent, name, Term(**vars(getattr(parent, name))))
    child = definitions(G1 / "omni_loco_amp_fusion_env_cfg.py", {"FusionRewardsCfg"},
                        G1OmniLocoAmpRewardsCfg=parent, configclass=lambda cls: cls,
                        fusion_rewards=rewards, RewTerm=Term, _feet=FEET).FusionRewardsCfg
    terms = {k: deepcopy(v) for cls in (parent, child) for k, v in vars(cls).items() if hasattr(v, "weight")}
    for term in terms.values():
        if not hasattr(term, "params"):
            term.params = {}
    return NS(**terms)


class StepFixture(FusionFixture):
    """Keep the existing synthetic vector env and add genuine step terms on synthetic feet."""

    def __init__(self, checkpoint=None):
        super().__init__()
        env = self.unwrapped
        env.cfg.rewards = base_rewards()
        self.extra = {}
        if checkpoint:
            tune.enable_step_tune(env.cfg, checkpoint=checkpoint)
            self.feet, self.robot, _ = _scene([(0., 0., 0.)] * self.num_envs)
            self.feet.command_manager = env.command_manager
            env.amp_first_action = torch.zeros(self.num_envs, dtype=torch.bool)
            for key in STEP_TERMS:
                term = getattr(env.cfg.rewards, key)
                term.params["sensor_cfg"].body_ids = SENSOR.body_ids
                if "asset_cfg" in term.params:
                    term.params["asset_cfg"].body_ids = ROBOT.body_ids
                self.extra[key] = term
        names = [k for k, v in vars(env.cfg.rewards).items() if v is not None]
        env.reward_manager = NS(active_terms=names, _step_reward=torch.zeros(self.num_envs, len(names)))

    def step(self, action):
        env = self.unwrapped
        delta = torch.zeros(self.num_envs)
        if self.extra:
            self.feet.fusion_step_diagnostics = env.fusion_step_diagnostics
            cmd = self.term.vel_command_b
            self.robot.root_lin_vel_w[:, :2] = cmd[:, :2]
            self.robot.root_ang_vel_w[:, 2] = cmd[:, 2]
            self.robot.body_link_vel_w[:, 2, 5] = 1.
            for key, term in self.extra.items():
                rate = term.weight * term.func(self.feet, **term.params)
                env.reward_manager._step_reward[:, env.reward_manager.active_terms.index(key)] = rate
                delta += env.step_dt * rate
        obs, reward, done, info = super().step(action)
        return obs, reward + delta, done, info


class StepTuneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_flag_rejects_foreign_tasks_before_launch(self):
        class Parsed(Exception):
            pass

        def stop(args):
            raise Parsed(args)

        stop.add_app_launcher_args = lambda p: None
        with patch.dict(sys.modules, {"isaaclab.app": NS(AppLauncher=stop), "cli_args": cli_args}):
            train = str(Path(ev.__file__).with_name("train.py"))
            for task in (ev.AMP, ev.FUSION, ev.AMP.replace("-Play", ""), "other"):
                with patch.object(sys, "argv", ["train.py", "--task", task, "--fusion_step_tune"]), \
                        contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    runpy.run_path(train)
                self.assertIn("--fusion_step_tune requires", err.getvalue())
            task = ev.FUSION.replace("-Play", "")
            for flags in ([], ["--fusion_step_tune"], ["--fusion_step_tune", "--fusion_spin_weight", "-0.08"]):
                with patch.object(sys, "argv", [train, "--task", task, *flags]), self.assertRaises(Parsed) as caught:
                    runpy.run_path(train)
                self.assertEqual(caught.exception.args[0].fusion_step_tune, bool(flags))

    def test_config_signature_selectors_and_no_mutation(self):
        shared = base_rewards()
        self.assertEqual(len(vars(shared)), 27)
        shared.track_ang_vel_z_exp.params["std"] = .44
        a, b = NS(rewards=shared), NS(rewards=shared)
        tune.enable_step_tune(a)
        self.assertEqual(set(vars(a.rewards)) - set(vars(shared)), set(STEP_TERMS))
        self.assertEqual(a.rewards.track_ang_vel_z_exp.params["std"], .44)
        self.assertEqual(a.rewards.feet_slide.weight, -.30)
        self.assertEqual(a.rewards.foot_clearance.params["target_height"], .10)
        self.assertEqual(a.rewards.foot_clearance_reward.weight, 0.)
        entities = []
        for key, weight in zip(STEP_TERMS, (-.12, .20, -1.)):
            term = getattr(a.rewards, key)
            self.assertEqual(term.weight, weight)
            self.assertEqual(set(inspect.signature(term.func).parameters) - {"env"}, set(term.params))
            for k, v in term.params.items():
                if k.endswith("_cfg"):
                    entities.append(v)
                    self.assertEqual(v.name, "robot" if k == "asset_cfg" else "contact_forces")
                    self.assertTrue(v.preserve_order)
                    self.assertEqual(v.body_names, ev.FEET)
                else:
                    self.assertIsInstance(v, (str, float, tuple))
        self.assertEqual(len({id(v) for v in entities}), 5)
        a.rewards.feet_slide.weight = -1.
        entities[0].body_names.clear()
        self.assertFalse(hasattr(b.rewards, STEP_TERMS[0]))
        self.assertEqual(b.rewards.feet_slide.weight, -.30)
        tune.enable_step_tune(b, spin_weight=-.08)
        self.assertEqual(b.rewards.loaded_foot_spin.weight, -.08)
        self.assertEqual(b.rewards.loaded_foot_spin.params["sensor_cfg"].body_names, ev.FEET)
        self.assertFalse(hasattr(base_rewards(), STEP_TERMS[0]))
        with self.assertRaisesRegex(ValueError, "already configured"):
            tune.enable_step_tune(b)

    def test_pre_clearance_checkpoint_and_hydra_override(self):
        base = base_rewards()
        old = {k: {"weight": v.weight, "params": {}} for k, v in vars(base).items() if k != "foot_clearance"}
        old["feet_slide"]["weight"] = -.25
        old["track_ang_vel_z_exp"]["params"] = {"std": .6}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_1.pt"
            torch.save(dict(fusion_method="g1_amp_fusion_v1", fusion_contract={"rewards": old}), path)
            a = NS(rewards=base)
            tune.enable_step_tune(a, checkpoint=path)
            self.assertEqual(a.rewards.feet_slide.weight, -.25)
            self.assertEqual(a.rewards.track_ang_vel_z_exp.params["std"], .6)
            self.assertIsNone(a.rewards.foot_clearance)
            b = NS(rewards=base)
            tune.enable_step_tune(b, checkpoint=path, overrides=["env.rewards.feet_slide.weight=-0.30"])
            self.assertEqual(b.rewards.feet_slide.weight, -.30)
            self.assertIsNotNone(base.foot_clearance)
            base.foot_clearance_reward.weight = .5
            with self.assertRaisesRegex(ValueError, "foot_clearance_reward"):
                tune.enable_step_tune(NS(rewards=base))

    def test_read_only_play_probe_and_training_stats(self):
        env, robot, sensor = _scene([(0., 0., 1.), (0., -.3, 0.), (.5, 0., 0.), (0., 0., -1.)])
        robot.body_link_vel_w[:, 2, 5] = torch.tensor([1., -1., 3., 0.])
        sensor.current_contact_time[3, 0] = .01
        module = "instinctlab.tasks.locomotion.config.g1.fusion_step_tune"
        with patch.dict(sys.modules, {module: tune}):
            sample = ev.foot_probe(env, ROBOT.body_ids, SENSOR.body_ids)
        frame = sample()
        self.assertFalse(hasattr(env, "fusion_step_diagnostics"))
        self.assertEqual(frame["site_z"].shape, (4, 2))
        torch.testing.assert_close(frame["loaded_foot_spin"], torch.tensor([.85, .85, 0., 0.]))
        env.fusion_step_diagnostics = {}
        for name, term in tune.step_terms().items():
            term.params["sensor_cfg"].body_ids = SENSOR.body_ids
            if "asset_cfg" in term.params:
                term.params["asset_cfg"].body_ids = ROBOT.body_ids
            torch.testing.assert_close(term.func(env, **term.params), frame[name])
        rows = _step_rows(env.fusion_step_diagnostics, torch.zeros(4, dtype=torch.bool))
        env.command_manager.get_command("base_velocity").zero_()
        robot.body_link_vel_w.zero_()
        self.assertFalse(sample()["loaded_foot_spin"].any())
        self.assertEqual(frame["foot_omega_z"][0, 1], 1.)
        stats = _step_stats(rows)
        self.assertEqual(stats["StepTune/turn/steps"], 2.)
        self.assertEqual(stats["StepTune/side/steps"], 1.)
        self.assertEqual(stats["StepTune/turn/valid_swing_fraction"], .5)
        self.assertEqual(stats["StepTune/turn/moving_swing_clearance_fraction"], .5)
        self.assertEqual(stats["StepTune/side/moving_swing_clearance_fraction"], 1.)
        self.assertAlmostEqual(stats["StepTune/turn/loaded_foot_spin_mean"].item(), .425)
        self.assertEqual(stats["StepTune/turn/right_landings"], 1.)
        self.assertEqual(stats["StepTune/side/left_swing_s"], .02)
        first = _step_stats(_step_rows(env.fusion_step_diagnostics, torch.ones(4, dtype=torch.bool)))
        self.assertEqual(first["StepTune/turn/right_landings"], 0.)
        self.assertTrue(all(torch.isfinite(v) for v in _step_stats(rows * 0).values()))

    def test_real_learner_resume_save_reload_and_opt_out(self):
        full = bool(os.getenv("FUSION_CPU_FULL"))
        n, extra, steps = (20, 2, 24) if full else (1, 1, 6)
        def make(source=None):
            return OnPolicyRunner(StepFixture(source), fusion_config(steps=steps))

        def advance(runner, count):
            for _ in range(count):
                rollout(runner)
                i = runner.current_learning_iteration
                losses, stats = runner.alg.update(i)
                self.assertTrue(all(torch.isfinite(v).all() for v in (*losses.values(), *stats.values())))
                self.assertEqual(stats["Commands/steps"], (i + 1) * steps)
                runner.current_learning_iteration += 1
            return runner.alg.compact_log_stats(stats)

        with tempfile.TemporaryDirectory() as folder:
            original = make()
            old = Path(folder) / f"model_{n}.pt"
            new = Path(folder) / f"model_{n + extra}.pt"
            self.assertFalse(any(k.startswith("StepTune/") for k in advance(original, n)))
            original.save(old)
            saved = torch.load(old, map_location="cpu", weights_only=True)
            tuned = make(old)
            tuned.load(old)
            changes = tuned.alg.fusion_summary["resume_reward_changes"]
            self.assertEqual(set(changes), set(STEP_TERMS))
            self.assertTrue(all(v["before"] is None for v in changes.values()))
            self.assertEqual(tuned.alg.learning_rate, original.alg.learning_rate)
            for key in ("model_state_dict", "fusion_ppo_optimizer", "fusion_discriminator", "fusion_disc_optimizer",
                        "command_curriculum"):
                torch.testing.assert_close(tuned.alg.state_dict()[key], saved[key])
            for name, normalizer in tuned.normalizers.items():
                torch.testing.assert_close(normalizer.state_dict(), saved[name + "_normalizer_state_dict"])
            stats = advance(tuned, extra)
            self.assertIn("StepTune/turn/valid_swing_fraction", stats)
            self.assertIn("StepTune/side/moving_swing_clearance_mean", stats)
            tuned.save(new)
            state = torch.load(new, map_location="cpu", weights_only=True)
            self.assertEqual(state["iter"], n + extra)
            terms = state["fusion_contract"]["rewards"]
            self.assertEqual(len(terms), 30)
            self.assertEqual(terms["loaded_foot_spin"]["params"]["load_range"], (10., 70.))
            self.assertEqual(terms["moving_swing_clearance"]["params"]["air_window"], (.30, .45))
            self.assertEqual(terms["turn_flight"]["params"]["minimum_air_time"], .06)
            again = make(new)
            again.load(new)
            self.assertNotIn("resume_reward_changes", again.alg.fusion_summary)
            default = make()
            default.load(new)
            self.assertEqual(set(default.alg.fusion_summary["resume_reward_changes"]), set(STEP_TERMS))
            self.assertEqual(default.alg.contract, original.alg.contract)


if __name__ == "__main__":
    unittest.main()
