"""CPU contracts and real runner updates. No physics or trained teacher is implied."""

import argparse
import ast
import contextlib
import copy
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl.algorithms import OmniLocoAmpPPO, PPO
from instinct_rl.algorithms.omni_loco_amp import _PairReplay
from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec
from instinct_rl.amp_features import (
    AMP_POLICY_DIM, AMP_POLICY_TERMS, AMP_RUN_NAMES, DEFAULT_MOTION_PATH, DEFAULT_STYLE_COEF, DISC_FRAME_DIM, G1_JOINT_ORDER,
    validate_front_scan,
)
from scripts.instinct_rl import cli_args
from scripts.instinct_rl.eval_amp_loco import check_teacher
from scripts.tests.test_amp_commands import make_term
from scripts.tests.test_amp_rsi import AmpReferenceReset, ResetScene

# These optional imports are unused in this test (no logger, no checkpoint surgery).
with patch.dict(sys.modules, {"tensorboardX": SimpleNamespace(SummaryWriter=None),
                              "instinct_rl.utils.ckpt_manipulator": SimpleNamespace()}):
    from instinct_rl.runners.on_policy_runner import OnPolicyRunner

POLICY = {name: (width,) for name, width in AMP_POLICY_TERMS}
MOTIONS = os.environ.get("AMP_MOTION_DIR") or str(ROOT / DEFAULT_MOTION_PATH)


def config(coef=DEFAULT_STYLE_COEF, steps=2, ppo_only=False):
    algorithm = dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4,
                     learning_rate=0.001, optimizer_class_name="AdamW", use_clipped_value_loss=True,
                     entropy_coef=0.008, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01)
    if not ppo_only:
        algorithm.update(class_name="OmniLocoAmpPPO", motion_dir=MOTIONS, discriminator_reward_coef=coef,
                         optimizer_class_name="Adam", entropy_coef=.005, amp_num_preload_transitions=1024,
                         amp_replay_buffer_size=1024)
    return dict(num_steps_per_env=steps, save_interval=500, algorithm=algorithm,
                policy=dict(class_name="ActorCritic", actor_hidden_dims=[256, 128, 128],
                            critic_hidden_dims=[256, 128, 128], activation="elu", init_noise_std=0.3),
                normalizers={k: {"class_name": "EmpiricalNormalization"} for k in ("policy", "critic")})


class VectorFixture:
    """Synthetic vectorized transitions with auto-reset, timeout and privileged state."""

    num_actions = 29
    num_rewards = 1

    def __init__(self, size=8, baseline=False, play=False):
        self.num_envs = size
        self.policy = dict(POLICY, height_scan=(527,)) if baseline else POLICY
        self.amp = not (baseline or play)
        self.all_done = False

    def get_obs_format(self):
        groups = {"policy": self.policy, "critic": {"privileged": (99,)}}
        if self.amp:
            groups["amp"] = {"state": (DISC_FRAME_DIM,), "command": (3,)}
        return groups

    def get_observations(self):
        n = self.num_envs
        obs = torch.randn(n, sum(shape[0] for shape in self.policy.values()))
        pack = {"policy": obs, "critic": torch.randn(n, 99)}
        if self.amp:
            command = torch.zeros(n, 3)
            command[:, 0] = 0.6
            command[2, 0] = -0.5
            pack["amp"] = torch.cat((torch.randn(n, DISC_FRAME_DIM), command), 1)
        return obs, {"observations": pack}

    reset = get_observations

    def step(self, action):
        obs, infos = self.get_observations()
        done = torch.full((self.num_envs,), int(self.all_done))
        done[:2] = 1
        infos["time_outs"] = torch.arange(self.num_envs) == 1
        if self.amp:
            infos["observations"]["amp"][0, 0] = float("nan")
        return obs, -0.01 * action.square().sum(1, keepdim=True), done, infos


class CommandFixture(VectorFixture):
    """Drive the real AMP command sampler on synthetic robot transitions."""

    def __init__(self, size=32):
        super().__init__(size)
        self.term = make_term(size)
        self.scene = ResetScene(size)
        self.unwrapped = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: self.term),
                                         amp_rsi=AmpReferenceReset(0.5))

    def reset(self):
        self.term.reset()
        self.unwrapped.amp_rsi.apply(self.scene, torch.arange(self.num_envs), self.term.vel_command_b)
        return self.get_observations()

    def get_observations(self):
        obs, info = super().get_observations()
        obs[:, 272:275] = self.term.vel_command_b
        info["observations"]["amp"][:, -3:] = self.term.vel_command_b
        return obs, info

    def step(self, action):
        self.term._env.common_step_counter += 1
        self.term.reset(torch.arange(2))  # same two auto-resets as VectorFixture
        self.unwrapped.amp_rsi.apply(self.scene, torch.arange(2), self.term.vel_command_b)
        self.term.compute(.02)
        return super().step(action)


def rollout(runner):
    with torch.inference_mode():
        _, extras = runner.env.get_observations()
        obs, critic, pack = runner._normalize_observation_pack(extras["observations"])
        for _ in range(runner.num_steps_per_env):
            obs, critic, pack, reward, done, infos = runner.rollout_step(obs, critic, pack)
        runner.alg.compute_returns(critic)
    return reward, infos


class AmpTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def runner(self, coef=DEFAULT_STYLE_COEF):
        fake = SimpleNamespace(audit={}, disc_pairs=torch.randn(16, 140),
                               preload_expert=lambda n: torch.randn(n, 140))
        with patch("instinct_rl.amp_motion.load_amp_motions", return_value=fake) as load:
            runner = OnPolicyRunner(VectorFixture(), config(coef))
            self.assertEqual(load.call_count, int(coef > 0))
        return runner

    def test_replay_wrap_and_large_rollout(self):
        replay = _PairReplay(5, 1, "cpu")
        data = torch.arange(12.).unsqueeze(1)
        replay.insert(data[:4])
        replay.insert(data[4:7])
        torch.testing.assert_close(replay.data.flatten().sort().values, torch.arange(2., 7.))
        replay.insert(data)
        self.assertEqual(replay.size, 5)
        torch.testing.assert_close(replay.data.flatten().sort().values, torch.arange(7., 12.))
        self.assertTrue((replay.sample(50) >= 7).all())

    def test_amp_dataset_config_and_run_name(self):
        parser = argparse.ArgumentParser()
        cli_args.add_instinct_rl_args(parser)
        args = parser.parse_args([])
        cfg = SimpleNamespace(algorithm=SimpleNamespace(amp_dataset="mixed"), run_name=AMP_RUN_NAMES["mixed"])
        cli_args.update_instinct_rl_cfg(cfg, args)
        self.assertEqual(cfg.algorithm.amp_dataset, "mixed")
        self.assertIn("php100_walk17", cfg.run_name)
        args.amp_dataset = "walkandrun"
        cli_args.update_instinct_rl_cfg(cfg, args)
        self.assertEqual(cfg.algorithm.amp_dataset, "walkandrun")
        self.assertTrue(cfg.run_name.endswith("_walk17_lsgan"))
        self.assertNotIn("php", cfg.run_name)
        args.amp_dataset, args.run_name = "mixed", "custom"
        cli_args.update_instinct_rl_cfg(cfg, args)
        self.assertEqual(cfg.algorithm.amp_dataset, "mixed")
        self.assertEqual(cfg.run_name, "custom")

    def test_legacy_walkandrun_path_loads_both_sources_and_checks_resume(self):
        root = ROOT / "data/amp_locomotion"
        cfg = config()
        cfg["algorithm"]["motion_dir"] = str(root / "WalkandRun")
        alg = OnPolicyRunner(VectorFixture(), copy.deepcopy(cfg)).alg
        self.assertEqual(Path(alg.motion_dir), root)
        self.assertEqual(alg.motions.audit["formats"], {"php": 100, "walkandrun": 17})
        old_frames = alg.motions.disc_pairs[70942:].reshape(-1, DISC_FRAME_DIM)
        old_stats = torch.stack(torch.std_mean(old_frames, dim=0, unbiased=False))
        with self.assertRaisesRegex(ValueError, "motion statistics changed"):
            alg.load_state_dict(dict(alg.state_dict(), amp_motion_stats=old_stats))
        walk_cfg = copy.deepcopy(cfg)
        walk_cfg["algorithm"]["amp_dataset"] = "walkandrun"
        walk = OnPolicyRunner(VectorFixture(), walk_cfg).alg
        self.assertEqual(walk.motions.audit["formats"], {"walkandrun": 17})
        for target, source in ((alg, walk), (walk, alg)):
            state = source.state_dict()
            with self.assertRaisesRegex(ValueError, "--amp_dataset"):
                target.load_state_dict(state)
            # Checkpoints saved before --amp_dataset still have motion statistics.
            del state["amp_dataset"]
            with self.assertRaisesRegex(ValueError, "motion statistics changed"):
                target.load_state_dict(state)
            source.load_state_dict(state)
        for override, error in ((str(root / "php"), "Incomplete AMP bundle"),
                                (f"{root}/php;{root}/WalkandRun", "one bundle root")):
            cfg["algorithm"]["motion_dir"] = override
            with self.subTest(path=override), self.assertRaisesRegex(ValueError, error):
                OnPolicyRunner(VectorFixture(), copy.deepcopy(cfg))

        # The old BCE objective and separate optimizer cannot resume as joint LSGAN.
        state = alg.state_dict()
        del state["amp_method"]
        with self.assertRaisesRegex(ValueError, "older BCE"):
            alg.load_state_dict(state)

    def test_incomplete_resume_or_different_data_is_rejected(self):
        alg = self.runner().alg
        state = alg.state_dict()
        with self.assertRaisesRegex(ValueError, "normalization"):
            alg.load_state_dict(dict(state, iter=12))
        state["amp_motion_stats"] = state["amp_motion_stats"] + 1
        with self.assertRaisesRegex(ValueError, "motion statistics changed"):
            alg.load_state_dict(state)
        del state["amp_optimizer_state_dict"]
        with self.assertRaisesRegex(ValueError, "joint Adam"):
            alg.load_state_dict(state)

    def test_joint_and_actor_contract(self):
        src = ROOT / "source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_env_cfg.py"
        constants = {node.targets[0].id: ast.literal_eval(node.value)
                     for node in ast.parse(src.read_bytes()).body if isinstance(node, ast.Assign)}
        self.assertEqual(G1_JOINT_ORDER, constants["OMNI_LOCO_JOINT_ORDER"])
        self.assertEqual(tuple(POLICY), constants["OMNI_LOCO_OBSERVATION_TERMS"])
        baseline = constants["OMNI_LOCO_OBSERVATION_DIMS"]
        self.assertEqual(baseline, (527, 3, 3, 3, 29, 29, 29))
        self.assertEqual(tuple(d[0] for d in POLICY.values()), (272, *baseline[1:]))
        self.assertEqual(AMP_POLICY_DIM, 368)

    def test_forward_scan_requires_centre_line_and_correct_order(self):
        x, y = torch.meshgrid(torch.linspace(-1.5, 1.5, 31), torch.linspace(-0.8, 0.8, 17), indexing="xy")
        full = torch.stack((x, y, torch.full_like(x, 20.0)), dim=-1)
        front = full[:, 15:].reshape(-1, 3)
        validate_front_scan(front)
        for wrong in (front - torch.tensor([0.75, 0, 0]), front.flip(0), front[1:], full.reshape(-1, 3)):
            with self.assertRaisesRegex(RuntimeError, "forward rays"):
                validate_front_scan(wrong)

    def test_evaluation_handles_both_widths_and_rejects_mismatched_weights(self):
        for baseline, width in ((False, 368), (True, 623)):
            with self.subTest(baseline=baseline), tempfile.TemporaryDirectory() as tmp:
                env = VectorFixture(baseline=baseline, play=True)
                env.device = "cpu"
                joint_pos = SimpleNamespace(_joint_names=G1_JOINT_ORDER)
                env.unwrapped = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: joint_pos))
                cfg = config(ppo_only=True)
                runner = OnPolicyRunner(env, copy.deepcopy(cfg))
                path = Path(tmp) / "model_1.pt"
                (path.parent / "params").mkdir()
                (path.parent / "params/agent.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
                runner.save(path)
                with torch.no_grad():
                    stats = check_teacher(env, runner.get_inference_policy(), runner.normalizers["policy"], path)
                self.assertEqual(stats["policy_dim"], width)
                self.assertEqual(stats["height_scan_dim"], width - 96)
                other = OnPolicyRunner(VectorFixture(baseline=not baseline, play=True), config(ppo_only=True))
                with self.assertRaisesRegex(RuntimeError, "size mismatch for actor"):
                    other.load(path)

    def test_auto_reset_timeout_and_single_unconditional_mixed_reward(self):
        runner = self.runner()
        alg = runner.alg
        self.assertIsInstance(alg, OmniLocoAmpPPO)
        for p in alg.discriminator.parameters():
            p.data.zero_()
        task, info = rollout(runner)
        expected = 0.7 * task
        expected[1] += 0.99 * alg.storage.values[-1, 1]
        expected[2:] += 0.0675  # D=0, includes the backward command. No coverage multiplier.
        torch.testing.assert_close(alg.storage.rewards[-1], expected)
        self.assertTrue(torch.equal(alg.eligible, torch.tensor([[False] * 2 + [True] * 6] * 2)))
        self.assertAlmostEqual(info["step"]["AMP/style_weighted"].item(), 6 / 8 * .0675)
        torch.testing.assert_close(info["step"]["AMP/mixed_reward"], .7 * task.mean() + 6 / 8 * .0675)
        self.assertTrue(torch.isfinite(alg._pairs).all())
        self.assertFalse(alg.storage.rewards.requires_grad)
        # PPO alone has no gradient path to D through scalar rewards.
        batch = next(alg.storage.mini_batch_generator(1, 1))
        losses, _, _ = PPO.compute_losses(alg, batch)
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is None for p in alg.discriminator.parameters()))

    def test_pair_uses_exact_successor_without_command_or_nonfinite_rows(self):
        runner = self.runner()
        alg = runner.alg
        with torch.inference_mode():
            _, info = runner.env.get_observations()
            inputs = runner._normalize_observation_pack(info["observations"])
            before = inputs[2]["amp"].clone()
            alg.act_with_obs_pack(*inputs)
            inputs[2]["amp"].zero_()
            _, next_info = runner.env.get_observations()
            obs, critic, pack = runner._normalize_observation_pack(next_info["observations"])
            pack["amp"][:, DISC_FRAME_DIM:] = 0
            pack["amp"][2, 0] = float("nan")
            alg.process_env_step(torch.zeros(8, 1), torch.zeros(8), next_info, obs, critic)
            pair = torch.cat((before[:, :DISC_FRAME_DIM], pack["amp"][:, :DISC_FRAME_DIM]), dim=1)
            pair[2] = 0
            torch.testing.assert_close(alg._pairs[0], pair)
            self.assertEqual(alg.eligible[0].sum(), 7)

    def test_all_invalid_still_updates_ppo(self):
        runner = self.runner()
        runner.env.all_done = True
        rollout(runner)
        losses, stats = runner.alg.update(0)
        self.assertTrue(torch.isfinite(losses["total_loss"]).all())
        self.assertEqual(stats["amp_updates"], 0)
        self.assertEqual(stats["AMP/return_style_raw"], 0)
        self.assertEqual(stats["AMP/return_style_weighted"], 0)
        self.assertTrue(torch.isfinite(stats["AMP/return_task"]))
        self.assertTrue(all(p not in runner.alg.optimizer.state for p in runner.alg.discriminator.parameters()))
        self.assertEqual(runner.alg.replay.size, 0)

    def test_zero_style_and_baseline_are_independent(self):
        for runner in (self.runner(0.0), OnPolicyRunner(VectorFixture(baseline=True), config(ppo_only=True))):
            reward, _ = rollout(runner)
            expected = reward.clone()
            expected[1] += 0.99 * runner.alg.storage.values[-1, 1]
            torch.testing.assert_close(runner.alg.storage.rewards[-1], expected)
            runner.alg.update(0)
            self.assertFalse(hasattr(runner.alg, "discriminator"))
            self.assertNotIn("discriminator", runner.alg.state_dict())
        self.assertIs(type(runner.alg), PPO)

    def test_command_clock_survives_periodic_save_and_zero_style(self):
        cfg = config(coef=0, steps=24)
        runner = OnPolicyRunner(CommandFixture(), copy.deepcopy(cfg))
        self.assertIsNone(runner.env.unwrapped.amp_rsi.motions)
        # A periodic save may be labelled before the iteration counter advances.
        runner.env.term._env.common_step_counter = 19 * 24
        runner.current_learning_iteration = 19
        rollout(runner)
        _, stats = runner.alg.update(19)
        self.assertEqual(stats["Commands/steps"], 480)
        self.assertEqual(stats["Commands/reset_count"], 32 + 23 * 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_19.pt"
            runner.save(path)
            resumed = OnPolicyRunner(CommandFixture(), copy.deepcopy(cfg))
            first_command = resumed.env.term.vel_command_b.clone()
            resumed.load(path)
            torch.testing.assert_close(resumed.env.term.vel_command_b, first_command)
            self.assertEqual(resumed.env.term.completed_steps, 480)
            for iteration in (20, 21):
                rollout(resumed)
                _, stats = resumed.alg.update(iteration)
            self.assertEqual(stats["Commands/steps"], 528)
            self.assertAlmostEqual(stats["Commands/progress"].item(), 528 / 492000)
            legacy = torch.load(path, weights_only=True)
            legacy.pop("command_curriculum")
            with self.assertWarnsRegex(UserWarning, "Switching legacy AMP"):
                resumed.alg.load_state_dict(legacy)
            self.assertEqual(resumed.env.term.completed_steps, 19 * 24)

    def test_style_returns_end_at_reset_and_survive_rollout_boundary(self):
        runner = self.runner()
        alg = runner.alg
        rollout(runner)
        _, stats = alg.update(0)
        # The only completed episodes were invalid terminal pairs.
        self.assertEqual(stats["AMP/return_style_weighted"], 0)
        self.assertGreater(alg._returns[:, 2].sum(), 0)
        pending = alg._returns.sum(0).clone()
        runner.env.all_done = True
        rollout(runner)
        _, stats = alg.update(1)
        torch.testing.assert_close(stats["AMP/return_style_weighted"], pending[2] / 16)
        torch.testing.assert_close(stats["AMP/return_style_raw"], pending[1] / 16)
        self.assertEqual(alg._returns.count_nonzero(), 0)

    def test_real_motions_update_resume_play_teacher(self):
        self._check_real_motions("mixed", {"php": 100, "walkandrun": 17})

    def test_walkandrun_update_resume_play_teacher(self):
        self._check_real_motions("walkandrun", {"walkandrun": 17})

    def _check_real_motions(self, dataset, formats):
        iterations = int(os.environ.get("AMP_CPU_SMOKE_ITERS", "1"))
        cfg = config(steps=24)
        cfg["algorithm"]["amp_dataset"] = dataset
        env = CommandFixture()
        runner = OnPolicyRunner(env, copy.deepcopy(cfg))
        alg = runner.alg
        self.assertIs(env.unwrapped.amp_rsi.motions, alg.motions)
        self.assertEqual(alg.motions.audit["formats"], formats)
        self.assertGreater(env.unwrapped.amp_rsi.selected, 0)
        d0 = next(alg.discriminator.parameters()).detach().clone()
        a0 = next(alg.actor_critic.actor.parameters()).detach().clone()
        for iteration in range(iterations):
            _, infos = rollout(runner)
            losses, stats = alg.update(iteration)
            self.assertEqual(stats["Commands/steps"], (iteration + 1) * 24)
            self.assertEqual(stats["AMP/reset_count"], 2 * 24 + (32 if iteration == 0 else 0))
            self.assertTrue(0 < stats["AMP/rsi_fraction"] < 1)
            self.assertTrue(all(torch.isfinite(v).all() for v in (*losses.values(), *stats.values())))
            self.assertEqual(stats["amp_updates"], 20)
            self.assertEqual(stats["AMP/replay_size"], min(1024, (iteration + 1) * 24 * 30))
            self.assertAlmostEqual(alg.discriminator.count.item(), 1e-4 + (iteration + 1) * 20 * 192 * 2)
            torch.testing.assert_close(losses["amp_total_loss"],
                                       losses["discriminator_loss"] + 10 * losses["discriminator_gradient_penalty"])
            torch.testing.assert_close(losses["total_loss"], losses["surrogate_loss"] + losses["value_loss"]
                                       + .005 * losses["entropy"] + losses["amp_total_loss"])
            self.assertIs(type(alg.optimizer), torch.optim.Adam)
            self.assertEqual([g["weight_decay"] for g in alg.optimizer.param_groups], [0., .001, .1])
            self.assertTrue(all(g["lr"] == alg.learning_rate for g in alg.optimizer.param_groups))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in alg.discriminator.parameters()))
            self.assertTrue(all(torch.isfinite(v).all() for v in infos["step"].values()))
        self.assertFalse(torch.equal(d0, next(alg.discriminator.parameters())))
        self.assertFalse(torch.equal(a0, next(alg.actor_critic.actor.parameters())))
        if iterations > 1:
            print(f"CPU fixture {dataset} x{iterations}: MSE={losses['discriminator_loss'].item():.6f}, "
                  f"GP x10={10 * losses['discriminator_gradient_penalty'].item():.6f}, "
                  f"joint loss={losses['total_loss'].item():.6f}", file=sys.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"model_{iterations}.pt"
            (path.parent / "params").mkdir()
            (path.parent / "params/agent.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            runner.current_learning_iteration = iterations
            runner.save(path)
            play = OnPolicyRunner(VectorFixture(play=True), config(ppo_only=True))
            play.load(path)
            obs = torch.randn(10, AMP_POLICY_DIM)
            spec = TeacherSpec("loco", 0, str(path), "teacher_loco", AMP_POLICY_DIM, 29, require_normalizer=True)
            teacher = TeacherAdapter(spec, "cpu")
            teacher.configure_action_order(list(G1_JOINT_ORDER))
            with torch.no_grad():
                predicted = runner.get_inference_policy()(obs)
                self.assertEqual(predicted.shape, (10, 29))
                torch.testing.assert_close(play.get_inference_policy()(obs), predicted)
                torch.testing.assert_close(teacher.normalizer(obs), runner.normalizers["policy"](obs))
                torch.testing.assert_close(teacher.act(obs), predicted)
            resumed = OnPolicyRunner(CommandFixture(), copy.deepcopy(cfg))
            first = resumed.env.term.vel_command_b.clone()
            resumed.load(path)
            torch.testing.assert_close(resumed.env.term.vel_command_b, first)
            self.assertEqual(resumed.env.term.completed_steps, iterations * 24)
            self.assertEqual(resumed.current_learning_iteration, iterations)
            restored, saved = resumed.alg.state_dict(), alg.state_dict()
            self.assertEqual(restored.pop("amp_dataset"), dataset)
            self.assertEqual(saved.pop("amp_dataset"), dataset)
            self.assertEqual(restored.pop("amp_method"), saved.pop("amp_method"))
            self.assertEqual(restored["amp_optimizer_state_dict"].pop("param_groups"),
                             saved["amp_optimizer_state_dict"].pop("param_groups"))
            torch.testing.assert_close(restored, saved)
            self.assertEqual(resumed.alg.replay.size, 0)
            self.assertEqual(resumed.alg.learning_rate, alg.learning_rate)
            rollout(resumed)
            losses, stats = resumed.alg.update(iterations)
            self.assertEqual(stats["Commands/steps"], (iterations + 1) * 24)
            self.assertTrue(torch.isfinite(losses["amp_total_loss"]))
            bad = resumed.alg.state_dict()
            bad.pop("amp_optimizer_state_dict")
            with self.assertRaisesRegex(ValueError, "optimizer"):
                resumed.alg.load_state_dict(bad)


if __name__ == "__main__":
    unittest.main()
