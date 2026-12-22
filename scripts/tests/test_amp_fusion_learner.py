"""Temporal and optimization checks, then real Fusion data with synthetic transitions."""

from collections import deque
import contextlib
import copy
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.tests.test_omni_loco_amp import (
    OnPolicyRunner, TeacherAdapter, TeacherSpec, VectorFixture, config, rollout,
)
from scripts.tests.test_amp_fusion_env import FusionReferenceReset, make_term
from instinct_rl.amp_fusion.features import build_window_features
from instinct_rl.amp_fusion.learner import FusionDiscriminator, MotionPrior, WindowHistory, WindowReplay, mix_rewards
from instinct_rl.amp_fusion.metrics import COSTS, DirectionMetrics, RolloutLog


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/amp_fusion/v1/manifest.json"


def fusion_config(steps=24, **options):
    """Read the shipped algorithm defaults, substituting only Isaac config classes."""
    path = ROOT / "source/instinctlab/instinctlab/tasks/locomotion/config/g1/agents/omni_loco_amp_fusion_cfg.py"
    with patch.dict(sys.modules, {
        "isaaclab.utils": SimpleNamespace(configclass=lambda cls: cls),
        "instinctlab.utils.wrappers.instinct_rl": SimpleNamespace(InstinctRlOnPolicyRunnerCfg=object),
        "fixture.instinct_rl_ppo_cfg": SimpleNamespace(AlgorithmCfg=object, PolicyCfg=object, NormalizersCfg=object),
    }):
        module = runpy.run_path(str(path), run_name="fixture.fusion")
    cfg = config(steps=steps, ppo_only=True)
    runner = module["G1OmniLocoAmpFusionRunnerCfg"]
    cfg.update(experiment_name=runner.experiment_name, compact_logs=runner.compact_logs)
    cls = module["FusionAlgorithmCfg"]
    cfg["algorithm"].update({k: v for k, v in vars(cls).items() if not k.startswith("_")})
    cfg["algorithm"].update(fusion_manifest=str(MANIFEST))
    if not os.environ.get("FUSION_CPU_FULL"):
        cfg["algorithm"].update(disc_batch_size=64, disc_hidden_dims=[64, 32], replay_capacity=1024)
    cfg["algorithm"].update(options)
    return cfg


class FusionFixture(VectorFixture):
    """Real command manager, references and reset writer. No simulation of forces."""

    def __init__(self, size=32, **options):
        super().__init__(size)
        self.term = make_term(size, **options)
        env = self.unwrapped = self.term._env
        env.fusion_rsi = FusionReferenceReset()
        env.fusion_reset_generation = torch.zeros(size, dtype=torch.long)
        names = [*COSTS, "track_lin_vel_xy_exp"]
        env.reward_manager = SimpleNamespace(active_terms=names, _step_reward=torch.ones(size, len(names)))
        env.cfg = SimpleNamespace(rsi_probability=.5, rsi_speed_tolerances=(.1, .2),
                                  rsi_yaw_tolerances=(.2, .35), rsi_mix_candidates=64,
                                  rewards=SimpleNamespace(**{k: SimpleNamespace(weight=1., params={}) for k in names}))
        self.states = torch.randn(size, 35) * .01

    def get_obs_format(self):
        obs = super().get_obs_format()
        del obs["amp"]
        obs["fusion_amp"] = {"state": (35,), "command": (3,)}
        return obs

    def _reset(self, ids):
        self.term.reset(ids)
        self.unwrapped.fusion_reset_generation[ids] += 1
        self.unwrapped.fusion_rsi.apply(self.unwrapped.scene, ids, self.term)

    def reset(self):
        self._reset(torch.arange(self.num_envs))
        return self.get_observations()

    def get_observations(self):
        obs = torch.randn(self.num_envs, 368)
        obs[:, 272:275] = self.term.vel_command_b
        return obs, {"observations": {"policy": obs, "critic": torch.randn(self.num_envs, 99),
                                       "fusion_amp": torch.cat((self.states, self.term.vel_command_b), dim=1)}}

    def step(self, action):
        self.states.add_(.002 * torch.randn_like(self.states))
        env = self.unwrapped
        env.common_step_counter += 1
        # Independent true termination and timeout. The returned states are new.
        env.reset_terminated[0] = True
        env.reset_time_outs[1] = True
        self._reset(torch.arange(2))
        self.term.compute(.02)
        obs, info = self.get_observations()
        info["time_outs"] = env.reset_time_outs.clone()
        done = env.reset_time_outs | env.reset_terminated
        return obs, -.01 * action.square().sum(1), done.long(), info


class FusionLearnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_history_never_duplicates_a_frame_and_clears_only_affected_rows(self):
        h = WindowHistory(2, "cpu")
        g = torch.zeros(2, dtype=torch.long)
        def step(i, done=False, invalid=False):
            x = torch.full((2, 35), float(i))
            nxt = x + 1
            if invalid:
                nxt[1, 0] = float("nan")
            frames, valid = h.step(x, nxt, torch.tensor([False, done]), g, g)
            self.assertTrue(torch.isfinite(frames).all())
            return frames[:, :, 0].long().tolist(), valid.tolist()
        self.assertEqual(step(0)[1], [False, False])
        self.assertEqual(step(1)[1], [False, False])
        self.assertEqual(step(2), ([[0, 1, 2, 3]] * 2, [True, True]))
        self.assertEqual(step(3, done=True)[1], [True, False])
        step(4)
        step(5)
        self.assertEqual(step(6)[0][1], [4, 5, 6, 7])
        self.assertEqual(step(7, invalid=True)[1], [True, False])
        step(8)
        step(9)
        g[1] += 1  # Explicit reset between steps without a done.
        self.assertEqual(step(10)[1], [True, False])
        h.reset([0])
        self.assertEqual(step(11)[1], [False, False])
        self.assertEqual(step(12)[1], [False, True])

    def test_mixture_dt_once_and_zero_style(self):
        scores = torch.tensor([1., 0., -1., 1.])[:, None]
        task = torch.arange(4.)
        valid = torch.tensor([True, True, True, False])
        mixed, raw, style = mix_rewards(task, scores, valid, task_weight=.7, style_scale=4.)
        self.assertEqual(mixed.shape, (4, 1))
        torch.testing.assert_close(raw[:, 0], torch.tensor([1., .75, 0., 0.]))
        torch.testing.assert_close(mixed[:, 0], .7 * task + torch.tensor([.024, .018, 0., 0.]))
        off = mix_rewards(task[:, None], scores, valid, task_weight=.7, style_scale=0.)
        torch.testing.assert_close(off[0].flatten(), .7 * task)
        self.assertEqual(off[2].count_nonzero(), 0)

    def test_window_differences_are_local_and_wrist_free(self):
        x = torch.arange(4.).square().view(1, 4, 1).expand(1, 4, 35)
        f = build_window_features(x).view(4, 58)
        torch.testing.assert_close(f[:, 23:46], 50 * torch.tensor([1., 2., 4., 5.])[:, None].expand(4, 23))
        torch.testing.assert_close(f[:, 46:], x[0, :, 23:])

    def test_replay_overflow_and_raw_rms(self):
        replay = WindowReplay(4, "cpu")
        replay.insert(torch.arange(7.)[:, None].expand(-1, 232))
        replay.insert(torch.full((2, 232), 10.))
        torch.testing.assert_close(replay.data[:, 0].sort().values, torch.tensor([5., 6., 10., 10.]))
        model = FusionDiscriminator([32, 16])
        batches = [torch.randn(n, 232) * 2 + i * 4 for i, n in enumerate([5, 5, 8, 8])]
        model.update_rms(*batches[:2])
        model.update_rms(*batches[2:])
        all_frames = torch.cat(batches).view(-1, 58)
        self.assertEqual(model.count, len(all_frames))
        torch.testing.assert_close(model.mean, all_frames.mean(0))
        torch.testing.assert_close(model.variance, all_frames.var(0, unbiased=False))

    def test_inference_mode_batches_and_normalized_gp(self):
        model = FusionDiscriminator([])
        model.net[0].weight.data.fill_(.05)
        model.variance.fill_(4.)
        # GP in normalized coordinates is independent of the fitted RMS scale.
        x = torch.randn(4, 232, requires_grad=True)
        mse, gp, *_ = model.losses(x, x)
        self.assertAlmostEqual(gp.item(), 232 * .05**2, places=5)
        (mse + 10 * gp).backward()
        self.assertIsNone(x.grad)
        with torch.inference_mode():
            buf = torch.randn(16, 232)
        prior = MotionPrior(SimpleNamespace(sample_expert=lambda n: buf), "cpu",
                            disc_hidden_dims=[32], disc_learning_rate=1.e-4, disc_updates=2,
                            disc_batch_size=8, disc_gp=10., disc_grad_clip=1., replay_capacity=48)
        self.assertEqual(prior.update(), ({}, {}))
        with torch.inference_mode():
            prior.replay.insert(buf)
            prior.update()
        self.assertEqual(prior.model.count, 16 * 2 * 4)

    def test_rollout_log_preserves_order_and_partial_episode_returns(self):
        log = RolloutLog()
        steps, episodes, lengths = (deque(maxlen=3) for _ in range(3))
        total, age = torch.zeros(2, 1), torch.zeros(2)
        for i in range(3):
            rewards = torch.tensor([[2*i + 1.], [2*i + 2.]])
            log.record(rewards, torch.tensor([i == 1, i == 2]), total.add_(rewards), age.add_(1))
        log.flush([steps], [episodes], lengths)
        self.assertEqual(list(steps), [2., 4., 5.])
        self.assertEqual(list(episodes), [4., 12.])
        self.assertEqual(list(lengths), [2., 3.])
        self.assertEqual(total[:, 0].tolist(), [5., 0.])
        self.assertEqual(age.tolist(), [1., 0.])

    def test_default_logs_keep_rewards_losses_and_commands_and_full_mode_restores_detail(self):
        runner = OnPolicyRunner(FusionFixture(), fusion_config())
        values, flushed = {}, []
        runner.logger = "wandb"
        runner.writer = SimpleNamespace(add_scalar=lambda tag, value, step: values.update({tag: value}),
                                        flush=flushed.append)
        _, info = rollout(runner)
        losses, stats = runner.alg.update(0)
        episode = {"Episode_Reward/track_lin_vel_xy_exp/sum": torch.tensor(8.),
                   "Episode_Reward/feet_slide/sum": torch.tensor(-.25),
                   "Episode_Termination/base_contact": torch.tensor(.125),
                   "Metrics/base_velocity/error_vel_xy": torch.tensor(.5)}
        locs = dict(tot_start_time=time.time(), collection_time=.75, learn_time=.25,
                    start_iter=0, tot_iter=2, rewbuffer=[[1., 3.]], lenbuffer=[20., 30.],
                    rframebuffer=[[1.]], ep_infos=[episode], step_infos=[info["step"]],
                    losses=losses, stats=stats)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)), \
                patch.object(torch.cuda, "memory_allocated", return_value=0):
            runner.log(locs)
            self.assertEqual(values["Train/mean_reward_0"], 2.)
            self.assertEqual(values["Train/mean_episode_length"], 25.)
            self.assertEqual(values["Perf/total_fps"], 32 * 24)
            self.assertEqual(values["Episode_Reward/feet_slide/sum"], -.25)
            for tag in ("Episode_Reward/track_lin_vel_xy_exp/sum", "Episode_Termination/base_contact",
                        "Episode/Metrics/base_velocity/error_vel_xy", "Loss/total_loss", "Loss/fusion_disc_total",
                        "Train/Commands/sent/backward", "Train/RSI/hits", "Train/Sequence/complete",
                        "Train/Fusion/return_style_weighted", "Train/Fusion/source_fraction/MD",
                        "Step/Fusion/task_weighted", "Step/Fusion/style_raw", "Step/Fusion/mixed_reward"):
                self.assertIn(tag, values)
                self.assertIn(tag.split("/", 1)[-1], out.getvalue())
            self.assertIn("Mean reward 0: 2.0000", out.getvalue())
            self.assertIn("Mean episode length: 25.00", out.getvalue())
            self.assertLess(sum(k.startswith("Train/") for k in values), 90)
            detail = ("Fusion/clip_count/0", "Fusion/backward/start/v_parallel", "Sequence/A/s0_progress")
            for key in detail:
                self.assertNotIn("Train/" + key, values)
                self.assertNotIn(key, out.getvalue())
            runner.cfg["compact_logs"] = False
            runner.current_learning_iteration = 1
            runner.log(locs)
            for key in detail:
                self.assertIn("Train/" + key, values)
                self.assertIn(key, out.getvalue())
        self.assertEqual(flushed, [0, 1])

    def test_episode_returns_cross_rollouts_exclude_resets_and_timeout_bootstrap(self):
        env = FusionFixture()
        runner = OnPolicyRunner(env, fusion_config(steps=6))
        alg = runner.alg

        def step(action):
            env.unwrapped.common_step_counter += 1
            env.term.compute(.02)
            obs, info = env.get_observations()
            done = torch.zeros(env.num_envs, dtype=torch.long)
            info["time_outs"] = torch.zeros_like(done, dtype=torch.bool)
            if env.unwrapped.common_step_counter == 12:
                done[:2] = 1
                info["time_outs"][1] = True
            return obs, torch.ones(env.num_envs, 1), done, info

        env.step = step
        rollout(runner)
        _, stats = alg.update(0)
        self.assertNotIn("Fusion/return_task", stats)
        env.unwrapped.fusion_reset_generation[1] += 1
        with patch.object(alg.prior.model, "forward", return_value=torch.ones(env.num_envs, 1)):
            rollout(runner)
        _, stats = alg.update(1)
        # The two completed episodes span 12 and 6 actions. Their first rollout
        # was warmup. The last transition never contributes style.
        self.assertEqual(stats["Fusion/return_task"], 9.)
        self.assertEqual(stats["Fusion/return_style_raw"], 4.)
        self.assertAlmostEqual(stats["Fusion/return_style_weighted"].item(), .096, places=6)
        self.assertAlmostEqual(stats["Fusion/return_mixed"].item(), .7 * 9 + .096, places=5)
        self.assertFalse(alg._returns[:2].any())
        self.assertFalse(alg._completed.any())

    def test_periodic_and_final_checkpoints_count_completed_rollouts(self):
        # Run the actual compact logger and snapshot loop on CPU.
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            OnPolicyRunner.learn.__globals__, {"store_code_state": lambda *args: None}
        ):
            def train(folder, iterations, checkpoint=None):
                out = Path(directory) / folder
                out.mkdir()
                runner = OnPolicyRunner(FusionFixture(), fusion_config(steps=6), log_dir=str(out))
                tags = set()
                runner.writer = SimpleNamespace(add_scalar=lambda tag, value, step: tags.add(tag))
                runner.save_interval = 2
                if checkpoint:
                    runner.load(checkpoint)
                with patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)), \
                        patch.object(torch.cuda, "memory_allocated", return_value=0):
                    runner.learn(iterations)
                self.assertTrue({"Perf/total_fps", "Train/mean_reward_0", "Train/mean_episode_length",
                                 "Train/Fusion/return_task", "Step/Fusion/style_weighted"} <= tags)
                return out

            run = train("initial", 3)
            resumed = train("resumed", 2, run / "model_2.pt")
            for folder, i in ((run, 2), (run, 3), (resumed, 4)):
                state = torch.load(folder / f"model_{i}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(state["iter"], i)
                self.assertEqual(state["command_curriculum"]["steps"], i * 6)

    def test_reward_uses_pre_step_command_and_timeout_once(self):
        runner = OnPolicyRunner(FusionFixture(), fusion_config())
        env, alg = runner.env, runner.alg
        env.term.time_left[2:] = 0.
        obs, extras = env.get_observations()
        packed = runner._normalize_observation_pack(extras["observations"])
        before = packed[2]["fusion_amp"].clone()
        env.get_observations()
        env.get_observations()
        self.assertFalse(alg.history.depth.any())
        with torch.inference_mode():
            _, _, _, rewards, _, info = runner.rollout_step(*packed)
        torch.testing.assert_close(before, alg.decision)
        self.assertFalse(torch.equal(alg.decision[2:, -3:], env.term.vel_command_b[2:]))
        expected = .7 * rewards[:, None]
        expected[1] += alg.gamma * alg.storage.values[0, 1]
        torch.testing.assert_close(alg.storage.rewards[0], expected)
        self.assertEqual(info["step"]["Fusion/style_weighted"], 0.)
        self.assertFalse(alg.valid[0].any())

    def test_missing_manifest_and_foreign_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "G1_FUSION_MANIFEST"):
            OnPolicyRunner(FusionFixture(), fusion_config(fusion_manifest=""))
        runner = OnPolicyRunner(FusionFixture(), fusion_config())
        alg = runner.alg
        with self.assertRaisesRegex(ValueError, "Fusion training"):
            alg.load_state_dict({"amp_method": "g1_tienkung_lsgan_v1"})
        # Changing rewards must not mask a simultaneous incompatible change.
        for key in alg.contract.keys() - {"rewards"}:
            bad = dict(alg.state_dict(), fusion_contract=dict(alg.contract, rewards={}, **{key: "changed"}))
            with self.assertRaisesRegex(ValueError, key):
                alg.load_state_dict(bad)

    def test_resume_keeps_live_rewards_and_saves_new_contract(self):
        def fixture(updated):
            env = FusionFixture()
            terms = env.unwrapped.cfg.rewards
            terms.feet_slide.weight = -.30 if updated else -.25
            terms.track_lin_vel_xy_exp.params = {"narrow_std": .4 if updated else .35}
            if updated:
                del terms.hip_yaw_action
                terms.foot_clearance = SimpleNamespace(weight=-1., params={"target_height": .1})
                env.unwrapped.reward_manager.active_terms = list(reversed(vars(terms)))
            return env

        with tempfile.TemporaryDirectory() as folder:
            original = OnPolicyRunner(fixture(False), fusion_config(steps=6))
            rollout(original)
            original.alg.update(0)
            original.current_learning_iteration = 1
            path = Path(folder) / "model_1.pt"
            original.save(path)
            saved = torch.load(path, map_location="cpu", weights_only=True)

            resumed = OnPolicyRunner(fixture(True), fusion_config(steps=6))
            live = copy.deepcopy(resumed.alg.contract)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                resumed.load(path)
            self.assertIn("feet_slide (-0.25 -> -0.3)", out.getvalue())
            self.assertIn("+foot_clearance", out.getvalue())
            self.assertIn("-hip_yaw_action", out.getvalue())
            self.assertIn("track_lin_vel_xy_exp (params changed)", out.getvalue())
            self.assertEqual(resumed.current_learning_iteration, 1)
            self.assertEqual(resumed.alg.contract, live)
            changes = resumed.alg.fusion_summary["resume_reward_changes"]
            self.assertEqual(changes["feet_slide"]["before"]["weight"], -.25)
            self.assertEqual(changes["feet_slide"]["after"]["weight"], -.30)
            self.assertIsNone(changes["foot_clearance"]["before"])
            self.assertIsNone(changes["hip_yaw_action"]["after"])
            self.assertEqual(changes["track_lin_vel_xy_exp"]["after"]["params"], {"narrow_std": .4})
            state = resumed.alg.state_dict()
            for key in ("model_state_dict", "fusion_discriminator", "fusion_ppo_optimizer", "fusion_disc_optimizer"):
                torch.testing.assert_close(state[key], saved[key])
            for name, normalizer in resumed.normalizers.items():
                torch.testing.assert_close(normalizer.state_dict(), saved[f"{name}_normalizer_state_dict"])
            rollout(resumed)
            losses, stats = resumed.alg.update(1)
            self.assertEqual(stats["Commands/steps"], 12)
            self.assertTrue(torch.isfinite(losses["total_loss"]))
            resumed.current_learning_iteration = 2
            new_path = Path(folder) / "model_2.pt"
            resumed.save(new_path)
            self.assertEqual(torch.load(new_path, weights_only=True)["fusion_contract"], live)
            # Like train.py, start a fresh runner before loading the next file.
            next_run = OnPolicyRunner(fixture(True), fusion_config(steps=6))
            next_run.load(new_path)
            self.assertEqual(next_run.current_learning_iteration, 2)
            self.assertNotIn("resume_reward_changes", next_run.alg.fusion_summary)

    def test_metrics_allow_removed_and_reordered_rewards(self):
        env = FusionFixture().unwrapped
        n = env.num_envs
        for names, values, expected in (
            (["new_term", "feet_slide", "hip_yaw_action", "track_lin_vel_xy_exp"],
             [90., -3., -2., 4.], [-2., -3., 4.]),
            (["new_term"], [90.], [0., 0., 0.]),
        ):
            env.reward_manager.active_terms = names
            env.reward_manager._step_reward = torch.tensor(values).expand(n, -1)
            metrics = DirectionMetrics(env, .7)
            ids = torch.zeros(n, dtype=torch.long)
            no = torch.zeros(n, dtype=torch.bool)
            metrics.record(torch.zeros(n, 3), ids, ids, ~no, torch.zeros(n), no, no)
            stats = metrics.summarize()
            for key, rate in zip(("hip", "feet_slide", "tracking"), expected):
                self.assertAlmostEqual(stats[f"Fusion/stand/start/{key}"].item(), rate * .7 * .02)

    def test_gradient_isolation_and_ablation(self):
        runner = OnPolicyRunner(FusionFixture(sequence_fraction=0.), fusion_config(style_scale=0.,
                                                                                  expert_sampling="uniform_windows"))
        alg = runner.alg
        rollout(runner)
        actor = next(alg.actor_critic.actor.parameters())
        disc = next(alg.prior.model.parameters())
        a, d = actor.detach().clone(), disc.detach().clone()
        alg.prior.replay.insert(alg.raw[alg.valid])
        alg.prior.update()
        torch.testing.assert_close(a, actor, rtol=0, atol=0)
        self.assertFalse(torch.equal(d, disc))
        d = disc.detach().clone()
        with patch.object(alg.prior, "update", return_value=({}, {})):
            alg.update(0)
        torch.testing.assert_close(d, disc, rtol=0, atol=0)
        self.assertFalse(torch.equal(a, actor))
        self.assertEqual(alg.prior.optimizer.param_groups[0]["lr"], 1.e-4)
        rollout(runner)
        self.assertTrue(alg.valid[0, 2:].all())  # Still full across the rollout boundary.
        self.assertEqual(alg.library.summary["expert_sampling"], "uniform_windows")
        self.assertIsNotNone(alg.rsi.motions)
        self.assertEqual(alg.metrics.pending[-1][1][:, 5].count_nonzero(), 0)

    def test_update_checkpoint_resume_and_teacher(self):
        iterations = int(os.environ.get("FUSION_CPU_SMOKE_ITERS", "2"))
        cfg = fusion_config()
        env = FusionFixture()
        runner = OnPolicyRunner(env, copy.deepcopy(cfg))
        alg = runner.alg
        self.assertIs(alg.rsi.motions, alg.library)
        self.assertEqual(alg.library.summary["clips"], {"WR": 17, "MD": 151})
        self.assertEqual(alg.library.windows.shape, (29714, 232))
        self.assertEqual(alg.library.reset_frames.shape, (30050, 67))
        count = alg.prior.batch * alg.prior.updates
        start = time.perf_counter()
        for i in range(iterations):
            _, info = rollout(runner)
            if not i:
                self.assertEqual(info["step"]["Fusion/scored_fraction"], 0.)
                self.assertFalse(alg.valid[:2].any())
            else:
                self.assertGreater(info["step"]["Fusion/scored_fraction"], .9)
                self.assertTrue(alg.valid[:2, 2:].all())
            self.assertTrue(alg.valid[2:, 2:].all())
            self.assertFalse(alg.valid[:, :2].any())
            losses, stats = alg.update(i)
            self.assertEqual(stats["Fusion/expert_count"], count)
            self.assertEqual(stats["Fusion/rms_samples"], (i + 1) * count * 2 * 4)
            self.assertEqual(stats["Fusion/disc_updates"], 4)
            self.assertEqual(stats["Commands/steps"], (i + 1) * 24)
            self.assertEqual(stats["Fusion/warmup_rollout"], float(i == 0))
            self.assertTrue(all(torch.isfinite(t).all() for t in (*losses.values(), *stats.values())))
            torch.testing.assert_close(losses["fusion_disc_total"], losses["fusion_lsgan"] + 10 * losses["fusion_gp"])
            torch.testing.assert_close(losses["total_loss"], losses["surrogate_loss"] + losses["value_loss"]
                                       + .005 * losses["entropy"])
        elapsed = time.perf_counter() - start
        if iterations > 2:
            print(f"Fusion synthetic {iterations} x 32 x 24: {elapsed:.3f}s, "
                  f"{iterations * 32 * 24 / elapsed:.0f} env steps/s, "
                  f"MSE={losses['fusion_lsgan'].item():.6f}, GP={losses['fusion_gp'].item():.6f}, "
                  f"D={losses['fusion_disc_total'].item():.6f}, PPO={losses['total_loss'].item():.6f}, "
                  f"window buffers={sum(t.nbytes for t in (alg.raw, alg.prior.replay.data, alg.library.windows))/2**20:.1f} MiB",
                  file=sys.stderr)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"model_{iterations}.pt"
            (path.parent / "params").mkdir()
            (path.parent / "params/agent.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
            runner.current_learning_iteration = iterations
            runner.save(path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertNotIn("optimizer_state_dict", state)
            self.assertEqual(state["fusion_method"], "g1_amp_fusion_v1")
            self.assertEqual(state["fusion_contract"]["fingerprint"], alg.library.fingerprint)
            with patch.dict(os.environ, {"G1_FUSION_MANIFEST": "missing"}):
                play = OnPolicyRunner(VectorFixture(play=True), config(ppo_only=True))
                play.load(path)
                self.assertFalse(play.alg.optimizer.state)
                teacher = TeacherAdapter(TeacherSpec("loco", 0, str(path), "teacher_loco", 368, 29,
                                                     require_normalizer=True), "cpu")
                from instinct_rl.amp_features import G1_JOINT_ORDER
                teacher.configure_action_order(list(G1_JOINT_ORDER))
                obs = torch.randn(16, 368)
                with torch.no_grad():
                    predicted = play.get_inference_policy()(obs)
                    torch.testing.assert_close(teacher.normalizer(obs), play.normalizers["policy"](obs),
                                               atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(teacher.act(obs), predicted, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(runner.get_inference_policy()(obs), predicted)
            resumed = OnPolicyRunner(FusionFixture(), copy.deepcopy(cfg))
            first = resumed.env.term.vel_command_b.clone()
            resumed.load(path)
            torch.testing.assert_close(resumed.env.term.vel_command_b, first)
            self.assertEqual(resumed.current_learning_iteration, iterations)
            self.assertEqual(resumed.alg.prior.replay.size, 0)
            self.assertEqual(resumed.alg.learning_rate, alg.learning_rate)
            self.assertTrue(resumed.alg.prior.ready)
            for name in ("fusion_discriminator", "fusion_disc_optimizer", "fusion_ppo_optimizer"):
                torch.testing.assert_close(resumed.alg.state_dict()[name], state[name])
            for i in range(2):
                rollout(resumed)
                if i == 0:
                    self.assertFalse(resumed.alg.valid[:2].any())
                losses, stats = resumed.alg.update(iterations + i)
                self.assertTrue(torch.isfinite(losses["fusion_disc_total"]))
                self.assertEqual(stats["Commands/steps"], (iterations + i + 1) * 24)


if __name__ == "__main__":
    unittest.main()
