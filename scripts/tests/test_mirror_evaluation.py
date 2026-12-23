"""Stage 1B.2 first-attempt accounting and checkpoint comparison, without Kit."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.composable_parkour import evaluate_mirror as ev
from scripts.composable_parkour import diagnose_mirror_down as audit
from scripts.tests.test_mirror_metrics import land, standing
from instinct_rl.composable_parkour.mirror_motion import GROUPS


class Episodes:
    """Toy vector environment. The failure at tick 1 succeeds on a second attempt."""

    num_envs, device, max_episode_length = 4, "cpu", 4

    def __init__(self):
        self.unwrapped = self

    def seed(self, seed):
        self.test_seed = seed

    def reset(self):
        self.tick = 0
        return torch.zeros((4, 448)), {}

    def step(self, action):
        self.tick += 1
        t = self.tick
        flags = torch.ones(4, dtype=torch.bool)
        self.mirror_step = dict(
            group=torch.arange(4), reason=torch.tensor([int(t == 1), 0, 0, 0]),
            source_frame=torch.tensor([t * 1.2, 270., 362., 362.]),
            height_bin=torch.tensor([0, 2, 3, 4]), delta_h=torch.tensor([-.05, 0., .02, .05]),
            short_box=torch.tensor([False, True, False, False]),
            start_index=torch.zeros(4, dtype=torch.long),
            completed=torch.tensor([t > 1, True, True, True]), correct_side=torch.tensor([True, False, False, True]),
            lead=torch.tensor([1, -1, 1, 1]), recovered=flags, top_supported=flags,
            crossed=flags, landed=flags, pelvis_error=torch.full((4,), t / 100.),
        )
        done = torch.tensor([1, int(t == 4), int(t % 2 == 0), int(t % 2 == 0)])
        return torch.ones((4, 448)), None, done, {}


class EvaluationTests(unittest.TestCase):
    def score(self):
        env = Episodes()
        rows = ev.evaluate(env, lambda obs: torch.zeros((4, 29)), 42)
        self.assertEqual(env.test_seed, 42)
        with redirect_stdout(io.StringIO()):
            return ev.score_groups(rows, "straight", 1)

    def test_first_done_only_and_lead_scoring(self):
        self.assertEqual(ev.GROUPS, GROUPS)
        groups = self.score()
        self.assertEqual([groups[k]["records"][0]["steps"] for k in GROUPS], [1, 4, 2, 2])
        self.assertEqual([groups[k]["completed_correct"] for k in GROUPS], [0, 0, 0, 1])
        self.assertEqual(groups["up_original"]["failures"], {"fall": 1})
        self.assertEqual(groups["up_original"]["failure_source_frames"], {"0-14": 1})
        self.assertEqual(groups["up_mirror"]["unclear_lead"], 1)
        self.assertEqual(groups["down_original"]["leads"], {"right": 1})
        self.assertAlmostEqual(groups["down_mirror"]["mean_pelvis_error_m"], .02)
        self.assertEqual(groups["up_original"]["recovered_at_tail"], 0)
        json.dumps(groups, allow_nan=False)

    def test_full_start_required_and_cause_of_failure(self):
        row = self.score()["down_original"]["records"][0]
        missing = dict(row, completed=False, recovered=False, landed=False)
        cases = [missing, dict(missing, crossed=False), dict(missing, top_supported=False),
                 dict(missing, landed=True), dict(missing, reason="tracking_lost")]
        counts = ev.summarize(cases)["failures"]
        self.assertEqual(counts, {"no_ground_support": 1, "exit_not_crossed": 1, "no_top_support": 1,
                                  "tail_unrecovered": 1, "tracking_lost": 1})
        with self.assertRaisesRegex(RuntimeError, "RSI"):
            ev.record({"start_index": torch.tensor([2])}, 0, 1)
        with self.assertRaisesRegex(RuntimeError, "episodes"):
            ev.score_groups([], "left", 32)

    def test_best_worst_group_excludes_side_exits(self):
        def groups(rates):
            return {name: {"completed_correct_rate": value} for name, value in zip(GROUPS, rates)}
        best = {"straight": groups([.6] * 4), "left": groups([0.] * 4)}
        others = [{"straight": groups([.5, 1., 1., 1.])}, best, {"straight": groups([.6] * 4)}]
        self.assertIs(ev.rank(others), best)
        self.assertEqual(best["min_completed_correct_rate"], .6)

    def test_descent_comparison_uses_the_same_trials(self):
        old = self.score()["down_mirror"]["records"][0]
        transfer = dict(old, completed=True, strict_completed=False)
        report = ev.summarize([old, transfer])
        self.assertEqual(report["completion_rate"], 1.)
        self.assertEqual(report["completed_correct_rate"], 1.)
        self.assertEqual(report["strict_completion_rate"], .5)
        self.assertEqual(report["by_height_delta_m"][">0.02"]["strict_completed"], 1)

        metrics = audit.audit_metrics(2, "cpu")
        state = standing([2, 3])
        for _ in range(3):
            metrics.update(**state)
        land(state)
        for _ in range(3):
            metrics.update(**state)
        state["forces"][1, :2, 2] = torch.tensor([20., 260.])
        result = metrics.update(**state)
        result.update(group=state["group"], reason=state["reason"], start_index=torch.zeros(2, dtype=torch.long))
        rows = [ev.record(result, i, 7) for i in range(2)]
        self.assertEqual(rows[1]["left_n"], 20.)
        self.assertEqual(audit.summarize(rows), dict(episodes=2, strict=.5, recent_and_live=1.,
                                                     outcomes={"strict_pass": 1, "recent_pass_only": 1}))

    def test_height_coverage_and_unmeasured_bins(self):
        row = self.score()["down_mirror"]["records"][0]
        rows = [row, dict(row, completed=False, pelvis_error=.06), dict(row, height_bin=2, delta_h=0.,
                                                                         short_box=True, correct_side=False)]
        stats = ev.summarize(rows)
        bins = stats["by_height_delta_m"]
        self.assertEqual([b["episodes"] for b in bins.values()], [0, 0, 1, 0, 2])
        self.assertIsNone(bins["<-0.02"]["completion_rate"])
        self.assertEqual(bins["0"]["completed_correct_rate"], 0.)
        self.assertEqual(bins["0"]["short_box_episodes"], 1)
        self.assertEqual(bins[">0.02"]["completion_rate"], .5)
        self.assertAlmostEqual(bins[">0.02"]["mean_pelvis_error_m"], .04)
        self.assertEqual(stats["records"], rows)

    def test_rotated_camera_uses_sampled_anchor(self):
        class Scene(dict):
            env_origins = torch.tensor([[10., 5., 0.]])
        buffer = SimpleNamespace(edge_origin=torch.tensor([[2., 3., .63]]),
                                 edge_basis=torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]]))
        scene = Scene(motion_reference=SimpleNamespace(motion_buffers={"mirror": buffer}))
        raw = SimpleNamespace(scene=scene, sim=Mock())
        ev.focus_camera(raw)
        eye, target = raw.sim.set_camera_view.call_args.args
        torch.testing.assert_close(torch.tensor(target), torch.tensor([12., 8., .93]))
        torch.testing.assert_close(torch.tensor(eye), torch.tensor([8.2, 9.2, 2.13]))

    def test_policy_is_new_teacher_and_uses_its_normalization(self):
        runner = Mock(normalizers={"policy": Mock()})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model_42.pt"
            state = dict(model_state_dict={"actor": 1}, policy_normalizer_state_dict={"mean": 2})
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "mirror teacher"):
                ev.load_policy(runner, path)
            torch.save(dict(state, mirror_teacher_version=2), path)
            self.assertIs(ev.load_policy(runner, path), runner.get_inference_policy.return_value)
            runner.alg.actor_critic.load_state_dict.assert_called_once_with({"actor": 1}, strict=True)
            runner.normalizers["policy"].load_state_dict.assert_called_once_with({"mean": 2}, strict=True)

    def test_checkpoint_switches_pelvis_frame_before_reset(self):
        runner = Mock(normalizers={"policy": Mock()})
        cfg = SimpleNamespace(coordinate_frame="edge")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            state = dict(mirror_teacher_version=2, model_state_dict={}, policy_normalizer_state_dict={})
            for mode in ("global", "object", None):
                torch.save(dict(state, coordinate_frame=mode) if mode else state, path)
                ev.load_policy(runner, path, cfg=cfg)
                self.assertEqual(cfg.coordinate_frame, mode or "edge")
                self.assertEqual(cfg.legacy_link_velocity, mode is None)
            with self.assertRaises(ValueError):
                ev.load_policy(runner, path, cfg=cfg, coordinate_frame="object")

    def test_selection_cli(self):
        launcher = SimpleNamespace(add_app_launcher_args=lambda p: p.add_argument("--headless", action="store_true"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model_7.pt"
            path.touch()
            ckpt = ["--checkpoint", str(path)]
            args = ev.parse_args(launcher, [*ckpt, "--headless", "--side-exits"])
            self.assertIsNone(args.coordinate_frame)
            self.assertEqual((args.episodes, args.seed), (32, 42))
            self.assertEqual((args.terrain, args.height_delta), ("square", None))
            args = ev.parse_args(launcher, [*ckpt, "--play", "down_mirror", "--exit", "left", "--headless",
                                           "--terrain", "late", "--height-delta", "-0.05", "--coordinate_frame", "global"])
            self.assertEqual(args.coordinate_frame, "global")
            self.assertEqual((args.terrain, args.height_delta), ("late", -.05))
            self.assertEqual((args.exit, args.play, args.episodes), ("left", "down_mirror", 1))
            with patch.object(ev.sys, "argv", ["eval.py", *ckpt, "--play", args.play, "--exit", "left", "--info"]):
                self.assertIs(ev.launch_app(lambda options: options, args), args)
                self.assertEqual(ev.sys.argv, ["eval.py", "--info"])


if __name__ == "__main__":
    unittest.main()
