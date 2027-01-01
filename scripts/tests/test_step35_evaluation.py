"""Step35 first-attempt accounting and speed sweep without an Isaac runtime."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from scripts.composable_parkour import evaluate_step35 as ev


class Episodes:
    num_envs, max_episode_length, device = 4, 4, "cpu"

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.unwrapped = self
        self.t = 0
        return None, {}

    def step(self, action):
        self.t += 1
        # The failed replica automatically restarts and succeeds before the slowest one ends.
        done = torch.tensor([1, 4, 2, 3]) <= self.t
        completed = torch.tensor([self.t > 1, True, True, True])
        self.step35_step = dict(
            group=torch.arange(4), is_full=torch.ones_like(done), start_index=torch.tensor([670, 670, 765, 765]),
            reason=(~completed).long(), failure_code=(~completed).long(), lead=torch.tensor([-1, -1, 0, 0]),
            completed=completed, correct_side=torch.tensor([False, False, True, False]),
            alpha=torch.tensor([.85, .95, .90, 1.]), source_frame=torch.tensor([671.2, 776., 830., 830.]),
            pelvis_error=torch.full((4,), .01), pelvis_edge=torch.zeros(4, 3),
            height_bin=torch.tensor([0, 1, 2, 4]), short_box=torch.tensor([True, False, False, False]),
            first_foot=completed, second_foot=completed,
        )
        return None, None, done, {}


class Step35EvaluationTests(unittest.TestCase):
    def test_first_attempt_and_group_statistics(self):
        env = Episodes()
        rows = ev.evaluate(env, lambda obs: None, 42)
        self.assertEqual(env.seed_value, 42)
        self.assertEqual([r["steps"] for r in rows], [1, 4, 2, 3])
        self.assertEqual(rows[2]["start_index"], 765)
        self.assertEqual(rows[2]["pelvis_edge"], [0., 0., 0.])
        groups = ev.score_groups(rows, 1)
        self.assertEqual(groups["up_original"]["failures"], {"fall": 1})
        self.assertIsNone(groups["up_original"]["first_to_second"])
        self.assertEqual(groups["up_mirror"]["unknown_lead_rate"], 1.)
        self.assertEqual(groups["up_mirror"]["by_alpha"]["0.95_and_above"]["episodes"], 1)
        self.assertEqual(groups["down_original"]["by_alpha"]["0.90_to_0.95"]["completed_correct"], 1)
        self.assertIsNone(groups["down_original"]["by_height_delta_m"]["<-0.02"]["completion_rate"])
        self.assertEqual(groups["down_mirror"]["completed"], 1)
        self.assertEqual(groups["down_mirror"]["completed_correct"], 0)
        json.dumps(groups, allow_nan=False)
        with self.assertRaisesRegex(RuntimeError, "RSI"):
            ev.record({"is_full": torch.tensor([False])}, 0, 1)

    def test_platform_height_does_not_override_simulation_app_resolution(self):
        def add_launcher_args(parser):
            # AppLauncher inspects the script's namespace before registering its own options.
            self.assertNotIn("height", vars(parser.parse_known_args([])[0]))
            parser.add_argument("--headless", action="store_true")

        launcher = SimpleNamespace(add_app_launcher_args=add_launcher_args)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_2000.pt"
            ckpt.touch()
            cmd = ["--checkpoint", str(ckpt), "--play", "up_original", "--terrain", "square", "--alpha", "1.0"]
            for flags, expected in (([], None), (["--platform-height", "0.38"], .38), (["--height", "0.38"], .38)):
                args = ev.parse_args(launcher, cmd + flags)
                self.assertNotIn("height", vars(args))
                self.assertEqual(args.platform_height, expected)

    def test_speed_sweep_and_play_cli(self):
        buf = SimpleNamespace(up_alpha=(.85, 1.), down_alpha=(.90, 1.))
        launcher = SimpleNamespace(add_app_launcher_args=lambda p: p.add_argument("--headless", action="store_true"))
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_500.pt"
            ckpt.touch()
            command = ["--checkpoint", str(ckpt)]
            args = ev.parse_args(launcher, [*command, "--headless", "--terrain", "late", "--alpha", "sweep"])
            self.assertEqual((args.episodes, args.seed, args.perturb), (32, 42, True))
            self.assertEqual(ev.speed_cases(args.alpha, buf), [("1.0", 1.), ("min", (.85, .9)), ("random", None)])
            for name in ev.GROUPS:
                args = ev.parse_args(launcher, [*command, "--play", name, "--alpha", "1.0", "--height-delta", "-0.04"])
                self.assertEqual((args.play, args.episodes, args.perturb, args.height_delta), (name, None, False, -.04))
                self.assertEqual(ev.speed_cases(args.alpha, buf), [("1.0", 1.)])


if __name__ == "__main__":
    unittest.main()
