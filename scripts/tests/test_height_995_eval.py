"""First-attempt student scoring without launching Isaac Sim."""

from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace as NS
import unittest

import torch

from scripts.composable_parkour import evaluate_height_995 as ev
from instinct_rl.composable_parkour.height_stage2 import sample_groups


class Episodes:
    """Replica zero falls immediately, then succeeds before the other replicas finish."""

    device, max_episode_length = "cpu", 2

    def __init__(self, group):
        self.unwrapped = self
        self.num_envs = {"skills": 4, "loco": len(ev.DIRECTIONS)}.get(group, 1)
        self.group = sample_groups(torch.arange(self.num_envs), group)

    def seed(self, seed):
        self.eval_seed = seed

    def reset(self):
        self.tick = 0
        self.obs = torch.zeros(self.num_envs, ev.STUDENT_DIM)
        return self.obs, {}

    def step(self, action):
        self.tick += 1
        first = (torch.arange(self.num_envs) == 0) & (self.tick == 1)
        error = torch.full((self.num_envs,), float(self.tick))
        up = (self.group == 1) | (self.group == 2)
        self.stage2_step = dict(
            group=self.group, start_index=up.long() * 37, start_source=torch.zeros_like(self.group),
            start_source_frame=torch.where(up, 44.4, 250.), reason=first.long(),
            completed=~first, correct_side=first, lead=torch.zeros_like(self.group),
            fall=first, boundary=~first, platform_loco=~first,
            error_vx=error, error_vy=2 * error, error_wz=3 * error,
        )
        return self.obs, None, first | (self.tick == 2), {}


class StudentEvalTests(unittest.TestCase):
    def test_start_options_and_single_skill(self):
        launcher = NS(add_app_launcher_args=lambda parser: parser.add_argument("--headless", action="store_true"))
        args = ["--checkpoint", __file__]
        self.assertEqual(ev.parse_args(launcher, args).up_start_frame, 44)
        play = ev.parse_args(launcher, args + ["--play", "up_mirror", "--up_start_frame", "0"])
        self.assertEqual(play.up_start_frame, 0)
        single = ev.parse_args(launcher, args + ["--group", "up_original"])
        rows = ev.evaluate(Episodes(single.group), lambda obs: obs[:, :29], seed=2027)
        with redirect_stdout(io.StringIO()):
            result = ev.score(rows, single.group, 1)
        self.assertEqual(set(result["overall"]), {"up"})
        self.assertEqual(result["groups"]["up_original"]["start_index"], 37)
        self.assertAlmostEqual(result["records"][0]["start_source_frame"], 44.4, places=5)
        with self.assertRaises(RuntimeError):
            ev.record(dict(start_source=torch.tensor([1]), start_index=torch.tensor([0])), 0, 0, 1, "random")

    def test_first_attempt_physical_completion_and_step_weighted_tracking(self):
        reports = {}
        for group in ("skills", "loco"):
            env = Episodes(group)
            rows = ev.evaluate(env, lambda obs: obs[:, :29], seed=2027)
            self.assertEqual(env.eval_seed, 2027)
            self.assertEqual(len(rows), env.num_envs)
            self.assertEqual(rows[0]["reason"], "fall")
            self.assertEqual(rows[0]["steps"], 1)
            with redirect_stdout(io.StringIO()):
                reports[group] = ev.score(rows, group, episodes=1)

        skills = reports["skills"]
        self.assertEqual(skills["overall"]["up"]["completion_rate"], .5)
        self.assertEqual(skills["overall"]["down"]["completion_rate"], 1.)
        self.assertEqual(skills["groups"]["down_mirror"]["correct_lead_rate"], 0.)
        loco = reports["loco"]
        self.assertEqual(loco["directions"]["forward"]["error_vy"], 3.)
        self.assertEqual(loco["directions"]["stand"]["fall_rate"], 1.)
        self.assertAlmostEqual(loco["overall"]["error_vx"], (1. + 7 * 3.) / (1 + 7 * 2))
        json.dumps(reports, allow_nan=False)
