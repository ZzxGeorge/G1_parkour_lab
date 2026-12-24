"""First-attempt student scoring without launching Isaac Sim."""

from contextlib import redirect_stdout
import io
import json
import unittest

import torch

from scripts.composable_parkour import evaluate_height_995 as ev
from instinct_rl.composable_parkour.height_stage2 import sample_groups


class Episodes:
    """Replica zero falls immediately, then succeeds before the other replicas finish."""

    device, max_episode_length = "cpu", 2

    def __init__(self, group):
        self.unwrapped = self
        self.num_envs = 4 if group == "skills" else len(ev.DIRECTIONS)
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
        self.stage2_step = dict(
            group=self.group, start_index=torch.zeros_like(self.group), reason=first.long(),
            completed=~first, correct_side=first, lead=torch.zeros_like(self.group),
            fall=first, boundary=~first, platform_loco=~first,
            error_vx=error, error_vy=2 * error, error_wz=3 * error,
        )
        return self.obs, None, first | (self.tick == 2), {}


class StudentEvalTests(unittest.TestCase):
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
