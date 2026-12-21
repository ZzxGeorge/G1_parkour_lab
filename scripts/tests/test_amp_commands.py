"""CPU tests for the AMP command term, including the Isaac reset/compute ordering."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


class _VelocityBase:
    """Only the buffer and timer interface of Isaac Lab 2.3.2, without Kit."""

    def __init__(self, cfg, env):
        self.cfg, self._env, self.device, self.num_envs = cfg, env, "cpu", env.num_envs
        self.vel_command_b = torch.zeros(env.num_envs, 3)
        self.is_heading_env = torch.zeros(env.num_envs, dtype=torch.bool)
        self.is_standing_env = torch.zeros_like(self.is_heading_env)
        self.time_left = torch.zeros(env.num_envs)
        self.command_counter = torch.zeros(env.num_envs, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.command_counter[ids] = 0
        self._resample(ids)

    def compute(self, dt):
        self.time_left -= dt
        self._resample((self.time_left <= 0).nonzero().flatten())
        self.vel_command_b[self.is_standing_env] = 0


path = Path(__file__).resolve().parents[2] / "source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_commands.py"
spec = importlib.util.spec_from_file_location("amp_commands", path)
commands = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    "isaaclab.envs.mdp": SimpleNamespace(UniformVelocityCommand=_VelocityBase, UniformVelocityCommandCfg=object),
    "isaaclab.utils": SimpleNamespace(configclass=lambda cls: cls),
}):
    spec.loader.exec_module(commands)


def make_term(size, total_steps=20500 * 24):
    cfg = commands.AmpVelocityCommandCfg()
    cfg.curriculum_steps = total_steps
    cfg.rel_standing_envs, cfg.rel_heading_envs, cfg.heading_command = 0.15, 0., False
    cfg.ranges = SimpleNamespace(lin_vel_x=(-.5, 1.5), lin_vel_y=(-.5, .5), ang_vel_z=(-1.5, 1.5))
    env = SimpleNamespace(num_envs=size, step_dt=0.02, common_step_counter=0)
    return commands.AmpVelocityCommand(cfg, env)


class AmpCommandTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_sampling_groups_and_actual_commands(self):
        term = make_term(100000)
        term.reset()
        group, cmd = term.group, term.vel_command_b
        self.assertEqual(cmd.shape, (100000, 3))
        actual = group.bincount() / len(group)
        torch.testing.assert_close(actual, torch.tensor([.15, .20, .15, .10, .20, .10, .05, .05]), atol=.005, rtol=0)
        self.assertTrue(torch.equal(group == 0, term.is_standing_env))
        self.assertTrue(torch.equal(group == 0, (cmd == 0).all(1)))
        self.assertFalse(term.is_heading_env.any())
        self.assertTrue((cmd[:, :2].norm(dim=1) + cmd[:, 2].abs())[group != 0].gt(.1).all())
        forward, pivot = cmd[group == 1], cmd[group == 2]
        self.assertTrue((forward[:, 1:] == 0).all())
        self.assertTrue((forward[:, 0] > 0).all())
        for target in (.5, .8, 1.):
            self.assertAlmostEqual((forward[:, 0] == target).float().mean().item(), 1/6, delta=.01)
        self.assertTrue((forward[:, 0] > 1.).any())
        self.assertTrue((pivot[:, :2] == 0).all())
        self.assertTrue((pivot[:, 2].abs() >= .35).all())
        self.assertTrue((pivot[:, 2].min() < -1.49) and (pivot[:, 2].max() > 1.49))
        for name, axis, sign in (("backward", 0, -1), ("side_left", 1, 1), ("side_right", 1, -1)):
            selected = cmd[group == commands.GROUPS.index(name)]
            self.assertTrue((selected[:, [1 - axis, 2]] == 0).all())
            magnitude = sign * selected[:, axis]
            self.assertTrue(((magnitude >= .15) & (magnitude <= .5)).all())
            self.assertAlmostEqual((magnitude == .5).float().mean().item(), .25, delta=.02)
        for values, lo, hi in ((cmd[group == 3], [-.3, -.3, -.5], [.5, .3, .5]),
                               (cmd[group == 4], [-.5, -.5, -1.5], [1.5, .5, 1.5])):
            self.assertTrue(((values >= torch.tensor(lo)) & (values <= torch.tensor(hi))).all())
            torch.testing.assert_close(values.amin(0), torch.tensor(lo), atol=.005, rtol=0)
            torch.testing.assert_close(values.amax(0), torch.tensor(hi), atol=.005, rtol=0)
        before = cmd.clone()
        term._env.common_step_counter += 1
        term.compute(.02)
        torch.testing.assert_close(cmd, before)

    def test_schedule_and_explicit_timer_boundaries(self):
        for step, bounds in ((0, (5., 10.)), (246000, (3.5, 7.5)), (492000, (2., 5.)), (600000, (2., 5.))):
            term = make_term(1024)
            term._env.common_step_counter = step
            term.reset()
            self.assertEqual(term.hold_range, bounds)
            self.assertTrue(((term.time_left >= bounds[0]) & (term.time_left <= bounds[1])).all())
            term.time_left[:2] = torch.tensor([.04, .06])
            before = term.vel_command_b.clone()
            term._env.common_step_counter += 1
            term.compute(.02)
            torch.testing.assert_close(term.vel_command_b, before)
            term._env.common_step_counter += 1
            term.compute(.02)
            self.assertEqual(term.command_counter[:2].tolist(), [2, 1])
            self.assertTrue(term.hold_range[0] <= term.time_left[0] <= term.hold_range[1])
            torch.testing.assert_close(term.vel_command_b[1:], before[1:])

    def test_reset_timed_and_postprocessing_logs(self):
        term = make_term(32)
        term.reset()
        term.reset()  # wrapper then runner, only one command actually reaches the policy
        term.record_sent(term.vel_command_b)
        term._env.common_step_counter += 1
        term.time_left[:5] = .01
        term.reset(torch.tensor([0, 1]))
        new_hold = term.time_left[:2].clone()
        term.compute(.02)
        torch.testing.assert_close(term.time_left[:2], new_hold)
        self.assertEqual(term.command_counter[:6].tolist(), [1, 1, 2, 2, 2, 1])
        term.record_sent(term.vel_command_b)
        stats = term.rollout_stats()
        self.assertEqual(stats["Commands/reset_count"], 34)
        self.assertEqual(stats["Commands/timed_count"], 3)
        for event in ("reset", "timed"):
            self.assertEqual(sum(stats[f"Commands/{event}/{g}"] for g in commands.GROUPS),
                             stats[f"Commands/{event}_count"])
        # Report the delivered command even if external evaluation overrides it.
        term.record_sent(torch.tensor([[0., 0., -1.], [1.2, 0., 0.], [0., 0., 0.], [0.5, 0., 0.]]).repeat(8, 1))
        stats = term.rollout_stats()
        self.assertEqual(stats["Commands/reset_count"] + stats["Commands/timed_count"], 0)
        for name in ("stand", "pivot", "forward_0.5", "vx_gt_1"):
            self.assertEqual(stats["Commands/sent/" + name], .25)
        term.group.fill_(4)
        term.record_sent(torch.tensor([[-.5, 0., 0.], [0., .3, 0.], [0., -.4, 0.], [.2, .3, 0.]]).repeat(8, 1))
        stats = term.rollout_stats()
        for name in ("backward", "side_left", "side_right", "mixed"):
            self.assertEqual(stats["Commands/sent/" + name], .25)
        self.assertEqual(term.rollout_stats(), {})

    def test_resume_restores_progress_before_first_observation(self):
        term = make_term(1024, total_steps=480)
        term.reset()
        term._env.common_step_counter = 240
        state = term.curriculum_state_dict()
        fresh = make_term(1024, total_steps=480)
        fresh.reset()
        first = fresh.vel_command_b.clone()
        fresh.load_curriculum_state_dict(state)
        torch.testing.assert_close(first, fresh.vel_command_b)
        self.assertEqual(fresh.progress, .5)
        self.assertTrue(((fresh.time_left >= 3.5) & (fresh.time_left <= 7.5)).all())
        fresh._env.common_step_counter += 24
        self.assertAlmostEqual(fresh.progress, .55)
        with self.assertRaisesRegex(ValueError, "schedule changed"):
            fresh.load_curriculum_state_dict(dict(state, total_steps=123))
        with self.assertRaisesRegex(ValueError, "position"):
            fresh.load_curriculum_state_dict(dict(state, steps=-1))
        with self.assertRaisesRegex(ValueError, "curriculum_steps"):
            make_term(2, 0)


if __name__ == "__main__":
    unittest.main()
