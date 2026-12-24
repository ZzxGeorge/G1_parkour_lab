"""Exercise the real Fusion command clock with the existing CPU Isaac shim."""

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.tests.test_amp_fusion_env import LOCO, SHORT, commands, fusion


path = LOCO.parent / "shadowing/perceptive/config/g1/composable_velocity.py"
spec = importlib.util.spec_from_file_location("composable_velocity", path)
velocity = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    "isaaclab.utils": SimpleNamespace(configclass=lambda cls: cls),
    "instinctlab.tasks.locomotion.mdp.amp_commands": commands,
    "instinctlab.tasks.locomotion.mdp.fusion_commands": fusion,
}), patch.object(fusion.FusionVelocityCommandCfg, "Ranges", SimpleNamespace, create=True):
    spec.loader.exec_module(velocity)


def make_term(direction):
    cfg = velocity.ComposableVelocityCfg()
    cfg.direction = direction
    cfg.sequence_fraction = 1.  # every reset enters the integer-clock path
    for key, value in SHORT.items():
        setattr(cfg, key, value)
    groups = torch.tensor([0] * 8 + [1, 2, 3, 4])
    ref = SimpleNamespace(motion_buffers={"mirror": SimpleNamespace(sample_group=groups)})
    env = SimpleNamespace(num_envs=len(groups), scene={"motion_reference": ref}, step_dt=.02, common_step_counter=0)
    term = cfg.class_type(cfg, env)
    term.reset()
    return term


class ComposableVelocityTests(unittest.TestCase):
    def test_reset_and_timed_changes(self):
        torch.manual_seed(42)
        term = make_term("random")
        self.assertEqual(term.hold_range, (2., 5.))
        first = term.vel_command_b.clone()
        self.assertTrue((first[:8] == 0.).all())
        self.assertTrue(((first[8:, 0] >= .4) & (first[8:, 0] <= 1.2)).all())
        self.assertTrue((first[8:, 1:] == 0.).all())
        for tick in (1, 2):
            term._env.common_step_counter = tick
            term.compute(.02)
        self.assertTrue((term.vel_command_b[:8] != 0.).any(1).all())
        torch.testing.assert_close(term.vel_command_b[8:], first[8:])
        before = term.vel_command_b.clone()
        term.reset(torch.tensor([2, 9]))
        self.assertTrue((term.vel_command_b[2] == 0.).all())
        self.assertNotEqual(term.vel_command_b[9, 0], before[9, 0])
        untouched = [0, 1, 3, 4, 5, 6, 7, 8, 10, 11]
        torch.testing.assert_close(term.vel_command_b[untouched], before[untouched])

    def test_play_directions(self):
        term = make_term("all")
        expected = torch.tensor(tuple(velocity.DIRECTION_COMMANDS.values()))
        term.reset(torch.tensor([7, 2, 8]))
        for tick in range(1, 5):
            term._env.common_step_counter = tick
            term.compute(.02)
        torch.testing.assert_close(term.vel_command_b[:8], expected)
        self.assertTrue((term.vel_command_b[8:, 0] > 0.).all())
        term.cfg.direction = "pivot_right"
        term.reset()
        torch.testing.assert_close(term.vel_command_b[:8], torch.tensor([[0., 0., -1.]]).expand(8, 3))
