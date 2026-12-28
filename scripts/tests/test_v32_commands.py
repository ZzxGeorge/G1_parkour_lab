"""V3.2 command coverage and integer timing with the Isaac command-manager shim."""

import importlib.util
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v3_stage3 as v3
from scripts.tests.test_amp_commands import commands
from instinct_rl.composable_parkour.transition_sampling import DOWN, EDGE, GROUND, LOCO, PLATFORM, UP
from instinct_rl.composable_parkour.v32_commands import V32CommandCfg
from instinct_rl.composable_parkour.v32_stage3 import V32Settings, V32State
from instinct_rl.composable_parkour.v32_walk import WalkBCCfg


def command_module():
    def load(name):
        path = v3.ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1" / (name + ".py")
        spec = importlib.util.spec_from_file_location("stage3." + name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    _, buffer = v3._load_buffer()
    with patch.dict(sys.modules, {
        "isaaclab.managers": NS(ObservationTermCfg=NS, TerminationTermCfg=NS),
        "isaaclab.utils": NS(configclass=lambda cls: cls), "stage3.mirror_buffer": buffer,
        "stage3.composable_transition_cfg": v3.transition_module(buffer),
        "stage3.composable_height_cfg": NS(ScalarGroupCfg=NS),
        "stage3.composable_velocity": NS(ComposableVelocityCfg=type("Cfg", (NS,), {"Ranges": NS})),
        "stage3.joint_walk": NS(JointWalk=None), "instinctlab.tasks.locomotion.mdp.amp_commands": commands,
    }):
        sys.modules["stage3.composable_joint_cfg"] = load("composable_joint_cfg")
        sys.modules["stage3.composable_v3_cfg"] = load("composable_v3_cfg")
        return load("composable_v32_velocity")


def make_term(module, n, stage=None, **options):
    if stage is None:
        tick = torch.zeros(n, dtype=torch.long)
        stage = NS(v3=NS(loco=V32CommandCfg(**options), walk_bc=WalkBCCfg()), cfg=NS(
            platform_hold_s=(.8, 1.3), platform_margin=.34),
            group=tick.clone(), loco=tick == 0, loco_type=tick.clone(), heading=torch.zeros(n),
            xy=torch.zeros(n, 2), tick=tick, deadline=tick + 800, done=tick.bool(),
            skill_command=lambda: torch.zeros(n, 3), begin_action=lambda *args: None)
    buf = NS(sample_group=stage.group)
    env = NS(num_envs=n, step_dt=.02, common_step_counter=0, transition=stage,
             scene={"motion_reference": NS(motion_buffers={"mirror": buf})})
    cfg = v3.velocity.ComposableVelocityCfg()
    vars(cfg).update(vars(module.V32CommandsCfg.base_velocity))
    term = cfg.class_type(cfg, env)
    term.reset()
    return term


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = command_module()

    def setUp(self):
        torch.manual_seed(314)

    def test_ordinary_distribution_and_reset_plans(self):
        term = make_term(self.module, 100000)
        opt = term.options
        seq = term.sequence
        self.assertAlmostEqual((seq >= 0).float().mean().item(), .25, delta=.005)
        torch.testing.assert_close(seq[seq >= 0].bincount() / (seq >= 0).sum(),
                                   torch.tensor(opt.sequence_probabilities), atol=.01, rtol=0.)
        group, cmd = term.group[seq < 0], term.vel_command_b[seq < 0]
        torch.testing.assert_close(group.bincount() / len(group), torch.tensor(opt.group_probabilities),
                                   atol=.005, rtol=0.)
        self.assertTrue((cmd >= torch.tensor([-.7, -.7, -1.57])).all())
        self.assertTrue((cmd <= torch.tensor([1.2, .7, 1.57])).all())
        self.assertTrue(torch.equal(group == 0, (cmd == 0).all(1)))
        fwd = cmd[group == 1, 0]
        fixed = torch.isin(fwd, torch.tensor(opt.forward_anchors))
        self.assertAlmostEqual(fixed.float().mean().item(), .10, delta=.01)
        for i, (low, high) in enumerate(opt.forward_intervals):
            self.assertAlmostEqual(((fwd >= low) & (fwd < high) & ~fixed).float().mean().item(),
                                   opt.forward_probabilities[i], delta=.015)
        x, y, w = cmd[group == 8].unbind(1)
        self.assertTrue(((x >= .4) & (y == 0.) & (w.abs() >= .35)).all())
        self.assertAlmostEqual((w > 0).float().mean().item(), .5, delta=.015)
        # Half of the general-turn branch and none of the fast branch have x below .8.
        self.assertAlmostEqual((x < .8).float().mean().item(), .25, delta=.015)
        self.assertTrue((cmd[group == 5, 0] < -.149).all() and (cmd[group == 6, 1] > .149).all()
                        and (cmd[group == 7, 1] < -.149).all())
        with self.assertRaises(ValueError):
            make_term(self.module, 1, group_probabilities=(.125,) * 8)

    def test_repeated_turns_exact_timing_budget_and_stats(self):
        for index, turns in ((3, (0, 1, 0)), (4, (0, 1, -1, 0))):
            term = make_term(self.module, 4, turn_segment_s=(.04, .04), sequence_fraction=1.,
                             repeat_fraction=1., sequence_probabilities=tuple(float(i == index) for i in range(5)))
            s = term.stage
            # Two complete plans fit. The third must fall back to an ordinary draw.
            s.deadline.fill_(4 * len(turns) + 1)
            for repeat in range(2):
                vx, yaw = term._curve.clone().unbind(1)
                self.assertTrue(((vx >= .8) & (vx <= 1.2) & (yaw.abs() >= .6) & (yaw.abs() <= 1.2)).all())
                for seg, sign in enumerate(turns):
                    for age in range(2):
                        self.assertTrue((term.age_steps == age).all() and (term.segment == seg).all())
                        torch.testing.assert_close(term.vel_command_b, torch.stack((vx, vx * 0, sign * yaw), 1))
                        s.tick.add_(1)
                        s.command_stats.record_step(s.done, s.done)
                        term._env.common_step_counter += 1
                        term.compute(.02)
            self.assertTrue((term.sequence == -1).all() and (term.segment == -1).all())
            s.tick.add_(1)
            s.done.fill_(True)
            s.command_stats.record_step(~s.done, ~s.done)
            logs = s.command_stats.rollout_metrics()
            tag = "V32/sequence/" + "ABCDE"[index]
            self.assertEqual(logs[tag + "/starts"], 8)
            self.assertEqual(logs[tag + "/completions"], 8)
            self.assertEqual(logs["V32/sequence/multiple_rate"], 1.)
            self.assertEqual(logs["V32/commands/ordinary_count"], 4)
            self.assertEqual(logs["V32/commands/sent_count"], 4 * s.deadline[0])

    @torch.inference_mode()
    def test_surface_switch_and_same_step_partial_reset(self):
        self.cache = v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS)
        with patch.multiple(v3, V3Settings=V32Settings, V3State=V32State):
            a = v3.V3StageTests.make(self, (LOCO, LOCO, LOCO, UP, DOWN))
        s = a.task
        s.v3.loco = V32CommandCfg(sequence_fraction=1., repeat_fraction=1.,
                                  sequence_probabilities=(0., 0., 0., 1., 0.), turn_segment_s=(.04, .04))
        starts = a.start._replace(loco_type=torch.tensor([GROUND, PLATFORM, EDGE, GROUND, GROUND]))
        s.reset(a.ids, starts, a.s.root, a.yaw)
        term = make_term(self.module, 5, s)
        self.assertEqual(s.deadline.tolist(), [800, 400, 400, 500, 450])
        self.assertEqual(term.sequence.tolist(), [3, -1, -1, -1, -1])
        self.assertTrue(((term.time_left[1:3] >= .8) & (term.time_left[1:3] <= 1.3)).all())
        # Exchange Ground and Platform after the outgoing step, before compute().
        term._env.common_step_counter += 1
        ids = torch.tensor([0, 1])
        new = type(starts)(*(field[ids] for field in starts))._replace(loco_type=torch.tensor([PLATFORM, GROUND]))
        s.reset(ids, new, a.s.root[ids], a.yaw[ids])
        term.reset(ids)
        term.compute(.02)
        self.assertEqual(s.deadline.tolist(), [400, 800, 400, 500, 450])
        self.assertEqual(term.sequence.tolist(), [-1, 3, -1, -1, -1])
        self.assertEqual(term.age_steps[:3].tolist(), [0, 0, 1])
        self.assertAlmostEqual(term.time_left[1].item(), .04)
        # Exercise both the continuing sequence and forced on-box resampling.
        for age in range(2):
            term._env.common_step_counter += 1
            term.time_left[[0, 2]] = 0.
            term.compute(.02)
            self.assertEqual(term.segment.tolist(), [-1, age, -1, -1, -1])
            torch.testing.assert_close(term.vel_command_b[3:], s.skill_command()[3:])
        term.plan[0] = torch.tensor([1.35, .45, .2])
        s.xy[0] = torch.tensor([-1.5, 0.])
        term.time_left[0] = .5
        term._publish(slice(None))
        torch.testing.assert_close(term.vel_command_b[0], torch.tensor([1.2, .4, .2]))
