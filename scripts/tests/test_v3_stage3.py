"""V3 pre-action publication and outgoing physics, using the real Climb58 cache without Kit."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests.test_joint_stage3 import rates, settings
from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, ROOT, build_cache, _load_buffer
from scripts.tests.test_transition_env import transition_module, velocity
from scripts.tests.test_transition_stage3 import Trial
from instinct_rl.composable_parkour.joint_config import configure_joint, environment_options
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, UP, NATURAL, NEAR, REF
from instinct_rl.composable_parkour.v3_commands import BACKWARD, FORWARD, RESTART, STOP, WITHDRAW
from instinct_rl.composable_parkour.v3_stage3 import V3Settings, V3State


class V3StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)

    def make(self, groups=(UP, DOWN), source=None):
        a = Trial(list(groups), source=source)
        a.s.unloaded.fill_(True)
        a.s.knees = a.s.wrists = a.s.feet
        cfg = settings(v3=V3Settings(), entry_match_enabled=False)
        cfg.v3.commands.approach_probs = (1., 0., 0., 0.)
        cfg.v3.commands.core_probs = (1., 0., 0., 0., 0., 0.)
        buf = NS(sample_group=a.task.group, cache=self.cache, link_of_interests=LINKS,
                 terrain=NS(top=a.top, delta_h=a.z))
        t = a.task = V3State(buf, cfg, .02, a.task.limits, a.z, NS(), environment_options(cfg))
        t.walk = lambda z, first, valid, **kwargs: (valid * 2., rates(z, first, valid)[1])
        ref = t.reference
        a.s.root.copy_(ref.root[ref.direction, ref.start])
        a.s.root[:, 0] = -t.trigger_distance
        t.robot_data.joint_pos = ref.joints[ref.direction, ref.start].clone()
        a.s.top_load[t.down] = 150.
        a.s.ground_load[t.up] = 150.
        t.reset(a.ids, a.start, a.s.root, a.yaw)
        return a

    @staticmethod
    def advance(a, cmd, costs=None):
        t = a.task
        t.begin_action(cmd)
        t.advance(a.s, a.top, a.yaw, cmd, cmd, costs or (a.z, a.z, a.z))

    @torch.inference_mode()
    def test_before_action_lock_clock_mismatch_and_partial_reset(self):
        a = self.make((UP, DOWN, UP, DOWN, UP, LOCO), [NATURAL, NEAR, REF, REF, NEAR, NATURAL])
        t = a.task
        t.tick.fill_(37)
        cmd = torch.tensor([[0., 0., 0.], [-.4, 0., 0.], [0., .4, 0.], [0., 0., 1.],
                            [0., -.4, 0.], [.8, 0., 0.]])
        t.begin_action(cmd)
        self.assertFalse(t.started.any())
        self.assertTrue(t.keep[:, 0].all())
        cmd[:] = torch.tensor([.8, 0., 0.])
        t.begin_action(cmd)
        self.assertTrue(t.core[:-1].all() and not t.core[-1])
        self.assertTrue(t.keep[:-1, 1].all() and not t.keep[:-1, 0].any())
        self.assertFalse(t.amp_gate[:-1].any())
        entry = cmd.clone()
        t.advance(a.s, a.top, a.yaw, cmd, cmd, (a.z, a.z, a.z))
        cmd.zero_()
        t.robot_data.joint_pos[0] += 1.
        a.s.hand_top[0, 0] = True
        self.advance(a, cmd)
        self.assertFalse(t.keep[0].any())
        self.assertTrue(t.keep[1, 1])
        torch.testing.assert_close(t.entry_command[:-1], entry[:-1])
        self.assertEqual(t.core_ticks.tolist(), [2, 2, 2, 2, 2, 0])
        self.assertEqual(t.start_tick[0], 37)
        ids = a.ids[:1]
        t.reset(ids, type(a.start)(*(x[ids] for x in a.start)), a.s.root[ids], a.yaw[ids])
        t.begin_action(cmd, ids)
        self.assertFalse(t.started[0] or t.entry_command[0].any())
        self.assertEqual(t.core_ticks[1], 2)
        self.assertTrue(t.started[1])

    @torch.inference_mode()
    def test_recovery_is_last_core_action_and_next_walk_is_identical(self):
        a = self.make()
        t, s = a.task, a.s
        t.commands.kind[:] = BACKWARD
        t.commands.switch_step[:] = 1
        t.commands.change[:, 0] = -.3
        self.advance(a, t.skill_command())
        self.assertTrue((t.skill_command()[:, 0] == -.3).all())
        s.root[:, 0] = .3
        s.root[:, 2] = torch.tensor([.76, .17])
        s.feet[..., 0] = .3
        s.top_load[0] = 150.
        s.ground_load[0] = 0.
        s.ground_load[1] = 150.
        for i in range(3):
            if i == 1:
                s.top_load[1] = 0.
            self.advance(a, t.skill_command())
        self.assertTrue(t.controlled[1] and t.recovered.all())
        self.assertTrue(((t.reward >= 1.) & (t.reward <= 1.03001)).all())
        self.assertEqual(t.core_ticks.tolist(), [4, 4])
        self.assertTrue((t.skill_command()[:, 0] == -.3).all())
        self.advance(a, t.skill_command())
        base = self.make()
        base.s = s
        base.s.root[:, 0] = -.5
        self.advance(base, t.skill_command())
        torch.testing.assert_close(t.reward, base.task.reward)
        torch.testing.assert_close(t.reward, a.z + .7 * .02 * 2.)
        self.assertTrue(t.keep[:, 0].all() and not t.keep[:, 1].any())
        self.assertTrue(t.amp_gate.all() and t.amp_progress.all())
        self.assertEqual(t.core_ticks.tolist(), [4, 4])
        # Another visit to the trigger cannot re-arm the same edge.
        t.xy[:, 0] = -.10
        t.begin_action(torch.tensor([[.8, 0., 0.]]).expand(2, -1))
        self.assertFalse(t.core.any())
        logs = t.metrics()
        self.assertEqual(logs["V3/down/post/backward/steps"], 1)
        self.assertAlmostEqual(float(logs["Transition/reward/recover"]), .2, places=6)

    @torch.inference_mode()
    def test_exhaustion_regularizers_and_failure_priority(self):
        a = self.make()
        t, s = a.task, a.s
        self.advance(a, t.skill_command())
        t.core_ticks.copy_(t.core_duration - 1)
        self.advance(a, t.skill_command())
        self.assertTrue(t.exhausted.all() and not t.recovered.any())
        self.advance(a, t.skill_command(), (a.z + 1, a.z + .01, a.z + 10))
        self.assertFalse(t.keep.any() or t.amp_gate.any())
        torch.testing.assert_close(t.reward, a.z - .02 * (.01 + .02 + .005))
        s.root[:, 0] = .1
        s.root[:, 2] = torch.tensor([.76, .17])
        s.feet[..., 0] = .2
        s.top_load[0] = s.ground_load[1] = 150.
        s.ground_load[0] = 0.
        s.velocity[1, 0] = 1.66
        for i in range(3):
            if i == 2:
                s.body_force[0] = 50.
            self.advance(a, t.skill_command())
        self.assertTrue(t.done[0] and not t.recovered.any() and not t.controlled[1])
        torch.testing.assert_close(t.reward, torch.tensor([-1., 0.]))
        t.tick[1] = t.deadline[1] - 1
        self.advance(a, t.skill_command())
        self.assertTrue(t.done[1])
        self.assertEqual(t.reward[1], 0.)

    @torch.inference_mode()
    def test_only_crossing_attempts_count_for_curriculum(self):
        a = self.make((UP, UP, DOWN, DOWN))
        t = a.task
        t.set_warmup(False)
        p = t.commands
        p.approach[:] = torch.tensor([STOP, FORWARD, WITHDRAW, RESTART])
        p.requires_cross[:] = torch.tensor([False, True, False, True])
        p.cancelled[:] = ~p.requires_cross
        p.cancel_tick[p.cancelled] = 0
        t.tick.fill_(t.follow_steps - 1)
        t.tick[p.requires_cross] = t.deadline[p.requires_cross] - 1
        a.s.root[2, 0] = .02  # an unintended withdrawal crossing, not a refusal
        self.advance(a, torch.zeros(4, 3))
        out = t.metrics()
        self.assertEqual(t.stats.attempts, [1, 1])
        self.assertEqual(out["V3/down/approach/withdraw/unintended_rate"], 1.)
        self.assertEqual(out["V3/up/approach/stop/timeout_rate"], 0.)
        self.assertEqual(out["Transition/down/natural/timeout_rate"], 1.)
        self.assertEqual(out["Transition/down/natural/refusal_rate"], 1.)

    @torch.inference_mode()
    def test_post_window_scores_live_direction_and_has_no_success_bonus(self):
        a = self.make((UP, UP, UP))
        t, s = a.task, a.s
        t.set_warmup(False)
        t.started.fill_(True)
        t.recovered.fill_(True)
        t.post_ticks.fill_(t.follow_steps - t.tail)
        s.root[:] = torch.tensor([.6, 0., .76])
        s.top_load.fill_(150.)
        s.ground_load.zero_()
        cmd = torch.tensor([[0., .4, 0.], [-.3, 0., 0.], [0., 0., 0.]])
        measured = cmd.clone()
        measured[1, 0] = .3
        for _ in range(t.tail):
            t.begin_action(cmd)
            t.advance(s, a.top, a.yaw, measured, cmd, (a.z, a.z, a.z))
        self.assertTrue(t.done.all())
        torch.testing.assert_close(t.reward, a.z + .02 * .70 * 2.)
        logs = t.metrics()
        self.assertEqual(t.stats.successes[0], 2)
        self.assertEqual(logs["V3/up/post/backward/direction_cosine"], -1.)
        self.assertEqual(logs["V3/up/post/stop/response_rate"], 1.)

    def test_v3_saved_settings_and_original_buffer(self):
        _, buffer = _load_buffer()
        old = transition_module(buffer)
        folder = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"

        def load(name):
            spec = importlib.util.spec_from_file_location("stage3." + name, folder / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        with patch.dict(sys.modules, {
            "isaaclab.managers": NS(ObservationTermCfg=NS, TerminationTermCfg=NS),
            "isaaclab.utils": NS(configclass=lambda cls: cls), "stage3.mirror_buffer": buffer,
            "stage3.composable_transition_cfg": old, "stage3.composable_height_cfg": NS(ScalarGroupCfg=NS),
            "stage3.composable_velocity": NS(ComposableVelocityCfg=NS), "stage3.joint_walk": NS(JointWalk=None),
        }):
            sys.modules["stage3.composable_joint_cfg"] = load("composable_joint_cfg")
            module = load("composable_v3_cfg")
        cfg = settings(v3=V3Settings())
        cfg.v3.trigger_m = (.38, .18)
        agent = NS(algorithm=NS(fusion_checkpoint=None, walk_teacher="fusion",
                                loco_amp_enabled=True, group_adv_norm=True))
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "v3.pt"
            torch.save(dict(stage3_v3_version=1, joint_config=dict(env=environment_options(cfg), algorithm={}),
                            fusion_contract=dict(rewards={"feet_slide": {"weight": -.3}})), saved)
            cfg.v3 = V3Settings()
            configure_joint(cfg, agent, saved)
            self.assertEqual(cfg.v3.trigger_m, (.38, .18))
            self.assertTrue(cfg.fusion_rewards)
        view = NS(shared_metatype=NS(dof_names=G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = module.V3Buffer(old.TransitionBufferCfg(group_fractions=cfg.group_fractions),
                              view, LINKS, None, torch.device("cpu"))
        buf.cache = self.cache
        buf.set_env_ids_assignments(slice(0, 20))
        buf.reset(torch.arange(20), torch.ones(20, dtype=torch.bool))
        up = buf.sample_group == UP
        self.assertEqual(buf.sample_group.bincount().tolist(), [7, 6, 7])
        self.assertEqual(set(buf.group.tolist()), {0, 2})
        self.assertTrue((buf.start_index[up] == 37).all() and (buf.start_index[~up] == 0).all())
        stage = V3State(buf, cfg, .02, Trial([UP]).task.limits, torch.zeros(20),
                        NS(joint_pos=torch.zeros(20, 29)), environment_options(cfg))
        ids = torch.arange(20)
        a = Trial(buf.sample_group.tolist())
        stage.reset(ids, a.start, a.s.root, a.yaw)
        env = NS(scene={"motion_reference": NS(motion_buffers={"mirror": buf}),
                        "robot": NS(data=NS(root_lin_vel_b=torch.zeros(20, 3)))},
                 num_envs=20, device="cpu", step_dt=.02, common_step_counter=0, transition=stage)
        term = module.V3Velocity(velocity.ComposableVelocityCfg(), env)
        term.reset()
        term.compute(.02)
        self.assertEqual(module.v3_state(env).shape, (20, 5))
        self.assertEqual(module.v3_privileged(env).shape, (20, 16))
        self.assertFalse(stage.core.any())


if __name__ == "__main__":
    unittest.main()
