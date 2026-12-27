"""V3.1 timing and resume contracts using the real 50 Hz Climb58 cache, without Kit."""

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v3_stage3 as v3
from instinct_rl.composable_parkour.joint_config import configure_joint, environment_options
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, UP
from instinct_rl.composable_parkour.v31_stage3 import V31Settings, V31State


class V31StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = v3.build_cache(v3.G1_JOINT_ORDER, v3.LINKS)

    def make(self, groups=(UP, DOWN), **options):
        # Reuse V3's scripted physics fixture, changing only the V3.1 types.
        with patch.multiple(v3, V3Settings=lambda: V31Settings(**options), V3State=V31State):
            return v3.V3StageTests.make(self, groups)

    advance = staticmethod(v3.V3StageTests.advance)

    @torch.inference_mode()
    def test_last_grace_step_recovery_fall_timeout_and_partial_reset(self):
        a = self.make((UP, UP, UP))
        t, s = a.task, a.s
        self.assertEqual(t.grace_ticks, 25)
        self.advance(a, t.skill_command())
        t.core_ticks.copy_(t.core_duration + t.grace_ticks - t.limits.steps)
        # Two robots arrive just in time for the final allowed step. The third stalls.
        s.root[:2] = torch.tensor([.3, 0., .76])
        s.feet[:2, :, 0] = .3
        s.top_load[:2] = 150.
        s.ground_load[:2] = 0.
        for _ in range(t.limits.steps - 1):
            self.advance(a, t.skill_command())
            self.assertFalse(t.done.any() or t.keep.any() or t.just_recovered.any())
            torch.testing.assert_close(t.reward, a.z)
        s.body_force[1] = 50.
        self.advance(a, t.skill_command())
        self.assertEqual(t.just_recovered.tolist(), [True, False, False])
        self.assertEqual(t.core_timeout.tolist(), [False, False, True])
        self.assertEqual(t.done.tolist(), [False, True, True])
        torch.testing.assert_close(t.reward, torch.tensor([1., -1., -1.]))

        # Isaac resets ended rows before the trainer reads outgoing events.
        ids = a.ids[1:]
        s.body_force[ids] = 0.
        s.root[ids, 0] = -1.
        s.top_load[ids] = 0.
        t.reset(ids, type(a.start)(*(x[ids] for x in a.start)), s.root[ids], a.yaw[ids])
        t.begin_action(t.skill_command(), ids)
        self.assertEqual(t.just_recovered.tolist(), [True, False, False])
        self.assertEqual(t.core_timeout.tolist(), [False, False, True])
        self.assertFalse(t.stats.first_contact[:, ids].any())
        self.assertGreater(t.stats.first_contact[2, 0], 0)
        self.advance(a, t.skill_command())
        self.assertFalse(t.just_recovered.any() or t.core_timeout.any() or t.done.any())
        logs = t.metrics()
        self.assertEqual(logs["V31/up/natural/core_episodes"], 2)
        self.assertEqual(logs["V31/up/natural/core_timeout_rate"], .5)
        self.assertEqual(logs["Transition/up/natural/timeout_rate"], 0.)

    @torch.inference_mode()
    def test_only_started_up_expires_and_ablation_allows_stall(self):
        a = self.make((UP, DOWN, LOCO, UP, UP))
        t = a.task
        cmd = torch.zeros(5, 3)
        cmd[:, 0] = torch.tensor([.8, .8, .8, 0., -.3])
        self.advance(a, cmd)
        self.assertEqual(t.started.tolist(), [True, True, False, False, False])
        t.tick.fill_(200)
        t.core_ticks[:2] = t.core_duration[:2] + t.grace_ticks - 1
        self.advance(a, cmd)
        self.assertEqual(t.done.tolist(), [True, False, False, False, False])
        torch.testing.assert_close(t.core_timeout, t.done)
        self.assertEqual(t.reward[0], -1.)
        self.assertEqual(t.reward[1], 0.)

        a = self.make((UP,), up_core_timeout_enabled=False)
        t = a.task
        self.advance(a, t.skill_command())
        t.core_ticks.copy_(t.core_duration + t.grace_ticks)
        self.advance(a, t.skill_command())
        self.assertTrue(t.exhausted.all() and t.core.all())
        self.assertFalse(t.keep.any() or t.done.any() or t.core_timeout.any())
        torch.testing.assert_close(t.reward, a.z)

    @torch.inference_mode()
    def test_early_entry_switch_pairs_geometry_and_source_frame(self):
        for early in (False, True):
            t = self.make(up_early_entry=early).task
            self.assertEqual(t.v3.trigger_m, (.58 if early else .40, .20))
            self.assertEqual(t.v3.reference.source_windows, ((78 if early else 90, 250), (290, 350)))
            self.assertEqual(t.reference.start.tolist(), [65 if early else 75, 34])
            self.assertEqual(t.reference.end.tolist(), [208, 83])
            t.xy[:, 0] = torch.tensor([-.5, -.21])
            t.begin_action(torch.tensor([[.8, 0., 0.]]).expand(2, -1))
            self.assertEqual(t.started.tolist(), [early, False])

    def test_configure_joint_binds_entry_and_restores_v31_only(self):
        cfg = v3.settings(v3=V31Settings(up_core_grace_s=.7))
        cfg.v3.up_early_entry = True  # as if overridden by Hydra after construction
        cfg.v3.reference.up_edge_tracking_alpha = .35
        agent = NS(algorithm=NS(walk_teacher="fusion", loco_amp_enabled=True, group_adv_norm=True))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            fusion = dict(rewards={"feet_slide": {"weight": -.3}})
            torch.save(dict(fusion_contract=fusion), path)
            agent.algorithm.fusion_checkpoint = path
            configure_joint(cfg, agent)
            self.assertEqual(cfg.run_name, "Stage3V31_995D")
            self.assertEqual(cfg.v3.trigger_m, (.58, .2))
            self.assertEqual(cfg.v3.reference.source_windows[0], (78, 250))
            saved = environment_options(cfg)
            torch.save(dict(stage3_v31_version=1, joint_config=dict(env=saved, algorithm={}),
                            fusion_contract=fusion), path)
            cfg.v3 = V31Settings()
            configure_joint(cfg, agent, path)
            self.assertEqual(environment_options(cfg), saved)
            self.assertIsNone(agent.algorithm.fusion_checkpoint)
            torch.save(dict(stage3_v3_version=1), path)
            with self.assertRaisesRegex(ValueError, "V3.1"):
                configure_joint(cfg, agent, path)


if __name__ == "__main__":
    unittest.main()
