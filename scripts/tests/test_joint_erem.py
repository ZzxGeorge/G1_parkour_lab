"""Fixed-clock EREM checks using the real 50 Hz Climb58 cache and scripted physical events."""

import unittest

import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, build_cache
from instinct_rl.composable_parkour.erem import Erem, EremCfg
from instinct_rl.composable_parkour.transition_match import EdgeState
from instinct_rl.composable_parkour.transition_sampling import DOWN, LOCO, NATURAL, NEAR, REF, UP, TransitionSettings
from instinct_rl.composable_parkour.transition_stage3 import CORE, PREPARE, RECOVER, TransitionState


class EremTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS)

    def make_trial(self, cfg=None, reference=False):
        self.ids = torch.arange(5)
        self.group = torch.tensor([0, 1, 2, 3, 2])
        self.starts = torch.tensor([37, 37, 0, 0, 0])
        self.stage = st = TransitionState(torch.tensor([UP, UP, DOWN, DOWN, LOCO]), TransitionSettings(), .02)
        st.source.copy_(torch.tensor([REF]*4 + [NATURAL] if reference else [NATURAL, NEAR, NATURAL, NEAR, NATURAL]))
        st.g = torch.zeros(5)
        st.vx.fill_(.8)
        st.entered.copy_(~st.loco)
        st.phase.copy_(torch.where(st.up, CORE, PREPARE))
        st.hand.copy_(st.up)
        st.core.copy_(st.up)
        self.dh = torch.tensor([.03, -.02, .01, -.04, 0.])
        self.erem = Erem(self.cache, LINKS, cfg or EremCfg(), st)
        # Online rows must ignore their reset-time branch, even if it is the opposite one.
        self.erem.reset(self.ids, self.group if reference else self.group ^ 1, self.starts)

    def pose(self, up_index, down_index, rotate=False):
        g, k = self.group, torch.tensor([up_index]*2 + [down_index]*3)
        cache, dh = self.cache, self.dh

        def world(name):
            raw = cache.data[name][g, k]
            return raw + cache.height_delta[name][g, k] * dh.view(-1, *([1]*(raw.ndim-1)))

        rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) if rotate else torch.eye(3)
        shift = torch.tensor([7., -2., .3]) if rotate else torch.zeros(3)
        basis = rot @ cache.edge_basis[g]
        edge = cache.edge_origin[g] @ rot.T + shift
        edge[:, 2] += dh
        root = ((world("base_pos_w") @ rot.T + shift - edge)[:, None] @ basis).squeeze(1)
        pos = (world("link_pos_w") @ rot.T + shift - edge[:, None]) @ basis
        velocity = ((world("base_lin_vel_w") @ rot.T)[:, None] @ basis).squeeze(1)
        speed = (world("link_lin_vel_w") @ rot.T) @ basis
        w, x, y, z = cache.data["base_quat_w"][g, k].unbind(1)
        gravity = torch.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), 1)
        if rotate:  # Additional unobservable translation parallel to the interaction edge.
            root[:, 1] += .25
            pos[:, :, 1] += .25
        support = self.erem.bank.support[g, k]
        zero = torch.zeros(5, 2)
        state = EdgeState(root, velocity, pos[:, 2:4], speed[:, 2:4], gravity, root[:, 2],
                          zero - .2, support[:, :, 1]*180., support[:, :, 2]*180.,
                          zero.bool(), zero.bool(), torch.ones(5, dtype=torch.bool), torch.zeros(5))
        return state, cache.data["joint_pos"][g, k], pos[:, 6:8], pos[:, 4:6]

    def step(self, up, down, rotate=False, bad=False):
        st = self.stage
        st.tick.add_(1)
        state, joints, knees, wrists = self.pose(up, down, rotate)
        return self.erem.step(state, joints + float(bad), knees, wrists, st.skill_command(),
                              self.dh, st.loco & False, st.done)

    @torch.inference_mode()
    def test_both_directions_mirror_choice_and_fixed_clock(self):
        for rotate in (False, True):
            self.make_trial()
            st, erem = self.stage, self.erem
            st.tick.fill_(57)
            for i in range(2):
                self.assertFalse(self.step(83+i, 38+i, rotate).any())
            rewards = self.step(85, 40, rotate)
            torch.testing.assert_close(erem.ref_group[:4], self.group[:4])
            self.assertEqual(erem.k_lock[:4].tolist(), [85, 85, 40, 40])
            self.assertEqual(erem.tick_lock[:4].tolist(), [60]*4)
            self.assertEqual(erem.source_frame[:4].tolist(), [102., 102., 298., 298.])
            torch.testing.assert_close(rewards, torch.tensor([.006, .006, .0018, .0018, 0.]))
            self.assertTrue((erem.lock_cost[:4] < 2.e-5).all())
            self.assertFalse(erem.locked[4])
            erem.metrics()  # Rollout boundary cannot restart phase or reset history.
            for i in range(1, 15):
                if i == 14:
                    st.phase[st.down], st.core[st.down], st.swing[st.down] = CORE, True, True
                rewards = self.step(85+i, 40+i, rotate)
                self.assertEqual(erem.index[:4].tolist(), [85+i, 85+i, 40+i, 40+i])
            self.assertAlmostEqual(erem.bank.frames[2, erem.index[2]].item(), 314.8, places=4)
            torch.testing.assert_close(rewards[:4], torch.full((4,), .006))
            erem.reset(self.ids[:1], self.group[:1], self.starts[:1])
            self.assertEqual(erem.locked.tolist(), [False, True, True, True, False])
            self.assertEqual(erem.streak[0].item(), 0)

    @torch.inference_mode()
    def test_reference_terminal_release_and_exhaustion(self):
        self.make_trial(EremCfg(tail_frames=(46, 253)), reference=True)
        st, erem = self.stage, self.erem
        st.phase[st.down] = PREPARE
        rewards = self.step(38, 1)
        self.assertEqual(erem.index[:4].tolist(), [38, 38, 1, 1])
        torch.testing.assert_close(rewards, torch.tensor([.006, .006, 0., 0., 0.]))
        st.phase[st.down], st.core[st.down] = CORE, True
        self.assertTrue((self.step(39, 2)[2:4] > 0).all())
        self.assertFalse(self.step(40, 3).any())
        self.assertTrue(erem.finished[:4].all())
        self.assertFalse(self.step(41, 4).any())
        st.done.fill_(True)
        self.step(42, 5)
        stats = erem.metrics()
        self.assertEqual(stats["Transition/erem/up/ref/exhausted_release_rate"], 1.)
        self.assertNotIn("Transition/erem/down/ref/confidence", stats)
        self.assertNotIn("Transition/erem/down/near/lock_rate", stats)

    @torch.inference_mode()
    def test_off_zero_rate_core_only_and_mismatch(self):
        self.make_trial(EremCfg(history_steps=1, prep_guidance_enabled=False))
        for i in range(3):
            r = self.step(83+i, 38+i)
        self.assertEqual(self.erem.locked.tolist(), [True, True, False, False, False])
        self.assertFalse(r[2:].any())
        self.stage.core[self.stage.down] = self.stage.swing[self.stage.down] = True
        self.stage.phase[self.stage.down] = CORE
        self.assertTrue((self.step(86, 41)[2:4] > 0).all())
        self.erem.cfg.track_rate = 0.
        self.assertFalse(self.step(87, 42).any())
        self.erem.cfg.track_rate = .3
        for i in range(5):
            r = self.step(88+i, 43+i, bad=True)
        self.assertFalse(r.any())
        self.assertTrue(self.erem.finished[:4].all())
        self.assertFalse(self.step(93, 48).any())
        self.assertFalse(self.stage.done.any())

    @torch.inference_mode()
    def test_precedence_and_nonincreasing_fade(self):
        self.make_trial(reference=True)
        st, erem = self.stage, self.erem
        st.phase[:4], st.core[:4] = CORE, True
        st.done[0] = True
        st.recovered[1], st.phase[1] = True, RECOVER
        st.crossed[2] = True  # real uncontrolled exit
        st.reached[3] = True  # landing before the pelvis crosses
        for i in range(1, 13):
            rewards = self.step(37+i, i)
            self.assertFalse(rewards[:3].any())
            self.assertAlmostEqual(rewards[3].item(), .006 * max(0., 1.-(i-1)/10), places=6)
            # Respect auto-reset: one failed attempt is counted once.
            if i == 1:
                self.assertEqual(erem.stop[0], 3)
                st.done[0], st.tick[0], st.source[0] = False, 0, NATURAL
                erem.reset(self.ids[:1], self.group[:1], self.starts[:1])
        self.assertEqual(erem.stop[1:4].tolist(), [5, 4, 0])
        st.done.fill_(True)
        self.step(50, 13)
        stats = erem.metrics()
        self.assertEqual(stats["Transition/erem/up/ref/attempts"], 2)
        self.assertEqual(stats["Transition/erem/down/ref/crossings"], 1.)
        self.assertEqual(stats["Transition/erem/up/ref/recovery_release_rate"], .5)


if __name__ == "__main__":
    unittest.main()
