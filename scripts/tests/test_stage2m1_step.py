"""CPU checks against the tracked Step35 IK cache, with no simulator or policy."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.stage2m1_step import (
    ANKLES, BODIES, FULL, JOINTS, LINKS, NATURAL, RSI, Stage2M1Step, StepSettings,
)
from instinct_rl.composable_parkour.step35_metrics import Step35Limits
from instinct_rl.composable_parkour.step35_motion import Step35Cache
from instinct_rl.composable_parkour.step35_rsi import Step35RsiCfg
from instinct_rl.composable_parkour.step35_terrain import Step35TerrainSettings


class TestStep35SubBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Step35Cache(JOINTS, LINKS)

    def setup_runtime(self, mode, terrain="square", n=4, speed=.8, **settings):
        torch.manual_seed(42)
        self.ids = torch.arange(n)
        self.origins = torch.randn(n, 3)
        self.stand = torch.zeros(n, 13)
        self.stand[:, 2:4] = torch.tensor([.80, 1.])
        self.q = torch.zeros(n, 29)
        config = SimpleNamespace(terrain=terrain, height_delta=None, exit_side="straight", platform_thickness=.4,
                                 sampling=Step35RsiCfg(), limits=Step35Limits(), settings=Step35TerrainSettings(),
                                 up_alpha=(.85, 1.), down_alpha=(.90, 1.), variable_speed=True, fixed_alpha=None,
                                 xy_noise=0.)
        s = self.runtime = Stage2M1Step(self.ids >= n//2, self.cache, config,
                                       StepSettings(start_source=mode, fixed_speed=speed, **settings))
        s.reset(self.ids)
        self.root, self.pos, self.vel = s.initial(self.ids, self.origins, self.stand, self.q, self.q)
        self.cmd = s.command(self.ids, self.root[:, 3:7])
        return s

    def advance(self, data, velocity=None, command=None, group=None, frame=None):
        s = self.runtime
        group = s.group if group is None else group
        frame = s.frame if frame is None else frame
        contact = self.cache.contacts[group, frame.round().long() - self.cache.start[group]]
        forces = torch.zeros(len(self.ids), len(BODIES), 3)
        forces[:, :2, 2] = 150. * contact
        return s.advance(self.origins, data["base_pos_w"], data["base_quat_w"],
                         data["base_lin_vel_w"] if velocity is None else velocity,
                         data["link_pos_w"][:, ANKLES], data["link_quat_w"][:, ANKLES],
                         data["link_lin_vel_w"][:, ANKLES], data["joint_pos"], forces,
                         self.cmd if command is None else command, torch.zeros_like(s.down))

    def test_full_transform_speed_visibility_and_endpoint(self):
        s = self.setup_runtime(FULL, "late")
        self.assertEqual(s.group.tolist(), [0, 1, 2, 3])
        self.assertEqual(s.frame.tolist(), [670., 670., 765., 765.])
        torch.testing.assert_close(s.alpha, torch.tensor([.925, .925, .95, .95]))
        ref = self.cache.sample(s.group, s.frame, s.terrain.delta_h, s.alpha)
        torch.testing.assert_close(self.vel, ref["joint_vel"])
        torch.testing.assert_close(self.root[:, 2], self.origins[:, 2] + ref["base_pos_w"][:, 2])
        torch.testing.assert_close(self.cmd[:, :2].norm(dim=1), s.speed)
        yes, no = torch.ones_like(s.down), torch.zeros_like(s.down)
        active, fusion = s.route(no, yes)
        self.assertTrue(torch.equal(active, s.down) and not fusion.any())
        s.route(yes, yes)
        self.assertTrue(s.route(no, yes)[0].all())
        old = s.sample(self.ids, self.origins)
        _, row = self.advance(old)
        torch.testing.assert_close(s.frame, row["start_index"] + 1.2 * s.alpha)
        s.local_steps[:] = 100
        done, row = self.advance(old)
        self.assertTrue(done.all() and row["reference_done"].all())
        self.assertTrue(row["physical_failure"].all())
        self.assertEqual(row["source_frame"].tolist(), [776., 776., 830., 830.])
        s.reset(self.ids)
        self.assertEqual(row["source_frame"].tolist(), [776., 776., 830., 830.])

    def test_rsi_starts_and_exposure(self):
        s = self.setup_runtime(RSI, "late", n=24)
        self.assertTrue((s.start_index > self.cache.windows[s.group, 2]).all())
        self.assertTrue(((s.end_index - s.frame) / (1.2 * s.alpha) >= 16.).all())
        self.assertTrue(self.cache.contacts[s.group, s.start_index - self.cache.start[s.group]].any(1).all())
        self.assertEqual(torch.bincount(s.group).tolist(), [6] * 4)
        s.local_steps[:] = 100
        done, row = self.advance(s.sample(self.ids, self.origins))
        row["active"][0] = False
        rollin = torch.zeros_like(done)
        rollin[1] = True
        s.rsi.record(row, done, done, rollin)
        s.rsi.update()
        self.assertEqual(s.rsi.failures.sum().item(), 22)
        old = s.frame.clone()
        s.reset(self.ids[:3])
        torch.testing.assert_close(s.frame[3:], old[3:])

    def test_natural_uses_real_history_and_locks_correct_side(self):
        s = self.setup_runtime(NATURAL, "short")
        self.assertEqual(s.extended.tolist(), [False, False, True, True])
        self.assertTrue(s.route(s.down, ~s.down)[1].all())
        torch.testing.assert_close(self.cmd[:, 0], s.speed)
        torch.testing.assert_close(self.root[:, 2], self.origins[:, 2] + .80 + s.down * s.terrain.top)
        self.assertTrue((self.root[:, 7:] == 0).all())
        target = self.ids
        s.group.copy_(target)
        data = s.sample(self.ids, self.origins)
        s.group.copy_(2 * s.down.long())
        pos = data["base_pos_w"].clone()
        normal = s.terrain.edge_basis[:, :, 0]
        data["base_pos_w"] -= .4 * normal
        for i in range(9):
            self.advance(data, (.4 if i < 5 else 1.) * normal, group=target)
            self.cmd = s.command(self.ids, data["base_quat_w"])
        self.assertFalse(s.matched.any())
        data["base_pos_w"] = pos + .005 * normal
        _, row = self.advance(data, normal, group=target)
        self.assertTrue(s.matched.all() and not row["active"].any())
        self.assertEqual(s.group.tolist(), [0, 1, 2, 3])
        self.assertEqual(s.frame.tolist(), [711., 711., 765., 765.])
        expected = (.7 * (.4 * .4 + .6) + .3 * .8 - .4) / .8
        torch.testing.assert_close(s.alpha, torch.tensor([.85 + .15 * expected] * 2 + [.90 + .10 * expected] * 2))
        alpha = s.alpha.clone()
        self.advance(data, -normal, -self.cmd)
        torch.testing.assert_close(s.alpha, alpha)
        torch.testing.assert_close(s.frame, s.start_index + 1.2 * alpha)
        self.assertEqual(s.group.tolist(), [0, 1, 2, 3])

    def test_unmatched_natural_student_can_complete_by_physics(self):
        s = self.setup_runtime(NATURAL, evaluation=True)
        s.missed.fill_(True)
        self.assertFalse(s.route(~s.down, ~s.down)[1].any())
        # Recreate a successful unlabeled trajectory. No teacher ever starts.
        for i in range(66):
            frame = (s.start_index + i).float()
            old = s.frame.clone()
            s.frame.copy_(frame)
            data = s.sample(self.ids, self.origins)
            s.frame.copy_(old)
            _, row = self.advance(data, frame=frame)
        self.assertFalse(s.matched.any() or row["reference_done"].any())
        self.assertTrue(row["completed"].all(), row["failure_code"])
        self.assertTrue(row["first_foot"].all() and row["second_foot"].all())
        self.assertTrue((row["step35_group"] == -1).all())

    def test_zero_intent_and_ambiguous_approach_get_no_step_label(self):
        s = self.setup_runtime(NATURAL)
        data = s.sample(self.ids, self.origins)
        normal = s.terrain.edge_basis[:, :, 0]
        data["base_pos_w"] += .01 * normal
        yes = torch.ones_like(s.down)
        for _ in range(10):
            self.advance(data, normal, torch.zeros_like(self.cmd))
        self.assertFalse(s.entered.any() or s.matched.any())
        s._candidates[:, 1] = s._candidates[:, 0]  # exact tie
        for _ in range(11):
            _, row = self.advance(data)
        self.assertTrue(row["missed"].all())
        self.assertFalse(s.matched.any() or any(mask.any() for mask in s.route(yes, yes)))


if __name__ == "__main__":
    unittest.main()
