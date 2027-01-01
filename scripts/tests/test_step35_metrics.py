"""CPU checks for Step35. Kinematics come from the IK cache; forces are synthetic."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))

from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.step35_ik import JOINTS
from instinct_rl.composable_parkour.step35_metrics import FAILURE_REASONS, Step35Metrics, Step35Stats
from instinct_rl.composable_parkour.step35_motion import Step35Cache, source_clock
from instinct_rl.composable_parkour.step35_rsi import Step35Rsi, Step35RsiCfg
from instinct_rl.composable_parkour.step35_terrain import Step35Course, Step35TerrainSettings


class Step35Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Step35Cache(JOINTS, BODIES)

    def test_mirrored_successes_on_short_platform_without_any_double_support(self):
        # Three heights, minimum/normal speeds, all groups. Preserve the real
        # terrain yaw and time-dependent ankle rotations in the sphere test.
        c = self.cache
        group = torch.arange(4).repeat(6)
        n = len(group)
        heights = torch.tensor([-.04, 0., .04] * 2).repeat_interleave(4)
        alpha = torch.where(group >= 2, .90, .85)
        alpha[n // 2:] = 1.
        start, end = c.windows[group, 2], c.windows[group, 4]
        origin = c.edge_origin[group]
        origin[:, 2] += heights
        frames, valid, reached = source_clock(start[:, None], end[:, None], alpha[:, None],
                                              torch.arange(1, 106) / 50.)
        data = c.sample(group[:, None].expand_as(frames), frames,
                        heights[:, None].expand_as(frames), alpha[:, None].expand_as(frames))
        forces = torch.zeros(n, len(BODIES), 3)
        events = Step35Metrics(n, "cpu")
        count = 0
        for t in range(frames.shape[1]):
            root = data["base_pos_w"][:, t]
            mask = c.contacts[group, frames[:, t].round().long() - c.start[group]]
            self.assertFalse(mask.all(1).any())
            forces[:, :2, 2] = mask * 130.
            done = valid[:, t] & reached[:, t]
            row = events.update(group, root, data["base_lin_vel_w"][:, t], root,
                                data["link_pos_w"][:, t, :2], data["link_quat_w"][:, t, :2], forces,
                                origin, c.edge_basis[group], done.long() - 1, is_full=torch.ones_like(done),
                                depth=torch.full((n,), .75), span=torch.full((n,), .8), top=origin[:, 2])
            self.assertTrue(row["completed"][done].all())
            self.assertTrue((row["lead"][done] == group[done] % 2).all())
            self.assertTrue((row["first_foot_step"][done] < row["second_foot_step"][done]).all())
            count += int(done.sum())
        self.assertEqual(count, n)

    def test_dynamic_load_boundaries_and_failure_priority(self):
        group = torch.tensor([0, 0, 0, 0, 0, 0, 2, 2])
        n = len(group)
        events = Step35Metrics(n, "cpu")
        top = torch.full((n,), .352347)
        root = torch.zeros(n, 3)
        root[:, 0] = -.4
        root[:, 2] = .72 - (group < 2) * top
        feet = torch.zeros(n, 2, 3)
        feet[:, :, 0] = -.4
        feet[:, :, 2] = root[:, 2, None] - .72 + .035
        force = torch.zeros(n, len(BODIES), 3)
        reason = torch.full((n,), -1)
        full = torch.ones(n, dtype=torch.bool)

        def step():
            events.auxiliary(force)
            return events.update(group, root, torch.ones_like(root), root, feet,
                                 torch.tensor([1., 0., 0., 0.]).expand(n, 2, 4), force, torch.zeros_like(root),
                                 torch.eye(3).expand(n, 3, 3), reason, is_full=full, depth=torch.ones(n),
                                 span=torch.ones(n), top=top)

        force[6:, 0, 2] = 120.
        step()
        step()
        root[:, 0] = .35
        root[:, 2] = .72 - (group >= 2) * top
        feet[:, :, 0] = .35
        feet[:, :, 2] = root[:, 2, None] - .72 + .035
        root[6, 1] = .7  # Wrong exit.
        feet[1, 0] = torch.tensor([-.125, 0., -.12])  # Wall.
        force[:, 0, 2] = 120.
        force[3, 1, 2] = 120.  # Simultaneous contact, lead unknown.
        force[0, 2, 2] = 80.  # Transient hand/knee brush.
        step()
        force[0, 2, 2] = 0.
        force[2, 0, 2] = 0.  # Single impulse.
        step()
        force.zero_()
        root[6, 1] = 0.
        step()  # No support between foot strikes.
        force[:, 1, 2] = 120.
        force[4, 2, 2] = 80.
        step()
        reason.zero_()
        reason[5] = 1
        row = step()
        self.assertEqual(row["completed"].tolist(), [True, False, False, True, False, False, False, True])
        self.assertEqual(row["lead"][3].item(), -1)
        self.assertFalse(row["correct_side"][3])
        self.assertEqual([FAILURE_REASONS[i] for i in row["failure_code"][4:7]], ["aux_support", "fall", "wrong_edge"])
        events.reset(torch.tensor([0, 4]))
        self.assertFalse(events.aux_loaded[4])
        self.assertTrue(row["aux_support"][4])
        self.assertTrue(row["crossed"][0])
        self.assertTrue(events.crossed[7])

    def test_full_only_promotion_and_logs(self):
        stats = Step35Stats("cpu")
        course = Step35Course(Step35TerrainSettings(window_per_group=1), "cpu", "curriculum")
        group = torch.arange(4).repeat(3)
        full = torch.arange(12) < 8
        row = dict(group=group, is_full=full, start_index=self.cache.windows[group, 2],
                   stage=((torch.arange(12) // 4) == 1).long(), alpha=torch.ones(12), pelvis_error=torch.zeros(12),
                   completed=torch.arange(12) < 4, correct_side=group != 3, failure_code=(torch.arange(12) >= 4).long(),
                   lead=group % 2, first_foot=full, second_foot=full, short_box=full, height_bin=torch.full((12,), 2))
        stats.record(row, torch.ones(12, dtype=torch.bool), 0)
        self.assertEqual(stats.eligible[:, 0].tolist(), [1.] * 4)
        stats.update(course)
        self.assertEqual(course.level, 1)
        self.assertEqual(course.last_correct_rates.tolist(), [1., 1., 1., 0.])
        logs = stats.details()
        self.assertEqual(logs["Step35/down_original/full/episodes"], 2)
        self.assertEqual(logs["Step35/down_original/rsi/failure_fall"], 1.)

    def test_asynchronous_supported_rsi_and_state(self):
        group = torch.arange(4).repeat(100)
        ids = torch.arange(len(group))
        cfg = Step35RsiCfg()
        rsi = Step35Rsi(group, cfg, self.cache.contacts)
        speed = torch.linspace(.90, 1., len(ids))
        samples = [rsi.sample(i, speed[i]) for i in (ids[:13], ids[13:])]
        start, full = (torch.cat(seq) for seq in zip(*samples))
        self.assertEqual(group[full].bincount().tolist(), [50] * 4)
        self.assertTrue((start[full] == self.cache.windows[group[full], 2]).all())
        self.assertTrue((start[~full] > self.cache.windows[group[~full], 2]).all())
        self.assertTrue(self.cache.contacts[group, start - self.cache.start[group]].any(-1).all())
        self.assertTrue(((self.cache.end[group] - start) >= cfg.min_steps * 1.2 * speed).all())
        row = dict(group=group, start_index=start, source_frame=self.cache.end[group].float(), completed=~full)
        rsi.record(row, (group == 0) & full)
        rsi.update()
        self.assertTrue((rsi.visits[0] == 50).all())
        self.assertGreater(rsi.probability[0, 7], rsi.bins.uniform[0, 7])
        self.assertTrue((rsi.probability >= .5 * rsi.bins.uniform).all())
        self.assertTrue(torch.equal(rsi.probability[1:], rsi.bins.uniform[1:]))
        restored = Step35Rsi(group, cfg, self.cache.contacts)
        restored.load_state_dict(rsi.state_dict())
        restored.update()
        for key, value in rsi.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key])
        uniform = Step35Rsi(group, Step35RsiCfg(adaptive=False), self.cache.contacts)
        uniform.load_state_dict(rsi.state_dict())
        torch.testing.assert_close(uniform.probability, rsi.bins.uniform)


if __name__ == "__main__":
    unittest.main()
