"""CPU-only checks of the post-action Step35 state machine with real IK trajectories."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.stage2m1_step import ANKLES, BODIES, FULL, JOINTS, LINKS, NATURAL, RSI
from instinct_rl.composable_parkour.stage3m1_step import (
    ALIGN, APPROACH, CORE, FOLLOW, RECOVERY, Stage3M1Step, StepPPOSettings, entry_speed,
)
from instinct_rl.composable_parkour.step35_metrics import Step35Limits
from instinct_rl.composable_parkour.step35_motion import Step35Cache
from instinct_rl.composable_parkour.step35_rsi import Step35RsiCfg
from instinct_rl.composable_parkour.step35_terrain import Step35TerrainSettings
from instinct_rl.composable_parkour.v3_commands import RESTART


class StepJointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Step35Cache(JOINTS, LINKS)

    def create(self, source, terrain="square", n=4, mode=None, **options):
        torch.manual_seed(41)
        self.ids = torch.arange(n)
        self.origins = torch.randn(n, 3)
        self.stand = torch.zeros(n, 13)
        self.stand[:, 2:4] = torch.tensor((.80, 1.))
        self.q = torch.zeros(n, 29)
        self.forces = torch.zeros(n, len(BODIES), 3)
        cfg = SimpleNamespace(terrain=terrain, exit_side="straight", height_delta=None, platform_thickness=.4,
                              sampling=Step35RsiCfg(), settings=Step35TerrainSettings(), limits=Step35Limits(),
                              up_alpha=(.85, 1.), down_alpha=(.90, 1.), variable_speed=True, fixed_alpha=None,
                              xy_noise=0.)
        settings = StepPPOSettings(start_source=source, **options)
        s = self.runtime = Stage3M1Step(self.ids >= n//2, self.cache, cfg, settings)
        if mode is not None:
            s.eval_plan = SimpleNamespace(start_source=self.ids*0+source, mirror=self.ids % 2,
                                          fixed_speed=self.ids*0+.8, step_mode=torch.tensor(mode))
        s.reset(self.ids)
        self.root, self.pos, self.vel = s.initial(self.ids, self.origins, self.stand, self.q, self.q)
        return s

    def tick(self, data, command=None, fall=None):
        s = self.runtime
        w, x, y, z = data["base_quat_w"].unbind(1)
        gravity = torch.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), 1)
        if command is None:
            command = s.command(self.ids, data["base_quat_w"])
        return s.advance(self.origins, data["base_pos_w"], data["base_quat_w"], data["base_lin_vel_w"],
                         data["link_pos_w"][:, ANKLES], data["link_quat_w"][:, ANKLES],
                         data["link_lin_vel_w"][:, ANKLES], data["joint_pos"], self.forces, command,
                         torch.zeros_like(s.down) if fall is None else fall, gravity=gravity,
                         knees=data["link_pos_w"][:, s.tracker.bodies[4:]],
                         wrists=data["link_pos_w"][:, s.tracker.bodies[2:4]], measured=command)

    def test_default_sources_rsi_and_partial_reset(self):
        s = self.create(-1, "late", n=2048)
        for k in (s.up, s.down):
            fractions = torch.bincount(s.source[k]) / k.sum()
            torch.testing.assert_close(fractions, torch.tensor([.15, .15, .70]), atol=.04, rtol=0)
            for b in (FULL, RSI):
                counts = torch.bincount(s.group[k & (s.source == b)] % 2)
                self.assertLessEqual(abs(int(counts[0]-counts[1])), 1)
        self.assertTrue((s.core_duration[s.source == RSI] >= 16).all())
        self.assertTrue((s.start_index[(s.source == FULL) & s.up] == 670).all())
        self.assertTrue((s.start_index[(s.source == FULL) & s.down] == 765).all())
        self.assertTrue((s.terrain.depth[(s.source == NATURAL) & s.down] >= 1.5).all())
        previous = s.command(self.ids, None)
        rows = self.ids[:3]
        s.reset(rows)
        s.initial(rows, self.origins[rows], self.stand[rows], self.q[rows], self.q[rows])
        torch.testing.assert_close(s.command(self.ids, None)[3:], previous[3:])

    def test_intent_speed_switch_and_clock(self):
        h = torch.cat([torch.zeros(4, 5), torch.ones(4, 5)], 1)
        actual, effective = entry_speed(h, torch.tensor([0, 2, 7, 10]), torch.full((4,), .8))
        torch.testing.assert_close(actual, torch.tensor([.8, 1., .6, .6]))
        self.assertTrue((effective <= 1.2).all())
        s = self.create(NATURAL, mode=[0, 2, 3, 4], max_cost=-1., min_confidence=2.)
        t = s.terrain
        data = s.sample(self.ids, self.origins)
        normal = t.edge_basis[:, :, 0]
        data["base_lin_vel_w"] = .6 * normal
        data["base_quat_w"] = self.root[:, 3:7]
        def move(distance):
            data["base_pos_w"] = self.origins + t.edge_origin - distance[:, None]*normal
            data["base_pos_w"][:, 2] += .75
        move(.5*(s.align_distance + s.threshold))
        self.tick(data)
        self.assertTrue((s.phase == ALIGN).all())
        torch.testing.assert_close(s.beta, torch.full((4,), .5))
        move(s.threshold-.01)
        done, row = self.tick(data)
        self.assertTrue(s.matched.all() and not done.any() and not row["active"].any())
        self.assertTrue((s.phase == CORE).all() and not s.amp_gate.any() and not s.walk_bc.any())
        torch.testing.assert_close(row["entry_speed"], torch.full((4,), .66))
        old = s.alpha.clone(), s.group.clone()
        self.assertEqual(s.frame.tolist(), [711., 711., 765., 765.])
        commands = s.command(self.ids, None)
        for _ in range(3):
            torch.testing.assert_close(s.command(self.ids, None), commands)
        self.tick(data)
        torch.testing.assert_close(s.frame, s.start_index + 1.2*s.alpha)
        for _ in range(15):
            self.tick(data)
        self.assertTrue((s.command(self.ids, None)[1:] != commands[1:]).any(1).all())
        torch.testing.assert_close(old[0], s.alpha)
        torch.testing.assert_close(old[1], s.group)

    def test_withdraw_and_unintended(self):
        s = self.create(NATURAL, mode=[1]*4)
        t = s.terrain
        data = s.sample(self.ids, self.origins)
        data["base_quat_w"] = self.root[:, 3:7]
        data["base_pos_w"] = self.origins + t.edge_origin - (s.threshold+.2)[:, None]*t.edge_basis[:, :, 0]
        self.tick(data)
        self.assertTrue((s.phase == APPROACH).all() and not s.beta.any())
        self.assertFalse(s.command(self.ids, None).any())
        data["base_pos_w"] += .22*t.edge_basis[:, :, 0]
        self.tick(data)
        self.assertFalse(s.entered.any())
        data["base_pos_w"] += s.threshold[:, None]*t.edge_basis[:, :, 0]
        done, score = self.tick(data)
        self.assertTrue(done.all() and score["unintended"].all() and not score["failed"].any())

    def test_early_plant_and_cancellation_at_entry(self):
        s = self.create(NATURAL, mode=[1, 1, 0, 0])
        # A DOWN foot has already borne weight on the ground before the
        # pelvis moves inside 0.235 m. This is not an illegal crossing.
        s.frame[s.down] = 812.
        data = s.sample(self.ids, self.origins)
        data["base_quat_w"] = self.root[:, 3:7]
        normal = s.terrain.edge_basis[:, :, 0]
        data["base_pos_w"] = self.origins + s.terrain.edge_origin - (s.threshold+.40)[:, None]*normal
        self.forces[s.down, :2, 2] = 240.
        self.tick(data)
        done, row = self.tick(data)
        self.assertTrue(row["first_foot"][s.down].all() and not done.any())
        # UP row 0 stops just inside the zone, row 1 pauses then restarts.
        s.commands.approach[1] = RESTART
        s.commands.requires_cross[1] = True
        s.commands.pause[1] = 1
        data["base_pos_w"] += .42*normal
        done, row = self.tick(data)
        self.assertFalse(done.any())
        self.assertTrue(torch.equal(s.entered, s.down))
        self.assertFalse(s.command(self.ids, None)[s.up].any())
        _, row = self.tick(data)
        self.assertEqual(s.entered.tolist(), [False, True, True, True])
        self.assertTrue(s.command(self.ids, None)[1, 0] > .15)

    def test_both_direction_ankle_tracking(self):
        s = self.create(FULL, "late")
        data = s.sample(self.ids, self.origins)
        data["base_pos_w"] += .10*s.terrain.edge_basis[:, :, 0]
        data["link_pos_w"] += .10*s.terrain.edge_basis[:, None, :, 0]
        def score(alpha):
            s.tracker.alpha = alpha
            ref = s.sample(self.ids, self.origins)
            w, x, y, z = data["base_quat_w"].unbind(1)
            gravity = torch.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), 1)
            limbs = data["link_pos_w"][:, s.tracker.bodies].split(2, dim=1)
            return s.tracker.score(ref, s.terrain.edge_basis, data["base_pos_w"], data["base_lin_vel_w"],
                                   gravity, *limbs, data["joint_pos"])
        torch.testing.assert_close(score(0.)-score(.5), torch.full((4,), .2*(1.-torch.exp(torch.tensor(-.0025/.15**2)))))

    def test_auxiliary_terminal_and_rsi(self):
        s = self.create(FULL)
        data = s.sample(self.ids, self.origins)
        self.forces[:, 4, 2] = 31.
        self.assertFalse(self.tick(data)[0].any())
        self.forces[0, 4, 2] = 30.
        self.forces[1, 4, 2] = 0.
        self.forces[1, 2, 2] = 31.
        done, score = self.tick(data, fall=self.ids == 3)
        self.assertEqual(done.tolist(), [False, True, True, True])
        self.assertEqual(score["failed"].tolist(), [False, False, False, True])
        self.assertFalse(score["recover"].any())
        self.assertTrue(score["wrist_support"][2])
        self.assertEqual(s.rsi.pending[:, :, 1].sum(), 3.)
        s.rsi.update()
        state = s.rsi.state_dict()
        other = self.create(FULL, n=6)
        other.rsi.load_state_dict(state)
        self.assertTrue(torch.equal(other.rsi.visits, s.rsi.visits))

    def test_endpoint_grace_and_post_fall(self):
        s = self.create(FULL, recovery_grace_s=.04)
        s.local_steps[:] = s.core_duration - 1
        data = s.sample(self.ids, self.origins)
        done, row = self.tick(data)
        self.assertTrue(not done.any() and (s.phase == RECOVERY).all() and row["tracking"].gt(0).all())
        self.assertFalse(self.tick(data)[1]["tracking"].any())
        done, row = self.tick(data)
        self.assertTrue(done.all() and row["core_timeout"].all() and row["failed"].all())
        s = self.create(FULL)
        s.phase[:] = FOLLOW
        s.recovered[:] = s.completed[:] = True
        s.follow_steps[:] = s.post_length - 1
        s.response_ticks[:] = s.valid_tail[:] = s.tail
        done, row = self.tick(s.sample(self.ids, self.origins), fall=torch.ones_like(s.down))
        self.assertTrue(done.all() and row["complete_then_fall"].all() and not row["follow_success"].any())
        self.assertFalse(s.rsi.pending.any())

    def test_last_tick_recovery_and_short_platform(self):
        for source in (FULL, RSI):
            s = self.create(source, "short", mode=[0]*4)
            available = s.follow_available.clone()
            self.assertFalse(s.commands.fits[s.up, 0].any())
            self.assertTrue(available[s.down].all())
            # Give the support classifier two live contacts and first-foot
            # history. On the last CORE tick the other foot is bearing alone.
            s.frame[:] = torch.where(s.down, 812., 767.)
            data = s.sample(self.ids, self.origins)
            data["base_lin_vel_w"][:, 2] = 0.
            contacts = self.cache.contacts[s.group, s.frame.long()-self.cache.start[s.group]]
            self.forces[:, :2, 2] = 240.*contacts
            s.metrics.supported[:] = s.metrics.crossed[:] = True
            s.metrics.first[:] = (~contacts).long()
            s.local_steps[:] = s.core_duration - 2
            self.tick(data)
            _, row = self.tick(data)
            self.assertTrue(row["reference_done"].all() and row["active"].all())
            self.assertTrue(row["recover"].all() and row["tracking"].gt(0.).all())
            self.assertTrue((s.phase == FOLLOW).all())
            self.assertFalse(s.live_command[s.up, 0].any())
            torch.testing.assert_close(row["follow_available"], available)
            _, after = self.tick(data)
            self.assertFalse(after["recover"].any() or after["tracking"].any())


if __name__ == "__main__":
    unittest.main()
