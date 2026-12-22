"""Exercise Fusion command events, state writes, rewards and probes without Kit."""

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.tests.test_amp_commands import commands
from scripts.tests.test_amp_rsi import ResetScene, math_api
from scripts.tools.compare_tienkung_rewards import definitions


LOCO = Path(__file__).resolve().parents[2] / "source/instinctlab/instinctlab/tasks/locomotion"


def _mdp(name):
    spec = importlib.util.spec_from_file_location("test_fusion." + name, LOCO / f"mdp/{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"test_fusion.amp_commands": commands, "isaaclab.utils.math": math_api,
                                  "isaaclab.utils": SimpleNamespace(configclass=lambda cls: cls)}):
        spec.loader.exec_module(module)
    return module


fusion = _mdp("fusion_commands")
rewards = _mdp("fusion_rewards")
FusionReferenceReset = _mdp("fusion_rsi").FusionReferenceReset


def make_term(size, **overrides):
    cfg = fusion.FusionVelocityCommandCfg()
    cfg.rel_standing_envs, cfg.rel_heading_envs, cfg.heading_command = .15, 0., False
    x, y, z = commands.COMMAND_RANGES
    cfg.ranges = SimpleNamespace(lin_vel_x=x, lin_vel_y=y, ang_vel_z=z)
    for name, value in overrides.items():
        setattr(cfg, name, value)
    scene = ResetScene(size)
    scene.data.root_lin_vel_w = scene.root[:, 7:10]
    scene.data.root_ang_vel_w = scene.root[:, 10:13]
    scene.data.heading_w = torch.zeros(size)
    scene.sensors = {"contact_forces": SimpleNamespace(
        body_names=["right_ankle_roll_link", "pelvis", "left_ankle_roll_link"],
        data=SimpleNamespace(net_forces_w=torch.zeros(size, 3, 3), current_air_time=torch.zeros(size, 3)))}
    env = SimpleNamespace(num_envs=size, step_dt=.02, common_step_counter=0, scene=scene,
                          reset_terminated=torch.zeros(size, dtype=torch.bool),
                          reset_time_outs=torch.zeros(size, dtype=torch.bool))
    env.command_manager = SimpleNamespace(get_command=lambda _: term.vel_command_b, get_term=lambda _: term)
    term = fusion.FusionVelocityCommand(cfg, env)
    return term


def step(term, fall=(), timeout=()):
    """Keep the manager's Isaac ordering, including same-step partial auto-reset."""
    env = term._env
    term.record_sent(term.vel_command_b)
    env.common_step_counter += 1
    env.reset_terminated.zero_()
    env.reset_time_outs.zero_()
    env.reset_terminated[list(fall)] = True
    env.reset_time_outs[list(timeout)] = True
    if fall or timeout:
        term.reset(torch.tensor([*fall, *timeout]))
    term.compute(.02)


SHORT = dict(prepare_time=(.04, .04), translation_time=(.06, .06), turn_time=(.04, .04),
             pause_a=(.02, .02), pause_b=(.02, .02), stop_b=(.02, .02))


class FusionCommandTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_play_keyboard_drives_goal_arrow_and_velocity_reward(self):
        term = make_term(1, sequence_fraction=0.)
        env = term._env
        obs = torch.zeros(1, 368)
        for goal in ((-.5, 0., 0.), (0., .3, -.5), (0., 0., 0.)):
            term.reset()
            term.is_standing_env.fill_(True)
            term.time_left.zero_()
            obs[:, 272:275] = torch.tensor(goal)
            term.set_keyboard_command(obs[:, 272:275])
            env.scene.data.root_lin_vel_w[:, :2] = obs[:, 272:274]
            self.assertEqual(rewards.dual_speed_tracking(env, "base_velocity", .35, .5).item(), 1.)
            env.common_step_counter += 1
            term.compute(.02)
            torch.testing.assert_close(env.command_manager.get_command("base_velocity"), obs[:, 272:275])
            self.assertFalse(term.is_standing_env.any())

    def test_reset_distribution_and_full_range_ordinary_draws(self):
        term = make_term(80000)
        term.reset()
        mask = term.sequence >= 0
        self.assertAlmostEqual(mask.float().mean().item(), .25, delta=.005)
        self.assertTrue((term.vel_command_b[mask] == 0).all())
        self.assertTrue(((term.duration_steps[mask] >= 75) & (term.duration_steps[mask] <= 125)).all())
        self.assertTrue(((term.time_left[~mask] >= 5) & (term.time_left[~mask] <= 10)).all())
        torch.testing.assert_close(term.sequence[mask].bincount() / mask.sum(), torch.full((3,), 1/3),
                                   rtol=0, atol=.01)
        group = term.group[~mask]
        torch.testing.assert_close(group.bincount() / len(group), torch.tensor(commands.GROUP_PROBABILITIES),
                                   rtol=0, atol=.006)
        for label, axis, sign in ((5, 0, -1), (6, 1, 1), (7, 1, -1)):
            selected = term.vel_command_b[term.group == label]
            magnitude = selected[:, axis] * sign
            self.assertTrue((selected[:, [1-axis, 2]] == 0).all())
            self.assertTrue(((magnitude >= .15) & (magnitude <= .7)).all())
            self.assertAlmostEqual((magnitude < .5).float().mean().item(), .50, delta=.025)
            self.assertAlmostEqual((magnitude == .5).float().mean().item(), .25, delta=.025)
            self.assertGreater(magnitude.max(), .69)
        step(term)
        stats = term.rollout_stats()
        self.assertEqual(stats["Sequence/starts"], mask.sum())
        self.assertEqual(stats["Commands/reset_count"], 80000)
        self.assertEqual(term.rollout_stats(), {})

    def test_manager_sequence_order_switch_attribution_and_no_teleport(self):
        term = make_term(120, sequence_fraction=1., **SHORT)
        term.reset()
        env = term._env
        seq = term.sequence.clone()
        mirror = term.mirror.clone()
        root = env.scene.root.clone()
        forces = env.scene.sensors["contact_forces"].data.net_forces_w
        forces[:, 2, 2] = 20  # left-only support; the sensor's order differs from the robot
        plan = [[0, 0, 5, 5, 5, 0, 6, 6, 6],
                [0, 0, 1, 1, 1, 0, 5, 5, 5, 0],
                [0, 0, 6, 6, 6, 7, 7, 7, 2, 2, 1, 1, 1]]
        for clock in range(13):
            for i, row in enumerate(plan):
                take = seq == i
                if clock >= len(row):
                    self.assertTrue((term.sequence[take] == -1).all())
                    continue
                kind = row[clock]
                expected = torch.where(mirror[take] & (kind >= 6), 13 - kind, kind)
                self.assertTrue((term.group[take] == expected).all())
                values = term.vel_command_b[take].abs().sum(1)
                if kind == 0:
                    self.assertTrue((values == 0).all())
                else:
                    lo, hi = {1: (.4, 1.), 2: (.5, 1.2)}.get(kind, (.2, .6))
                    self.assertTrue(((values >= lo) & (values <= hi)).all())
                    self.assertTrue(((term.vel_command_b[take] != 0).sum(1) == 1).all())
            # Perfect tracking. Reward should use the pre-switch command even
            # for the very last control step before a new instruction.
            env.scene.data.root_lin_vel_w[:, :2] = term.vel_command_b[:, :2]
            env.scene.data.root_ang_vel_w[:, 2] = term.vel_command_b[:, 2]
            if clock == 1:
                env.scene.data.root_lin_vel_w[:, 0] = .5
                before = rewards.dual_speed_tracking(env, "base_velocity", .35, .5)
            step(term)
            if clock == 1:
                self.assertTrue(torch.all(before < .3))
                self.assertTrue((term.group != 0).all())
                self.assertTrue((term.age_steps == 0).all())
        torch.testing.assert_close(env.scene.root[:, :7], root[:, :7])
        self.assertTrue((term.sequence < 0).all())
        stats = term.rollout_stats()
        expected_segments = 120 * 5 - (seq == 0).sum()
        self.assertEqual(stats["Sequence/segments_complete"], expected_segments)
        self.assertEqual(stats["Sequence/complete"], 120)
        self.assertEqual(stats["Sequence/incoming_left"], expected_segments - 120)
        self.assertEqual(stats["Sequence/interrupted_fraction"], 0)
        self.assertEqual(stats["Commands/reset_count"], 120)
        self.assertGreater(stats["Sequence/C/s2_progress"], .012)
        self.assertEqual(stats["Sequence/B/s1_count"], (seq == 1).sum())
        self.assertEqual(stats["Sequence/sync_landing_per_s"], 0)

    def test_interrupted_sequences_and_resume_keep_fresh_commands(self):
        term = make_term(8, sequence_fraction=1., **SHORT)
        term.reset()
        step(term)
        first = term.vel_command_b.clone()
        clock = term.time_left.clone()
        state = term.curriculum_state_dict()
        state["steps"] = state["total_steps"]
        term.load_curriculum_state_dict(state)
        torch.testing.assert_close(term.vel_command_b, first)
        torch.testing.assert_close(term.time_left, clock)
        step(term, fall=(1,), timeout=(3,))
        self.assertEqual(term.time_left[[1, 3]].tolist(), torch.full((2,), .04).tolist())
        self.assertTrue((term.segment[[1, 3]] == 0).all())
        self.assertTrue((term.segment[[0, 2, 4, 5, 6, 7]] == 1).all())
        stats = term.rollout_stats()
        self.assertEqual(stats["Sequence/timeouts"], 1)
        self.assertEqual(stats["Sequence/falls"], 1)
        self.assertEqual(stats["Sequence/interrupted_fraction"], 1)
        self.assertEqual(stats["Sequence/segments_complete"], 6)
        self.assertEqual(term.hold_range, (2., 5.))
        # The next rollout begins with exactly two fresh start draws.
        step(term)
        self.assertEqual(term.rollout_stats()["Sequence/starts"], 2)

    def test_ordinary_only_clock_and_support(self):
        term = make_term(64, sequence_fraction=0.)
        term.reset()
        step(term)
        term.time_left[:2] = .01
        term.record_sent(term.vel_command_b)
        term._env.common_step_counter += 1
        term._env.scene.sensors["contact_forces"].data.net_forces_w[:, :, 2] = 15.
        term.compute(.02)
        step(term)
        self.assertTrue((term.sequence < 0).all())
        self.assertTrue((term.command_counter[:2] == 2).all())
        stats = term.rollout_stats()
        self.assertEqual(stats["Commands/timed_count"], 2)
        self.assertEqual(stats["Sequence/step_fraction"], 0.)
        self.assertAlmostEqual(stats["Sequence/air_fraction"].item(), 1/3, places=6)
        self.assertAlmostEqual(stats["Sequence/sync_landing_per_s"].item(), 50/3, places=4)


class FusionRewardTests(unittest.TestCase):
    @staticmethod
    def _feet(commands):
        size = len(commands)
        term = make_term(size)
        term.vel_command_b[:] = torch.tensor(commands)
        scene = term._env.scene
        data = scene.data
        data.body_link_pos_w = torch.zeros(size, 3, 3)
        data.body_link_pos_w[..., 2] = scene.env_origins[:, 2:3] + .035
        data.body_link_quat_w = torch.zeros(size, 3, 4)
        data.body_link_quat_w[..., 0] = 1.
        data.body_link_vel_w = torch.zeros(size, 3, 6)
        data.body_link_vel_w[:, 1, :2] = 100.  # unrelated link, must be ignored
        return term._env

    @staticmethod
    def _clearance(env):
        feet = SimpleNamespace(name="robot", body_ids=[2, 0])
        return rewards.feet_clearance(env, feet, "base_velocity", .1, .1, (.04, 0., -.035))

    def test_clearance_command_gate_and_two_foot_sum(self):
        env = self._feet([[0., 0., 0.], [0., 0., .1], [.1, 0., 0.], [0., 0., -.6],
                          [0., .4, 0.], [-.3, 0., 0.], [.03, .04, .06], [.05, .05, 0.]])
        v = env.scene.data.body_link_vel_w
        v[:, 0, :3] = torch.tensor([.3, .4, 1.])
        v[:, 2, 1] = -.25
        # Sum two feet. Both horizontal signs and pure yaw are active. Strict
        # threshold uses norm(v_xy) + abs(wz), not norm([vx, vy, wz]).
        torch.testing.assert_close(self._clearance(env),
                                   torch.tensor([0., 0., 0., .075, .075, .075, .075, 0.]), atol=2e-6, rtol=0.)

    def test_clearance_tracks_sole_height_and_never_rewards_static_lift(self):
        env = self._feet([[0., -.5, 0.]] * 5)
        data = env.scene.data
        data.body_link_pos_w[:, 2, 2] += torch.tensor([0., .05, .10, .15, .20])
        data.body_link_vel_w[:4, 2, 0] = -.8
        data.body_link_vel_w[:, 2, 2] = 2.
        cost = self._clearance(env)
        torch.testing.assert_close(cost, torch.tensor([.08, .04, 0., .04, 0.]), atol=2e-6, rtol=0.)
        self.assertTrue((cost >= 0.).all())

    def test_turn_in_place_uses_rotated_site_velocity(self):
        env = self._feet([[0., 0., 1.]] * 3)
        data = env.scene.data
        # Unit yaw rate at a stationary ankle gives 4 cm/s at the foot site.
        # After a 90 degree yaw a +x translation cancels that velocity.
        data.body_link_vel_w[:, 0, 5] = 1.
        data.body_link_quat_w[1, 0] = torch.tensor([1., 0., 0., 1.]) / math.sqrt(2.)
        data.body_link_vel_w[1, 0, 0] = .04
        # Pitch +90 degrees rotates (0.04, 0, -0.035) to (-0.035, 0, -0.04).
        data.body_link_quat_w[2, 0] = torch.tensor([1., 0., 1., 0.]) / math.sqrt(2.)
        torch.testing.assert_close(self._clearance(env), torch.tensor([.004, 0., .105 * .035]),
                                   atol=2e-6, rtol=0.)

    def test_two_scales_and_flight_gate(self):
        term = make_term(9)
        env = term._env
        term.vel_command_b[:] = torch.tensor([[.3, 0., 0.], [-.5, 0., 0.], [0., .1, 0.], [0., -.75, 0.],
                                              [0., .76, 0.], [0., .5, .35], [.3, 0., 0.], [.3, 0., 0.], [0., 0., 0.]])
        env.scene.data.heading_w[:] = math.pi / 2
        env.scene.data.root_lin_vel_w[6, 1] = .3
        track = rewards.dual_speed_tracking(env, 'base_velocity', .35, .5)
        self.assertAlmostEqual(track[6].item(), 1.)
        self.assertAlmostEqual(1.5 * (1 - track[0].item()), .617, delta=.001)
        self.assertAlmostEqual(1.5 * (1 - track[1].item()), 1.127, delta=.001)
        sensor = env.scene.sensors["contact_forces"].data
        sensor.current_air_time[:, [0, 2]] = .065
        sensor.current_air_time[6, 0] = .06
        sensor.current_air_time[7, 2] = .0
        value = rewards.flight_low_speed(env, "base_velocity", SimpleNamespace(name="contact_forces", body_ids=[2, 0]),
                                         (.1, .75), .35, .06)
        self.assertEqual(value.tolist(), [1, 1, 1, 1, 0, 0, 0, 0, 0])


class FusionResetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_exact_relaxed_and_unavailable_directions(self):
        from instinct_rl.amp_motion import BACK, LEFT, PIVOT_R, STAND

        rsi = FusionReferenceReset(1.)
        rsi.motions = SimpleNamespace(
            reset_labels=torch.tensor([BACK, BACK, BACK, LEFT, PIVOT_R, STAND]),
            reset_velocity=torch.tensor([[-.3, 0., 0.], [-.45, 0., 0.], [-.53, 0., 0.],
                                         [0., .5, 0.], [0., 0., -.8], [0., 0., 0.]]),
            reset_xy=torch.tensor([[-.3, .02], [.3, 0.], [-.53, 0.], [0., .4], [0., 0.], [0., 0.]]),
            reset_sustained=torch.tensor([1, 1, 0, 1, 1, 1]).bool(),
        )
        command = torch.tensor([[-.3, 0., 0.], [-.45, 0., 0.], [-.53, 0., 0.], [0., .55, 0.],
                                [0., -.2, 0.], [0., 0., 1.], [0., 0., -1.], [0., 0., 0.]])
        ids, hit, relaxed = rsi.match(command)
        self.assertEqual(hit.tolist(), [True, True, False, True, False, False, True, True])
        self.assertEqual(relaxed.nonzero().flatten().tolist(), [1])
        self.assertEqual(ids[hit].tolist(), [0, 0, 3, 4, 5])
        self.assertEqual(rsi.match(command[:0])[0].numel(), 0)
        with self.assertRaises(ValueError):
            FusionReferenceReset(1.1)

    def test_real_library_yaw_floor_and_sequence_exclusion(self):
        from instinct_rl.amp_fusion.data import FusionLibrary

        root = Path(__file__).resolve().parents[2]
        library = FusionLibrary(root / "data/amp_fusion/v1/manifest.json", "cpu")
        term = make_term(40000)
        term.reset()
        scene = term._env.scene
        # Avoid a large env-origin z hiding millimetre-scale FK differences.
        scene.env_origins.zero_()
        scene.root[:, :3] = torch.tensor([.23, -.1, .72])
        scene.root[:, 3] = scene.root[:, 6] = 2**-.5
        original = scene.root.clone()
        rsi = FusionReferenceReset(.5)
        rsi.motions = library
        indices = torch.randperm(40000)[:32000]
        with patch.object(rsi, "match", wraps=rsi.match) as sample:
            rsi.apply(scene, indices, term)
        self.assertEqual(sample.call_count, 1)
        stats = rsi.rollout_stats()
        self.assertEqual(stats["RSI/reset_count"], 32000)
        self.assertAlmostEqual(stats["RSI/request_fraction"].item(), .375, delta=.015)
        self.assertTrue(.25 < stats["RSI/hit_fraction"] < .375)
        self.assertGreater(stats["RSI/hits/mixed"], 0)
        self.assertGreater(stats["RSI/hits/adjust"], 0)
        self.assertEqual(stats["RSI/requests/side_right"], stats["RSI/hits/side_right"])
        self.assertEqual(rsi.rollout_stats()["RSI/reset_count"], 0)
        changed = (scene.root != original).any(dim=1)
        self.assertEqual(changed.sum(), stats["RSI/hits"])
        eligible = torch.zeros_like(changed)
        eligible[indices] = term.sequence[indices] == -1
        self.assertFalse((changed & ~eligible).any())
        torch.testing.assert_close(scene.root[:, :2], original[:, :2])
        w, x, y, z = scene.root[changed, 3:7].T
        angle = torch.atan2(2*(w*z + x*y), 1-2*(y*y + z*z))
        vx, vy = scene.root[changed, 7:9].T
        dx = angle.cos()*vx + angle.sin()*vy
        dy = angle.cos()*vy - angle.sin()*vx
        group = term.group[changed]
        self.assertTrue((dx[group == 1] > dy[group == 1].abs()).all())
        self.assertTrue((-dx[group == 5] > dy[group == 5].abs()).all())
        self.assertTrue((dy[group == 6] > dx[group == 6].abs()).all())
        self.assertTrue((-dy[group == 7] > dx[group == 7].abs()).all())
        # Reproduce exact writes with an explicit match and compare both local
        # velocities, the FK-corrected floor height and the entire joint state.
        rsi.probability = 1.
        ids = torch.tensor([0, 1])
        selection = torch.tensor([4, 301])
        term.sequence[ids] = -1
        scene.root[ids] = original[ids]
        hit = torch.ones(2, dtype=torch.bool)
        with patch.object(rsi, "match", return_value=(selection, hit, ~hit)):
            rsi.apply(scene, ids, term)
        pose = library.reset_poses[selection]
        frames = library.reset_frames[selection]
        torch.testing.assert_close(scene.root[ids, 2], pose[:, 0])
        torch.testing.assert_close(scene.joints[ids], frames[:, 9:])
        orientation = math_api.quat_mul(original[ids, 3:7], pose[:, 1:])
        torch.testing.assert_close(scene.root[ids, 3:7], orientation)
        for start in (0, 3):
            expected = math_api.quat_apply(orientation, frames[:, start:start+3])
            torch.testing.assert_close(scene.root[ids, 7+start:10+start], expected)

    def test_runtime_reset_generation_and_signed_joint_probe(self):
        from instinct_rl.amp_features import G1_JOINT_ORDER

        class Base:
            def load_managers(self):
                pass

            def _reset_idx(self, ids):
                pass

        cfg = definitions(LOCO / "config/g1/omni_loco_amp_fusion_env_cfg.py", {"G1OmniLocoAmpFusionEnv"},
                          InstinctRlEnv=Base, FusionReferenceReset=FusionReferenceReset,
                          G1_JOINT_ORDER=G1_JOINT_ORDER, torch=torch)
        env = cfg.G1OmniLocoAmpFusionEnv()
        env.num_envs, env.device, env.common_step_counter = 3, "cpu", 0
        env.cfg = SimpleNamespace(rsi_probability=0., rsi_speed_tolerances=(.1, .2),
                                  rsi_yaw_tolerances=(.2, .35), rsi_mix_candidates=64)
        env._validate_fusion_contract = lambda: None
        env.load_managers()
        env.common_step_counter = 42
        env._reset_idx(torch.tensor([0, 2]))
        env.common_step_counter += 1
        self.assertEqual(env.amp_first_action.tolist(), [True, False, True])
        self.assertEqual(env.fusion_reset_generation.tolist(), [1, 0, 1])
        offset = torch.randn(3, 29)
        action = SimpleNamespace(_joint_names=G1_JOINT_ORDER, _joint_ids=slice(None), _offset=offset,
                                 raw_actions=torch.zeros_like(offset), _scale=1.,
                                 cfg=SimpleNamespace(use_default_offset=True, clip=None))
        action.process_actions = lambda raw: setattr(action, "processed_actions", offset + raw)
        env.action_manager = SimpleNamespace(total_action_dim=29, get_term=lambda _: action)
        env.scene = {"robot": SimpleNamespace(joint_names=G1_JOINT_ORDER,
                                               data=SimpleNamespace(default_joint_pos=offset))}
        env._probe_actions()
        torch.testing.assert_close(action.processed_actions, offset)
        action.process_actions = lambda raw: setattr(action, "processed_actions", offset + raw.abs())
        with self.assertRaisesRegex(RuntimeError, "signed joint"):
            env._probe_actions()


if __name__ == "__main__":
    unittest.main()
