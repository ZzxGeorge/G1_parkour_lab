"""CPU checks of the optional Fusion turn and sidestep rates at the manager boundary."""

import math
from types import SimpleNamespace
import unittest

import torch

from scripts.tests import test_amp_fusion_env as fixture


rewards = fixture.rewards
ROBOT = SimpleNamespace(name="robot", body_ids=[0, 2])
SENSOR = SimpleNamespace(name="contact_forces", body_ids=[2, 0])
SITE = (.04, 0., -.035)
TURN = (.08, .35)
SIDE = (.08, .15, .20)
CMD = "base_velocity"


def _scene(commands):
    """Right support, left swing, perfect tracking, opposite link/sensor index order."""
    env = fixture.FusionRewardTests._feet(commands)
    data = env.scene.data
    command = env.command_manager.get_command(CMD)
    data.root_lin_vel_w[:, :2] = command[:, :2]
    data.root_ang_vel_w[:, 2] = command[:, 2]
    data.body_link_pos_w[:, 0, 2] += .05
    data.body_link_vel_w[:, 0, 0] = .25
    data.body_link_vel_w[:, 1, 5] = 100.
    sensor = env.scene.sensors[SENSOR.name].data
    sensor.net_forces_w[:, 0, 2] = 70.
    sensor.net_forces_w[:, 1, :] = 500.
    sensor.current_air_time[:, 2] = .1
    sensor.current_contact_time = torch.zeros_like(sensor.current_air_time)
    sensor.current_contact_time[:, 0] = .1
    return env, data, sensor


def _spin(env):
    return rewards.loaded_foot_spin(env, CMD, SENSOR, ROBOT, TURN, SIDE, (10., 70.), .15, 1.6)


def _swing(env):
    return rewards.moving_swing_clearance(env, CMD, SENSOR, ROBOT, TURN, SIDE, SITE,
                                         30., 5., .04, (.01, .045), .08, .25, (.30, .45), .5, .05)


def _flight(env):
    return rewards.turn_flight(env, CMD, SENSOR, TURN, .06)


def _mixed(env, rate, weight):
    """Emulate the manager's scalar multiplication, then call the actual Fusion mixer."""
    from instinct_rl.amp_fusion.learner import mix_rewards

    task = rate * weight * env.step_dt
    mixed, _, _ = mix_rewards(task, torch.zeros_like(task), torch.zeros_like(task, dtype=torch.bool),
                              task_weight=.70, style_scale=4.)
    return mixed[:, 0]


class FusionStepRewardTests(unittest.TestCase):
    def test_command_boundaries_including_mixed_and_standing_rows(self):
        env, data, sensor = _scene([
            (0., 0., 0.), (.5, 0., 0.), (-.3, 0., 0.), (.08, 0., .35), (0., -.08, -.35),
            (.06, .06, .5), (0., 0., .349), (.08, .15, .20), (-.08, -.15, -.20),
            (.081, .5, 0.), (0., -.149, 0.), (0., -.2, .201), (.5, .5, 1.),
        ])
        data.body_link_vel_w[:, 2, 5] = 1.
        active = torch.tensor([0., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 0., 0.])
        torch.testing.assert_close(_spin(env), .85 * active)
        torch.testing.assert_close(_swing(env), math.tanh(1.) * active)
        sensor.current_air_time[:, SENSOR.body_ids] = .08
        torch.testing.assert_close(_flight(env), active * (torch.arange(len(active)) < 5))
        self.assertFalse(hasattr(env, "fusion_step_diagnostics"))

    def test_spin_load_ramp_deadzone_cap_and_once_only_weight_dt(self):
        env, data, sensor = _scene([(0., 0., -1.)] * 8)
        env.fusion_step_diagnostics = {}
        data.body_link_vel_w[:, 2, 5] = torch.tensor([-1., -1., 1., .15, .10, 1., 1., -5.])
        data.body_link_vel_w[:, 0, 5] = 1.  # airborne, except double support on row 1
        sensor.net_forces_w[:, 0, :2] = 1000.  # enormous tangential forces must not load a foot
        sensor.net_forces_w[:, 0, 2] = torch.tensor([70., 80., 40., 70., 70., -70., 10., 90.])
        sensor.net_forces_w[1, 2, 2] = 100.
        sensor.current_contact_time[1, 2] = .1
        sensor.current_air_time[1, 2] = 0.
        value = _spin(env)
        torch.testing.assert_close(value, torch.tensor([.85, 1.6, .425, 0., 0., 0., 0., 1.6]))
        torch.testing.assert_close(env.fusion_step_diagnostics["spin_unclipped"][[1, 7]], torch.tensor([1.7, 4.85]))
        torch.testing.assert_close(_mixed(env, value[:2], -.12), torch.tensor([-.001428, -.002688]))
        self.assertEqual(_swing(env)[1], 0.)

    def test_pivot_about_stationary_site_costs_only_when_loaded(self):
        env, data, sensor = _scene([(0., 0., 1.)] * 2)
        # Yaw the foot by 90 deg. Omega cross r is now (-.04, 0, 0).
        data.body_link_quat_w[:, 0] = torch.tensor([1., 0., 0., 1.]) / math.sqrt(2.)
        data.body_link_vel_w[:, 0, 0] = .04
        data.body_link_vel_w[:, 0, 5] = 1.
        sensor.net_forces_w[0, 2, 2] = 70.
        sensor.current_contact_time[0, 2] = .1
        sensor.current_air_time[0, 2] = 0.
        data.body_lin_vel_w = torch.full_like(data.body_link_pos_w, 100.)  # COM should be irrelevant
        old = rewards.feet_clearance(env, ROBOT, CMD, .10, .10, SITE)
        torch.testing.assert_close(old, torch.zeros(2), atol=1e-7, rtol=0.)
        torch.testing.assert_close(_spin(env), torch.tensor([.85, 0.]))
        torch.testing.assert_close(_swing(env), torch.tensor([0., math.tanh(.08 / .25)]))

    def test_contact_and_air_clocks_force_boundaries_and_first_touch(self):
        env, _, sensor = _scene([(0., .3, 0.)] * 8)
        env.fusion_step_diagnostics = {}
        sensor.net_forces_w[:2, 0, 2] = torch.tensor([30., 30.01])
        sensor.net_forces_w[1:3, 2, 2] = torch.tensor([4.99, 5.])
        sensor.current_contact_time[1, 0] = sensor.current_air_time[1, 2] = .04
        sensor.current_contact_time[3, 0] = .039
        sensor.current_air_time[4, 2] = .039
        sensor.current_contact_time[5:, 2] = torch.tensor([.005, .02, .025])
        expected = torch.arange(8) == 1
        torch.testing.assert_close(_swing(env), expected.float() * math.tanh(1.))
        log = env.fusion_step_diagnostics
        torch.testing.assert_close(log["valid_swing"][:, 0], expected)
        self.assertFalse(log["valid_swing"][:, 1].any())
        self.assertEqual(log["landing"].nonzero().tolist(), [[5, 0], [6, 0]])

    def test_relative_lift_motion_and_overlong_suspension(self):
        env, data, sensor = _scene([(0., 0., 1.)] * 9)
        # Different floors, both feet shifted up equally, only the difference counts.
        data.body_link_pos_w[:, 2, 2] += .06
        data.body_link_pos_w[:, 0, 2] = data.body_link_pos_w[:, 2, 2] + torch.tensor(
            [-.02, .01, .0275, .045, .10, .10, .10, .10, .10])
        sensor.current_air_time[4:, 2] = torch.tensor([.30, .375, .45, 1., .12])
        data.body_link_vel_w[8, 0, :3] = torch.tensor([0., 0., 2.])  # no horizontal or yaw motion
        expected = torch.tensor([0., 0., .5, 1., 1., .5, 0., 0., 0.]) * math.tanh(1.)
        torch.testing.assert_close(_swing(env), expected, atol=3e-5, rtol=0.)

    def test_actual_progress_uses_yaw_frame_lateral_or_world_turn_rate(self):
        env, data, _ = _scene([(0., .5, 0.), (0., -.5, 0.), (0., .5, .2), (0., .5, 0.),
                               (0., 0., 1.), (0., 0., -1.), (0., 0., 1.), (0., 0., -.5)])
        data.heading_w[:] = math.pi / 2
        data.root_lin_vel_w[:4, 0] = torch.tensor([-.25, .125, .5, 0.])
        data.root_lin_vel_w[:4, 1] = 0.
        data.root_ang_vel_w[4:, 2] = torch.tensor([.25, -2., -.4, 0.])
        data.root_ang_vel_b = torch.full_like(data.root_ang_vel_w, -1.)
        expected = torch.tensor([1., .5, 0., 0., .5, 1., 0., 0.]) * math.tanh(1.)
        torch.testing.assert_close(_swing(env), expected)
        torch.testing.assert_close(_mixed(env, _swing(env), .20), expected * .0028)

    def test_mirrored_feet_and_command_changes_refresh_diagnostics(self):
        env, data, sensor = _scene([(0., -.5, 0.), (0., .5, 0.)])
        env.fusion_step_diagnostics = {}
        data.body_link_vel_w[:, 2, 5] = torch.tensor([.75, -.75])
        for values in (data.body_link_pos_w, data.body_link_vel_w, sensor.net_forces_w,
                       sensor.current_air_time, sensor.current_contact_time):
            values[1] = values[1].flip(0)
        torch.testing.assert_close(_swing(env), torch.full((2,), math.tanh(1.)))
        torch.testing.assert_close(_spin(env), torch.full((2,), .6))
        log = env.fusion_step_diagnostics
        torch.testing.assert_close(log["foot_omega_z"], torch.tensor([[0., .75], [-.75, 0.]]))
        torch.testing.assert_close(log["site_z"], .05 * torch.eye(2))
        torch.testing.assert_close(log["valid_swing"], torch.eye(2, dtype=torch.bool))
        command = env.command_manager.get_command(CMD)
        command.zero_()  # repeat reward evaluation without incrementing common_step_counter
        self.assertFalse(_swing(env).any() or _spin(env).any() or _flight(env).any())
        self.assertFalse(log["side"].any() or log["turn"].any())
        self.assertTrue(all(torch.isfinite(value).all() for value in log.values()))

    def test_double_flight_strict_threshold_and_no_side_double_charge(self):
        env, data, sensor = _scene([(0., 0., 1.), (0., 0., -1.), (0., 0., 1.), (0., -.3, 0.), (0., 0., 0.)])
        sensor.current_contact_time.zero_()
        sensor.net_forces_w.zero_()
        sensor.current_air_time[:, 0] = torch.tensor([.065, .06, .055, .10, .10])
        data.body_link_vel_w[:, :, 5] = 2.
        old = rewards.flight_low_speed(env, CMD, SENSOR, (.10, .75), .35, .06)
        torch.testing.assert_close(old, torch.tensor([0., 0., 0., 1., 0.]))
        torch.testing.assert_close(_flight(env), torch.tensor([1., 0., 0., 0., 0.]))
        torch.testing.assert_close(_mixed(env, _flight(env), -1.), torch.tensor([-.014, 0., 0., 0., 0.]))
        self.assertFalse(_spin(env).any() or _swing(env).any())


if __name__ == "__main__":
    unittest.main()
