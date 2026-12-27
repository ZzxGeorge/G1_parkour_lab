"""Stage 3 rate and support-plane checks using the repository's Fusion reward factories."""

from copy import deepcopy
import math
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests.test_fusion_step_tune import LOCO, base_rewards, rewards, tune
from scripts.tools.compare_tienkung_rewards import BODIES, FEET, fixture


class Selector(NS):
    """Resolve sensor indices in reverse order to catch accidental use of link indices."""

    def resolve(self, scene):
        if hasattr(self, "body_names"):
            self.body_ids = [BODIES.index(b) for b in self.body_names]
        if self.name == "contact_forces":
            self.body_ids = [len(BODIES) - 1 - k for k in self.body_ids]


def configured(terms):
    for term in terms.values():
        for name, param in term.params.items():
            if isinstance(param, NS):
                term.params[name] = Selector(**{**dict(body_ids=slice(None), joint_ids=slice(None)), **vars(param)})
    return terms


def defaults():
    return NS(**configured(vars(base_rewards())))


def extra():
    return configured(tune.step_terms())


prefix = "instinctlab.tasks.locomotion."
path = LOCO.parent / "shadowing/perceptive/config/g1/joint_walk.py"
with patch.dict(sys.modules, {
    "isaaclab.managers": NS(SceneEntityCfg=Selector),
    prefix + "config.g1.fusion_step_tune": NS(step_terms=extra),
    prefix + "config.g1.omni_loco_amp_fusion_env_cfg": NS(FusionRewardsCfg=defaults),
    prefix + "mdp": NS(fusion_rewards=rewards),
}):
    JointWalk = runpy.run_path(str(path))["JointWalk"]


def setup_walk():
    env = fixture(4)
    env.step_dt = .02
    env.robot.body_names = BODIES
    env.scene.env_origins = torch.zeros(4, 3)
    env.scene.env_origins[:, 2] = torch.tensor([-.4, .7, .2, 3.])
    support = env.scene.env_origins[:, 2] + torch.tensor([0., .585843, 0., .585843])
    cmd = env.command_manager.get_command("base_velocity")
    cmd[:] = torch.tensor([[0., 0., 1.], [0., 0., 1.], [.5, 0., 0.], [.8, 0., 0.]])
    data = env.robot.data
    data.body_link_quat_w = torch.zeros(4, len(BODIES), 4)
    data.body_link_quat_w[..., 0] = 1.
    data.body_link_quat_w[:, BODIES.index("torso_link")] = torch.tensor(
        [math.cos(math.pi / 12), math.sin(math.pi / 12), 0., 0.])
    data.body_link_pos_w = torch.zeros(4, len(BODIES), 3)
    data.body_link_pos_w[:, :, 2] = support[:, None] + .035
    left, right = FEET
    data.body_link_pos_w[:, left, 2] += .05
    data.body_link_vel_w = torch.zeros(4, len(BODIES), 6)
    data.body_link_vel_w[:, left, 0] = .25
    data.body_link_vel_w[:, right, 5] = 1.
    data.body_lin_vel_w[:, right, :2] = torch.tensor([.3, .4])
    data.root_ang_vel_w[:, 2] = 1.
    contact = env.scene.sensors["contact_forces"]
    contact.cfg = NS(track_air_time=True)
    sensor = contact.data
    sensor.net_forces_w.zero_()
    r = len(BODIES) - 1 - right
    sensor.net_forces_w[:2, r, 2] = 70.
    sensor.current_contact_time = torch.zeros(4, len(BODIES))
    sensor.current_contact_time[:2, r] = .1
    sensor.current_air_time = torch.full_like(sensor.current_contact_time, .1)
    sensor.current_air_time[:2, r] = 0.
    del env.amp_first_action
    return env, support


class JointWalkTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            self.env, self.support = setup_walk()
        self.first = torch.tensor([True, False, True, False])

    def test_site_and_diagnostics_are_relative_to_the_actual_surface(self):
        before = self.env.scene.env_origins.clone()
        saved = {"foot_clearance": dict(weight=-2., params={"target_height": .12}),
                 "moving_swing_clearance": dict(weight=.2),
                 "loaded_foot_spin": dict(weight=-.1)}
        walk = JointWalk(self.env, saved, True)
        result, diag = walk(self.support, self.first, torch.ones(4))
        # Left swing site translates. Right support site moves due to yaw and its 4 cm offset.
        expected = -2. * (.07 * .25 + .12 * .04) + .2 * math.tanh(1.) - .1 * .85
        torch.testing.assert_close(result[:2], torch.full((2,), expected))
        torch.testing.assert_close(diag["clearance"], torch.full((4,), .05))
        torch.testing.assert_close(diag["slide"], torch.tensor([.5, .5, 0., 0.]))
        torch.testing.assert_close(diag["spin"], torch.tensor([1., 1., 0., 0.]))
        # V3 drops even the positive swing signal when walking is unreliable.
        # The same physical penalties remain, independent of command progress.
        invalid, _ = walk(self.support, self.first, torch.zeros(4), gate_bonuses=True)
        torch.testing.assert_close(invalid[:2], result[:2] - .2 * math.tanh(1.))
        torch.testing.assert_close(diag["tilt"], torch.full((4,), 30.))
        self.assertEqual(diag["low_flight"].tolist(), [False, False, True, False])
        torch.testing.assert_close(self.env.scene.env_origins, before)
        off = JointWalk(self.env, None, False)
        zeros, same = off(self.support, self.first, torch.ones(4))
        self.assertFalse(zeros.any())
        torch.testing.assert_close(same, diag)

    def test_only_tracking_takes_progress_and_first_action_is_per_row(self):
        saved = {"track_ang_vel_z_exp": dict(weight=.75), "action_rate_l2": dict(weight=-.01),
                 "termination_penalty": dict(weight=-200.)}
        walk = JointWalk(self.env, saved, True)
        progress = torch.tensor([1., .5, .3, 0.])
        result, _ = walk(self.support, self.first, progress)
        action = self.env.action_manager
        delta = (action.action - action.prev_action).square().sum(1)
        target = self.env.command_manager.get_command("base_velocity")[:, 2]
        expected = .75 * progress * torch.exp(-((target - 1.) / .5).square()) - .01 * delta * ~self.first
        torch.testing.assert_close(result, expected)
        self.assertNotIn("termination_penalty", walk.weights)

    def test_full_tuned_contract(self):
        saved = {name: dict(weight=term.weight, params={key: deepcopy(value) for key, value in term.params.items()
                                                       if not isinstance(value, Selector)})
                 for name, term in {**vars(defaults()), **extra()}.items()}
        walk = JointWalk(self.env, saved, True)
        # CPU stand-ins for the built-in Isaac reward functions expect this alias.
        walk.view.robot = self.env.robot
        self.assertEqual(len(walk.terms), 28)
        rate, _ = walk(self.support, self.first, torch.ones(4))
        self.assertEqual(rate.shape, (4,))
        self.assertTrue(rate.isfinite().all())
        self.assertNotIn("foot_clearance_reward", walk.terms)


if __name__ == "__main__":
    unittest.main()
