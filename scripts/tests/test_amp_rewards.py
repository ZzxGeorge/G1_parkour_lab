"""CPU checks of the standalone G1 AMP task rewards and registration."""

import ast
import importlib.util
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


LOCO = Path(__file__).resolve().parents[2] / "source/instinctlab/instinctlab/tasks/locomotion"
G1 = LOCO / "config/g1"
spec = importlib.util.spec_from_file_location("amp_rewards", LOCO / "mdp/amp_rewards.py")
rewards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rewards)

# Load the shared locomotion function without starting Isaac Sim. Its contact
# timers and rigid-body data are provided by the vector fixtures below.
with patch.dict(sys.modules, {
    "isaaclab.managers": SimpleNamespace(SceneEntityCfg=lambda name: SimpleNamespace(name=name)),
    "isaaclab.sensors": SimpleNamespace(ContactSensor=object),
    "isaaclab.utils.math": SimpleNamespace(quat_apply_inverse=None, yaw_quat=None),
}):
    foot_clearance_reward = runpy.run_path(str(LOCO / "mdp/rewards.py"))["foot_clearance_reward"]


class Scene(dict):
    pass


class AmpRewardTests(unittest.TestCase):
    def setUp(self):
        self.cmd = torch.zeros(4, 3)
        self.data = SimpleNamespace(
            heading_w=torch.zeros(4),
            root_link_ang_vel_b=torch.zeros(4, 3),
            body_link_quat_w=torch.tensor([1., 0., 0., 0.]).repeat(4, 3, 1),
            body_link_pos_w=torch.zeros(4, 3, 3),
            body_link_lin_vel_w=torch.zeros(4, 3, 3),
            body_link_ang_vel_w=torch.zeros(4, 3, 3),
            applied_torque=torch.zeros(4, 29), joint_vel=torch.zeros(4, 29),
            joint_pos=torch.zeros(4, 29), default_joint_pos=torch.zeros(4, 29),
        )
        self.forces = torch.zeros(4, 3, 3)
        scene = Scene(robot=SimpleNamespace(data=self.data))
        scene.sensors = {"contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w=self.forces))}
        self.env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_command=lambda name: self.cmd))
        self.torso = SimpleNamespace(name="robot", body_ids=[1])
        self.feet = SimpleNamespace(name="robot", body_ids=[0, 2])
        # Force sensors need not share the articulation's index order.
        self.sensor = SimpleNamespace(name="contact_forces", body_ids=[2, 0])

    def test_torso_velocity_is_in_command_frame_and_includes_vertical_speed(self):
        self.cmd[:, 0] = 1
        self.data.heading_w[:] = math.pi / 2
        self.data.body_link_lin_vel_w[:, 1] = torch.tensor([
            [0., 1., 0.], [0., 0., 0.], [0., 1., 1.], [0.5, 1., 0.],
        ])
        result = rewards.track_torso_velocity(self.env, self.torso, "base_velocity", .5, 1.)
        torch.testing.assert_close(result, torch.exp(torch.tensor([0., -4., -1., -1.])))

    def test_rotation_tracks_world_yaw_and_local_tilt_separately(self):
        self.cmd[:, 2] = -1.
        omega = self.data.body_link_ang_vel_w[:, 1]
        omega[:, 2] = -1.
        omega[1, 2] = -.5
        omega[2, 0] = math.pi
        # With 90 degrees of roll, world z also projects onto local y.
        self.data.body_link_quat_w[3, 1] = torch.tensor([2**-.5, 2**-.5, 0., 0.])
        result = rewards.track_torso_rotation(self.env, self.torso, "base_velocity", .5, math.pi)
        torch.testing.assert_close(result, torch.exp(torch.tensor([0., -1., -1., -1 / math.pi**2])))
        self.data.root_link_ang_vel_b[:, 2] = 1.5
        self.data.root_link_ang_vel_b[0, 1] = math.pi
        stability = rewards.pelvis_stability(self.env, math.pi)
        torch.testing.assert_close(stability, torch.tensor([math.exp(-1.), 1., 1., 1.]))

    def test_pose_prior_only_at_rest_including_pure_pivot_as_movement(self):
        self.cmd[1:, :] = torch.tensor([[.06, 0., .05], [0., 0., -1.], [0., .5, 0.]])
        self.data.joint_pos[:, 1] = .3
        self.data.default_joint_pos[:, 1] = .2
        self.data.joint_pos[:, 3] = -.3
        self.data.joint_pos[:, 4] = 2.
        joints = SimpleNamespace(name="robot", joint_ids=[1, 3])
        result = rewards.idle_posture(self.env, joints, "base_velocity", .1)
        torch.testing.assert_close(result, torch.tensor([.4, 0., 0., 0.]))

    def test_power_cannot_cancel_across_joints(self):
        self.data.applied_torque[1, :2] = torch.tensor([2., -3.])
        self.data.joint_vel[1, :2] = torch.tensor([2., 1.])
        torch.testing.assert_close(rewards.joint_power(self.env), torch.tensor([0., 5., 0., 0.]))

    def clearance(self, contact, air):
        # Left/right correspond to different indices in the two buffers.
        timers = self.env.scene.sensors[self.sensor.name].data
        timers.current_contact_time = torch.zeros(4, 3)
        timers.current_air_time = torch.zeros(4, 3)
        timers.current_contact_time[:, self.sensor.body_ids] = torch.tensor(contact, dtype=torch.float32)
        timers.current_air_time[:, self.sensor.body_ids] = torch.tensor(air, dtype=torch.float32)
        self.data.body_pos_w = self.data.body_link_pos_w
        self.data.body_lin_vel_w = self.data.body_link_lin_vel_w
        return foot_clearance_reward(self.env, self.feet, self.sensor, "base_velocity",
                                     target_height=.08, std=.05, tanh_mult=2.)

    def test_clearance_needs_movement_single_support_and_a_swing_foot(self):
        self.cmd[1:, 0] = 1.
        self.data.body_link_pos_w[:, 2, 2] = .08
        self.data.body_link_lin_vel_w[:, 2, 0] = 1.
        # Stand command, double support, flight, uninitialized swing timer.
        actual = self.clearance([[1, 0], [1, 1], [0, 0], [1, 0]], [[0, 1], [0, 0], [1, 1], [0, 0]])
        torch.testing.assert_close(actual, torch.zeros(4))

    def test_clearance_is_relative_and_symmetric_with_no_reward_for_a_static_lift(self):
        self.cmd[:] = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., .4, 0.], [-.4, 0., 0.]])
        self.data.body_link_pos_w[:, :, 2] = .4  # Common height offset.
        self.data.body_link_pos_w[:, 2, 2] += torch.tensor([.08, 0., .13, .08])
        self.data.body_link_pos_w[1, 0, 2] += .08
        self.data.body_link_lin_vel_w[:, :, 0] = .2  # Common horizontal drift.
        self.data.body_link_lin_vel_w[0, 2, 0] += .5
        self.data.body_link_lin_vel_w[1, 0, 1] = -.5
        self.data.body_link_lin_vel_w[2, 2, 1] = .5
        self.data.body_link_lin_vel_w[3, 2, 2] = 1.  # Vertical motion alone.
        actual = self.clearance([[1, 0], [0, 1], [1, 0], [1, 0]], [[0, 1], [1, 0], [0, 1], [0, 1]])
        torch.testing.assert_close(actual, math.tanh(1.) * torch.tensor([1., 1., math.exp(-1.), 0.]))

    def test_slip_requires_contact_and_motion_and_uses_sole_point(self):
        self.cmd[1:, 2] = 1.
        self.data.body_link_lin_vel_w[:, 0, 0] = 2.
        self.data.body_link_lin_vel_w[:, 2, 1] = 3.
        self.forces[:, 2, 2] = torch.tensor([90., 10., 20., 80.])
        self.forces[3, 0, 2] = 100.
        slip = rewards.foot_slip(self.env, self.feet, self.sensor, "base_velocity", .1, 10.)
        torch.testing.assert_close(slip, torch.tensor([0., 0., 4., 13.]))
        # A rotating foot with a stationary sole centre should not be penalized.
        self.data.body_link_lin_vel_w[2, 0, 0] = .035
        self.data.body_link_ang_vel_w[2, 0, 1] = 1.
        slip = rewards.foot_slip(self.env, self.feet, self.sensor, "base_velocity", .1, 10.)
        self.assertAlmostEqual(slip[2].item(), 0.)

    def test_load_cap_and_planar_spacing(self):
        self.forces[:, 2, 2] = torch.tensor([0., 300., 550., 1200.])
        self.forces[1, 0, 2] = 400.
        self.forces[:, 1, 2] = 2000.  # Not a foot.
        torch.testing.assert_close(rewards.excess_foot_load(self.env, self.sensor, 500., 400.),
                                   torch.tensor([0., 0., 50., 400.]))
        self.data.body_link_pos_w[:, 2, 1] = torch.tensor([0., .1, -.15, .5])
        self.data.body_link_pos_w[:, 2, 2] = .3
        torch.testing.assert_close(rewards.feet_too_close(self.env, self.feet, .15),
                                   torch.tensor([.15, .05, 0., 0.]))

    def test_independent_training_and_play_registration(self):
        registered = {}

        def register(id, entry_point, kwargs, **_):
            registered[id] = entry_point, kwargs["env_cfg_entry_point"]

        name = "instinctlab.tasks.locomotion.config.g1"
        with patch.dict(sys.modules, {"gymnasium": SimpleNamespace(register=register)}):
            runpy.run_path(str(G1 / "__init__.py"), run_name=name)
        for suffix in ("", "-Play"):
            old, _ = registered[f"Instinct-Unified-OmniLoco-G1{suffix}-v0"]
            new, cfg = registered[f"Instinct-Unified-OmniLoco-AMP-G1{suffix}-v0"]
            self.assertEqual(old, f"{name}.omni_loco_env_cfg:G1OmniLocoTeacherEnv")
            self.assertEqual(new, f"{name}.omni_loco_amp_env_cfg:G1OmniLocoAmpEnv")
            self.assertTrue(cfg.startswith(f"{name}.omni_loco_amp_env_cfg:"))
        for filename in ("omni_loco_amp_env_cfg.py", "agents/omni_loco_amp_cfg.py"):
            tree = ast.parse((G1 / filename).read_bytes())
            imports = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
            for forbidden in ("flat_env_cfg", "omni_loco_env_cfg", "omni_loco_ppo_cfg"):
                self.assertNotIn(forbidden, " ".join(imports))


if __name__ == "__main__":
    unittest.main()
