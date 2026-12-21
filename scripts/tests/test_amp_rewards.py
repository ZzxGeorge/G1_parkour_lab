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

from scripts.tools import compare_tienkung_rewards as comparison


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
    def test_phase_free_reward_contract_without_simulator(self):
        cfg = comparison.g1_config(foot_clearance_reward)
        weights = {k: v.weight for k, v in vars(cfg).items() if isinstance(v, SimpleNamespace)}
        check = Path(__file__).resolve().parents[1] / "instinct_rl/check_amp_configs.py"
        self.assertEqual(weights, runpy.run_path(str(check))["AMP_REWARD_WEIGHTS"])
        self.assertEqual(len(weights), 25)
        self.assertAlmostEqual(sum(w for w in weights.values() if w > 0), 2.5)

        priors = [cfg.joint_deviation_hip, cfg.joint_deviation_arms, cfg.joint_deviation_legs]
        groups = [term.params["asset_cfg"].joint_ids for term in priors]
        self.assertEqual([len(group) for group in groups], [7, 14, 8])
        self.assertEqual(sorted(i for group in groups for i in group), list(range(29)))
        self.assertEqual(cfg.joint_deviation_legs.params["pose_scale"], .42)
        self.assertEqual(cfg.body_orientation_l2.params["asset_cfg"].body_ids, [comparison.BODIES.index("torso_link")])
        for name, indices in (("hip_roll_action", [3, 4]), ("hip_yaw_action", [6, 7]),
                              ("ankle_torque", [13, 14, 17, 18]), ("ankle_action", [13, 14, 17, 18])):
            self.assertEqual(getattr(cfg, name).params["asset_cfg"].joint_ids, indices)
        bodies = [comparison.BODIES[i] for i in cfg.undesired_contacts.params["sensor_cfg"].body_ids]
        self.assertIn("pelvis", bodies)
        self.assertIn("torso_link", bodies)
        self.assertEqual(len([name for name in bodies if "wrist" in name]), 6)
        self.assertNotIn("left_ankle_roll_link", bodies)

    def test_all_configured_terms_vectorized(self):
        cfg = comparison.g1_config(foot_clearance_reward)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            env = comparison.fixture()
        sensor = env.scene.sensors["contact_forces"].data
        sensor.current_contact_time = (sensor.net_forces_w[..., 2] > 0.).float()
        sensor.current_air_time = 1. - sensor.current_contact_time
        for name, term in vars(cfg).items():
            if not isinstance(term, SimpleNamespace):
                continue
            value = term.func(env, **getattr(term, "params", {}))
            self.assertEqual(value.shape, (len(env.action),), name)
            self.assertTrue(torch.isfinite(value).all(), name)

    def setUp(self):
        self.cmd = torch.zeros(4, 3)
        self.data = SimpleNamespace(
            heading_w=torch.zeros(4),
            root_lin_vel_w=torch.zeros(4, 3),
            root_ang_vel_w=torch.zeros(4, 3),
            root_link_quat_w=torch.tensor([1., 0., 0., 0.]).repeat(4, 1),
            body_quat_w=torch.tensor([1., 0., 0., 0.]).repeat(4, 3, 1),
            GRAVITY_VEC_W=torch.tensor([0., 0., -1.]).expand(4, 3),
            body_pos_w=torch.zeros(4, 3, 3), body_lin_vel_w=torch.zeros(4, 3, 3),
            applied_torque=torch.zeros(4, 29), joint_vel=torch.zeros(4, 29),
            joint_pos=torch.zeros(4, 29), default_joint_pos=torch.zeros(4, 29),
        )
        self.history = torch.zeros(4, 3, 3, 3)
        self.forces = self.history[:, 0]
        scene = Scene(robot=SimpleNamespace(data=self.data))
        sensor_data = SimpleNamespace(net_forces_w=self.forces, net_forces_w_history=self.history)
        scene.sensors = {"contact_forces": SimpleNamespace(data=sensor_data)}
        self.env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_command=lambda name: self.cmd))
        self.feet = SimpleNamespace(name="robot", body_ids=[0, 2])
        # Force sensors need not share the articulation's index order.
        self.sensor = SimpleNamespace(name="contact_forces", body_ids=[2, 0])

    def test_root_tracking_separates_world_yaw_and_vertical_motion(self):
        self.cmd[:, 0] = 1
        self.data.heading_w[:] = math.pi / 2
        self.data.root_lin_vel_w[:] = torch.tensor([
            [0., 1., 0.], [0., 0., 0.], [0., 1., 1.], [0.5, 1., 0.],
        ])
        result = rewards.track_lin_vel_xy_yaw_frame_exp(self.env, "base_velocity", .5)
        torch.testing.assert_close(result, torch.exp(torch.tensor([0., -4., 0., -1.])))
        self.cmd[:, 2] = -1.
        self.data.root_ang_vel_w[:, 2] = -1.
        self.data.root_ang_vel_w[1, 2] = -.5
        self.data.root_ang_vel_w[2, 0] = math.pi
        result = rewards.track_ang_vel_z_world_exp(self.env, "base_velocity", .5)
        torch.testing.assert_close(result, torch.exp(torch.tensor([0., -1., 0., 0.])))

    def test_torso_orientation_independent_of_root_and_pure_yaw(self):
        a = 2**-.5
        self.data.body_quat_w[1:, 1] = torch.tensor([[a, 0., 0., a], [a, a, 0., 0.], [a, 0., a, 0.]])
        torso = SimpleNamespace(name="robot", body_ids=[1])
        result = rewards.body_orientation_l2(self.env, torso)
        torch.testing.assert_close(result, torch.tensor([0., 0., 1., 1.]))

    def test_joint_actions_and_reset_history(self):
        action = torch.zeros(4, 29)
        action[:, :3] = torch.tensor([3., -12., 4.])
        action[2, 0] = -120.
        self.env.action_manager = SimpleNamespace(action=action, prev_action=torch.zeros_like(action))
        self.env.amp_first_action = torch.tensor([True, False, True, False])
        joints = SimpleNamespace(joint_ids=[0, 2])
        torch.testing.assert_close(rewards.joint_action_l1(self.env, joints), torch.tensor([7., 7., 104., 7.]))
        torch.testing.assert_close(rewards.action_rate_l2(self.env), torch.tensor([0., 169., 0., 169.]))
        self.assertEqual(action[2, 0].item(), -120.)

    def test_first_action_mask_follows_only_the_reset_environments(self):
        class Base:
            def load_managers(self):
                pass

            def _reset_idx(self, env_ids):
                pass

        cfg = comparison.definitions(
            G1 / "omni_loco_amp_env_cfg.py", {"G1OmniLocoAmpEnv"}, InstinctRlEnv=Base, torch=torch,
            AmpReferenceReset=lambda p: SimpleNamespace(apply=lambda *args: None),
        )
        env = cfg.G1OmniLocoAmpEnv()
        env.num_envs, env.device, env.scene = 4, "cpu", self.env.scene
        env.cfg = SimpleNamespace(rsi_probability=.5)
        env.command_manager = self.env.command_manager
        env._validate_teacher_contract = lambda: None
        env.load_managers()
        env.common_step_counter = 1
        self.assertTrue(env.amp_first_action.all())
        env.common_step_counter = 29
        env._reset_idx(torch.tensor([1, 3]))
        env.common_step_counter += 1
        torch.testing.assert_close(env.amp_first_action, torch.tensor([False, True, False, True]))
        env.common_step_counter += 1
        self.assertFalse(env.amp_first_action.any())

    def test_terminal_contact_and_timeout_do_not_stack(self):
        self.env.reset_terminated = torch.tensor([False, True, False, True])
        self.env.reset_time_outs = torch.tensor([False, False, True, True])
        torch.testing.assert_close(rewards.termination_penalty(self.env), torch.tensor([0., 1., 0., 0.]))

    def test_pose_prior_only_at_rest_including_pure_pivot_as_movement(self):
        self.cmd[1:, :] = torch.tensor([[.06, 0., .05], [0., 0., -1.], [0., .5, 0.]])
        self.data.joint_pos[:, 1] = .3
        self.data.default_joint_pos[:, 1] = .2
        self.data.joint_pos[:, 3] = -.3
        self.data.joint_pos[:, 4] = 2.
        joints = SimpleNamespace(name="robot", joint_ids=[1, 3])
        result = rewards.idle_posture(self.env, joints, "base_velocity", .1)
        torch.testing.assert_close(result, torch.tensor([.4, 0., 0., 0.]))

    def test_leg_rest_target_does_not_modify_action_offset(self):
        knees = SimpleNamespace(name="robot", joint_ids=[9, 10])
        self.data.default_joint_pos[:, 9:11] = .669
        initial = self.data.default_joint_pos.clone()
        self.data.joint_pos.copy_(initial)
        self.data.joint_pos[0, 9:11] *= .42
        self.cmd[2, 0] = .1
        self.cmd[3, 2] = -.35
        result = rewards.idle_posture(self.env, knees, "base_velocity", .1, .42)
        torch.testing.assert_close(result, torch.tensor([0., 2 * .669 * .58, 0., 0.]))
        torch.testing.assert_close(self.data.default_joint_pos, initial)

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
        return foot_clearance_reward(self.env, self.feet, self.sensor, "base_velocity",
                                     target_height=.08, std=.05, tanh_mult=2.)

    def test_clearance_needs_movement_single_support_and_a_swing_foot(self):
        self.cmd[1:, 0] = 1.
        self.data.body_pos_w[:, 2, 2] = .08
        self.data.body_lin_vel_w[:, 2, 0] = 1.
        # Stand command, double support, flight, uninitialized swing timer.
        actual = self.clearance([[1, 0], [1, 1], [0, 0], [1, 0]], [[0, 1], [0, 0], [1, 1], [0, 0]])
        torch.testing.assert_close(actual, torch.zeros(4))

    def test_clearance_is_relative_and_symmetric_with_no_reward_for_a_static_lift(self):
        self.cmd[:] = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., .4, 0.], [-.4, 0., 0.]])
        self.data.body_pos_w[:, :, 2] = .4  # Common height offset.
        self.data.body_pos_w[:, 2, 2] += torch.tensor([.08, 0., .13, .08])
        self.data.body_pos_w[1, 0, 2] += .08
        self.data.body_lin_vel_w[:, :, 0] = .2  # Common horizontal drift.
        self.data.body_lin_vel_w[0, 2, 0] += .5
        self.data.body_lin_vel_w[1, 0, 1] = -.5
        self.data.body_lin_vel_w[2, 2, 1] = .5
        self.data.body_lin_vel_w[3, 2, 2] = 1.  # Vertical motion alone.
        actual = self.clearance([[1, 0], [0, 1], [1, 0], [1, 0]], [[0, 1], [1, 0], [0, 1], [0, 1]])
        torch.testing.assert_close(actual, math.tanh(1.) * torch.tensor([1., 1., math.exp(-1.), 0.]))

    def test_slide_uses_history_and_horizontal_speed_even_at_rest(self):
        self.data.body_lin_vel_w[:, 0] = torch.tensor([3., 4., 20.])
        self.data.body_lin_vel_w[:, 2, 1] = 2.
        self.history[:, 2, 2, 0] = torch.tensor([0., 1., 1.1, 1.2])
        self.forces[3, 0, 2] = 90.
        result = rewards.feet_slide(self.env, self.feet, self.sensor)
        torch.testing.assert_close(result, torch.tensor([0., 0., 5., 7.]))

    def test_stumble_threshold_either_foot_and_load_cap(self):
        self.forces[:, 2, 2] = torch.tensor([0., 300., 550., 1200.])
        self.forces[1, 0, 2] = 400.
        self.forces[:, 1, 2] = 2000.  # Not a foot.
        torch.testing.assert_close(rewards.excess_foot_load(self.env, self.sensor, 500., 400.),
                                   torch.tensor([0., 0., 50., 400.]))
        self.forces[:, 0] = torch.tensor([[0., 0., 0.], [3., 4., -1.], [3., 4.1, 1.], [1., 0., 0.]])
        self.forces[3, 2, 0] = 7000.
        torch.testing.assert_close(rewards.feet_stumble(self.env, self.sensor), torch.tensor([0., 0., 1., 1.]))

    def test_spacing_uses_3d_distance_and_signed_pelvis_y(self):
        self.data.body_pos_w[:, 0, 1] = torch.tensor([0., .1, -.15, .5])
        self.data.body_pos_w[0, 2, 2] = .3
        torch.testing.assert_close(rewards.feet_too_near(self.env, self.feet, .16),
                                   torch.tensor([0., .06, .01, 0.]))
        # Roll 90 degrees: the pelvis y axis points up. Swapped feet still incur a cost.
        self.data.root_link_quat_w[0] = torch.tensor([2**-.5, 2**-.5, 0., 0.])
        result = rewards.feet_y_distance(self.env, self.feet, "base_velocity", .15, .25, .1, .35)
        torch.testing.assert_close(result, torch.tensor([.45, .05, .30, .25]))

    def test_g1_width_band_allows_reference_walk_stand_and_repositioning(self):
        self.data.body_pos_w[:, 0, 1] = torch.tensor([.178, .237, .45, -.12])
        self.cmd[0, 0] = .8
        self.cmd[2, 1] = -.1
        self.cmd[3, 2] = .35
        result = rewards.feet_y_distance(self.env, self.feet, "base_velocity", .15, .25, .1, .35)
        torch.testing.assert_close(result, torch.zeros(4))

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
