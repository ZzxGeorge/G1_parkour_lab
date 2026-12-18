"""CPU checks for NPZ boundaries, spatial masks, reference timing and goal termination."""

import hashlib
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
NPZ = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions/parkour/climb_58/climb_58_clip_02_retargeted.npz"
URDF = ROOT / "source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


motion_lib = load("masked_motion_test", CONFIG / "masked_transition_motion.py")
task = load("masked_task_test", CONFIG / "masked_transition_utils.py")
arrows_lib = load("masked_arrows_test", CONFIG / "unified_ppo_utils.py")
MOTION = motion_lib.TransitionMotion(NPZ, URDF)
BODIES = ("pelvis", "torso_link", "left_knee_link", "right_knee_link",
          "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def fake_env():
    count = 4
    origins = torch.tensor([[0., 0., 0.], [16., 0., 0.], [0., 16., 0.], [16., 16., 0.]])
    start = torch.tensor(MOTION.start_pos - MOTION.normal * 0.5, dtype=torch.float32).repeat(count, 1) + origins
    quat = torch.tensor(MOTION.sample(MOTION.root_quat, MOTION.start_time), dtype=torch.float32).repeat(count, 1)
    defaults = torch.zeros(count, 13)
    defaults[:, 2] = .7585
    defaults[:, 3] = 1.
    data = NS(root_pos_w=start, root_quat_w=quat, root_lin_vel_w=torch.zeros(count, 3),
              joint_vel=torch.zeros(count, 29), joint_pos=torch.zeros(count, 29),
              root_ang_vel_w=torch.zeros(count, 3), default_joint_pos=torch.zeros(count, 29),
              default_root_state=defaults, projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1))
    class Scene(dict):
        env_origins = origins
    forces = torch.zeros(count, 2, 3)
    forces[:, :, 2] = 100.
    scene = Scene(robot=NS(data=data), contact_forces=NS(data=NS(net_forces_w=forces)),
                  vault_box=NS(data=NS(root_pos_w=torch.tensor(MOTION.box_pos, dtype=torch.float32).repeat(count, 1) + origins,
                                      root_quat_w=torch.tensor(MOTION.box_quat, dtype=torch.float32).repeat(count, 1))))
    box_data = scene["vault_box"].data
    box_data.default_root_state = torch.zeros(count, 13)
    box_data.default_root_state[:, :3] = torch.tensor(MOTION.box_pos, dtype=torch.float32)
    box_data.default_root_state[:, 3:7] = torch.tensor(MOTION.box_quat, dtype=torch.float32)
    def write_robot_pose(pose, env_ids):
        data.root_pos_w[env_ids] = pose[:, :3]
        data.root_quat_w[env_ids] = pose[:, 3:7]
    def write_robot_velocity(velocity, env_ids):
        data.root_lin_vel_w[env_ids] = velocity[:, :3]
        data.root_ang_vel_w[env_ids] = velocity[:, 3:]
    def write_robot_joints(position, velocity, env_ids):
        data.joint_pos[env_ids] = position
        data.joint_vel[env_ids] = velocity
    def write_box_pose(pose, env_ids):
        box_data.root_pos_w[env_ids] = pose[:, :3]
        box_data.root_quat_w[env_ids] = pose[:, 3:7]
    scene["robot"].write_root_pose_to_sim = write_robot_pose
    scene["robot"].write_root_velocity_to_sim = write_robot_velocity
    scene["robot"].write_joint_state_to_sim = write_robot_joints
    scene["vault_box"].write_root_pose_to_sim = write_box_pose
    scene["vault_box"].write_root_velocity_to_sim = lambda velocity, env_ids: None
    arrays = {"root_pos": MOTION.root_pos, "root_quat": MOTION.root_quat, "root_vel": MOTION.root_vel,
              "root_ang_vel": MOTION.root_ang_vel, "joint_pos": MOTION.joint_pos, "joint_vel": MOTION.joint_vel,
              "body_pos": np.stack([MOTION.body_pos[name] for name in BODIES], axis=1),
              "body_quat": np.stack([MOTION.body_quat[name] for name in BODIES], axis=1)}
    arrays["body_vel"] = np.gradient(arrays["body_pos"], 1 / MOTION.fps, axis=0)
    return NS(num_envs=count, device="cpu", scene=scene, step_dt=.02, common_step_counter=0,
              cfg=NS(loco_env_fraction=.5, mask_entry_s_m=MOTION.entry_s, mask_exit_s_m=MOTION.exit_s, goal_extra_distance_m=2.,
                     goal_radius_m=.3, max_climb_time_s=10., corridor_margin_m=.03,
                     reset_randomization=False, reset_front_only=False, reset_stage_weights=(.4,.25,.2,.15),
                     climb_reset_fraction_range=(.12,.82), front_extra_distance_range_m=(.5,1.5),
                     exit_extra_distance_range_m=(.05,.65), goal_reset_distance_range_m=(.45,.9)),
              _motion=MOTION, _motion_tensors={key: torch.tensor(value, dtype=torch.float32) for key, value in arrays.items()},
              _phase=torch.zeros(count, dtype=torch.long), _reference_seed_time=torch.full((count,), MOTION.start_time),
              _reset_stage=torch.full((count,), -1, dtype=torch.long),
              _climb_entry_step=torch.zeros(count, dtype=torch.long), episode_length_buf=torch.zeros(count, dtype=torch.long),
              _task_state_stamp=-1, _reference_cache_stamp=-1, _reference_cache=None, _foot_ids=[0, 1],
              _tracked_body_ids=list(range(len(BODIES))),
              termination_manager=NS(terminated=torch.zeros(count, dtype=torch.bool)))


def advance(env, steps=1):
    env.common_step_counter += steps
    env.episode_length_buf += steps


def place_at_s(env, index, distance):
    center, normal, _ = task.box_frame(env)
    env.scene["robot"].data.root_pos_w[index] = center[index] + normal[index] * (distance - MOTION.box_size[1] / 2)
    env.scene["robot"].data.root_pos_w[index, 2] = .7585 + env.scene.env_origins[index, 2]
    advance(env)


class LinkPenaltyTests(unittest.TestCase):
    def link_env(self):
        env = fake_env()
        data = env.scene["robot"].data
        data.body_quat_w = torch.zeros(4, 2, 4)
        data.body_quat_w[..., 0] = 1.
        data.body_ang_vel_w = torch.full((4, 2, 3), 100.)
        # The pelvis remains separate: only link index 1 is selected as torso.
        data.body_quat_w[:, 1] = torch.tensor([
            [1., 0., 0., 0.],
            [2**-.5, 0., 0., 2**-.5],
            [np.cos(np.pi/12), 0., np.sin(np.pi/12), 0.],
            [np.cos(np.pi/8), np.sin(np.pi/8), 0., 0.],
        ])
        return env, NS(name="robot", body_ids=[1])

    def test_torso_tilt_uses_link_orientation_and_ignores_yaw(self):
        env, selector = self.link_env()
        torch.testing.assert_close(task.body_flat_orientation_l2(env, selector),
                                   torch.tensor([0., 0., .25, .5]))
        env.scene["robot"].data.root_quat_w[:] = torch.tensor([0., 1., 0., 0.])
        torch.testing.assert_close(task.body_flat_orientation_l2(env, selector),
                                   torch.tensor([0., 0., .25, .5]))

    def test_torso_angular_penalty_uses_local_xy_and_excludes_local_yaw(self):
        env, selector = self.link_env()
        data = env.scene["robot"].data
        local = torch.tensor([[0., 0., 2.], [1., 2., 0.], [0., 0., 3.], [2., -1., 4.]])
        data.body_ang_vel_w[:, 1] = task.quat_rotate(data.body_quat_w[:, 1], local)
        torch.testing.assert_close(task.body_ang_vel_xy_l2(env, selector), torch.tensor([0., 5., 0., 5.]))

    def test_torso_terms_are_gated_out_during_climb(self):
        # Exercise the real mask wrapper without importing Isaac Sim on CPU.
        tree = ast.parse((CONFIG / "masked_transition_ppo_cfg.py").read_text(encoding="utf8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MaskedTerm")
        call = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
        namespace = {"task": task, "torch": torch}
        exec(compile(ast.Module(body=[call], type_ignores=[]), "<mask-wrapper>", "exec"), namespace)
        env, selector = self.link_env()
        env.scene["robot"].data.body_quat_w[:, 1] = torch.tensor([np.cos(np.pi/8), np.sin(np.pi/8), 0., 0.])
        place_at_s(env, 2, (MOTION.entry_s + MOTION.exit_s) / 2)
        for function in (task.body_flat_orientation_l2, task.body_ang_vel_xy_l2):
            wrapper = NS(func=function, params={"asset_cfg": selector})
            raw = function(env, selector)
            self.assertGreater(raw[2], 0.)
            gated = namespace["__call__"](wrapper, env, "loco", function, {})
            self.assertEqual(gated[2], 0.)
            torch.testing.assert_close(gated[[0, 1, 3]], raw[[0, 1, 3]])


class MotionTests(unittest.TestCase):
    def test_measured_boundaries_and_time(self):
        self.assertAlmostEqual(MOTION.start_time, .726, places=6)
        self.assertAlmostEqual(MOTION.entry_s, -.9878304, places=5)
        self.assertAlmostEqual(MOTION.exit_s, 1.2264178, places=5)
        np.testing.assert_allclose(MOTION.sample(MOTION.root_pos, MOTION.end_time), MOTION.end_pos)

    def test_loader_does_not_modify_npz(self):
        before = hashlib.sha256(NPZ.read_bytes()).digest()
        motion_lib.TransitionMotion(NPZ, URDF)
        self.assertEqual(before, hashlib.sha256(NPZ.read_bytes()).digest())

    def test_fk_matches_pelvis_and_terminal_ankle_heights(self):
        np.testing.assert_allclose(MOTION.body_pos["pelvis"], MOTION.root_pos)
        self.assertAlmostEqual(MOTION.body_pos["left_ankle_roll_link"][-1, 2], .03429085, places=5)
        self.assertAlmostEqual(MOTION.body_pos["right_ankle_roll_link"][-1, 2], .0403763, places=5)
        for quaternion in MOTION.body_quat.values():
            np.testing.assert_allclose(np.linalg.norm(quaternion, axis=-1), 1., atol=1e-6)


class MaskTests(unittest.TestCase):
    def test_two_groups_and_exhaustive_masks(self):
        env = fake_env()
        self.assertEqual(task.group_ids(env).tolist(), [0, 0, 1, 1])
        place_at_s(env, 2, (MOTION.entry_s + MOTION.exit_s) / 2)
        self.assertEqual(task.loco_mask(env).tolist(), [True, True, False, True])
        self.assertTrue((task.loco_mask(env) ^ task.climb_mask(env)).all())
        env.cfg.loco_env_fraction = .3
        self.assertEqual(task.group_ids(env).tolist(), [0, 1, 1, 1])
        self.assertTrue((task.loco_mask(env) ^ task.climb_mask(env)).all())

    def test_distance_boundaries_and_one_way_exit(self):
        env = fake_env()
        place_at_s(env, 2, MOTION.entry_s - .001)
        self.assertFalse(task.climb_mask(env)[2])
        place_at_s(env, 2, MOTION.entry_s + .001)
        self.assertTrue(task.climb_mask(env)[2])
        place_at_s(env, 2, MOTION.exit_s - .001)
        self.assertTrue(task.climb_mask(env)[2])
        place_at_s(env, 2, MOTION.exit_s + .001)
        self.assertTrue(task.loco_mask(env)[2])
        place_at_s(env, 2, (MOTION.entry_s + MOTION.exit_s) / 2)
        self.assertTrue(task.loco_mask(env)[2])

    def test_approach_does_not_advance_reference_clock(self):
        env = fake_env()
        advance(env, 100)
        self.assertAlmostEqual(task.reference_time(env)[2].item(), MOTION.start_time, places=5)
        place_at_s(env, 2, MOTION.entry_s + .01)
        self.assertAlmostEqual(task.reference_time(env)[2].item(), MOTION.start_time, places=5)
        advance(env, 10)
        self.assertAlmostEqual(task.reference_time(env)[2].item(), MOTION.start_time + .2, places=5)

    def test_seeded_climb_clock_and_clamping(self):
        env = fake_env()
        place_at_s(env, 2, 0.)
        env._phase[2] = task.CLIMB
        env._reference_seed_time[2] = 3.
        env._climb_entry_step[2] = env.episode_length_buf[2]
        advance(env, 5)
        self.assertAlmostEqual(task.reference_time(env)[2].item(), 3.1, places=5)
        advance(env, 1000)
        self.assertAlmostEqual(task.reference_time(env)[2].item(), MOTION.end_time, places=5)
        self.assertTrue(task.climb_stalled(env)[2])

    def test_transition_command_constant_through_all_phases(self):
        env = fake_env()
        sampled = torch.randn(4, 3)
        for phase in range(4):
            env._phase[:] = phase
            result = task.effective_command(env, sampled)
            self.assertTrue(torch.equal(result[:2], sampled[:2]))
            self.assertTrue(torch.equal(result[2:], torch.tensor([[1., 0., 0.], [1., 0., 0.]])))

    def test_arrows_use_new_two_group_command(self):
        env = fake_env()
        env.cfg.stage3_velocity_arrow_height = 1.15
        env.cfg.stage3_velocity_arrow_separation = .18
        env.cfg.stage3_velocity_arrow_scale = .7
        sampled = torch.tensor([[.2, 0., 0.], [.3, .4, 0.], [-.5, 0., 0.], [-.4, 0., 0.]])
        arrows = arrows_lib.velocity_arrow_data(env, command=task.effective_command(env, sampled))
        self.assertTrue(torch.allclose(arrows["scales"][:4, 0], torch.tensor([.14, .35, .7, .7]), atol=1e-6))

    def test_all_reset_stages_and_hidden_loco_box(self):
        for stage in range(4):
            with self.subTest(stage=stage):
                env = fake_env()
                env.cfg.reset_stage_weights = tuple(float(i == stage) for i in range(4))
                task.reset_transition(env, torch.arange(4))
                self.assertTrue((env.scene["vault_box"].data.root_pos_w[:2, 2] < -90).all())
                self.assertEqual(env._reset_stage.tolist(), [-1, -1, stage, stage])
                progress = task.signed_front_distance(env)[2:]
                if stage == 0:
                    self.assertTrue(torch.allclose(progress, torch.full((2,), MOTION.entry_s - 1), atol=1e-5))
                elif stage == 1:
                    self.assertTrue(task.climb_mask(env)[2:].all())
                    expected = task.interpolate_motion(env, env._reference_seed_time)["joint_pos"][2:]
                    self.assertTrue(torch.allclose(env.scene["robot"].data.joint_pos[2:], expected))
                else:
                    self.assertTrue(task.loco_mask(env)[2:].all())
                    self.assertTrue((progress > MOTION.exit_s).all())
                    self.assertTrue((task.goal_delta(env)[2:].norm(dim=-1) > env.cfg.goal_radius_m).all())

    def test_goal_arrival_terminates_and_is_not_failure(self):
        env = fake_env()
        env._phase[2:] = task.EXIT
        env.scene["robot"].data.root_pos_w[2] = task.goal_position(env)[2]
        env.termination_manager.terminated[2] = True
        env.termination_manager.terminated[0] = True
        self.assertTrue(task.success(env)[2])
        self.assertEqual(task.failure_signal(env)[2], 0.)
        self.assertEqual(task.failure_signal(env)[0], 1.)
        self.assertEqual((task.goal_reward(env) * env.step_dt)[2], 1.)

    def test_airborne_goal_is_not_success(self):
        env = fake_env()
        env._phase[2:] = task.EXIT
        env.scene["robot"].data.root_pos_w[2] = task.goal_position(env)[2]
        env.scene["contact_forces"].data.net_forces_w[2] = 0
        self.assertFalse(task.success(env)[2])

    def test_illegal_contact_or_joint_speed_cannot_collect_goal(self):
        for reason in ("contact", "speed"):
            with self.subTest(reason=reason):
                env = fake_env()
                env._phase[2:] = task.EXIT
                env.scene["robot"].data.root_pos_w[2] = task.goal_position(env)[2]
                if reason == "contact":
                    env._goal_illegal_body_ids = [1]
                else:
                    env.scene["robot"].data.joint_vel[2, 0] = 51.
                self.assertFalse(task.success(env)[2])

    def test_goal_follows_box_rotation_and_translation(self):
        env = fake_env()
        before = task.goal_position(env)
        center = env.scene["vault_box"].data.root_pos_w.clone()
        turn = torch.tensor([[2**-.5, 0., 0., 2**-.5]]).repeat(4, 1)
        shift = torch.tensor([2., 3., 0.])
        env.scene["vault_box"].data.root_pos_w += shift
        env.scene["vault_box"].data.root_quat_w = task.quat_mul(turn, env.scene["vault_box"].data.root_quat_w)
        self.assertTrue(torch.allclose(task.goal_position(env), center + shift + task.quat_rotate(turn, before - center), atol=1e-5))

    def test_reference_interpolation_and_world_transforms(self):
        env = fake_env()
        time = torch.full((4,), 3.333)
        sampled = task.interpolate_motion(env, time)
        targets = task.transform_reference(env, sampled)
        self.assertTrue(torch.allclose(targets["root_pos"], sampled["root_pos"] + env.scene.env_origins, atol=1e-5))
        self.assertTrue(torch.allclose(targets["body_pos"], sampled["body_pos"] + env.scene.env_origins[:, None], atol=1e-5))
        self.assertTrue(torch.allclose(targets["body_quat"].norm(dim=-1), torch.ones(4, len(BODIES)), atol=1e-6))

    def test_tracking_reward_is_one_for_matching_state(self):
        env = fake_env()
        place_at_s(env, 2, .2)
        targets = task.reference_targets(env)
        data = env.scene["robot"].data
        data.root_pos_w = targets["root_pos"].clone()
        data.root_quat_w = targets["root_quat"].clone()
        data.root_lin_vel_w = targets["root_vel"].clone()
        data.joint_pos = targets["joint_pos"].clone()
        data.body_pos_w = targets["body_pos"].clone()
        data.body_quat_w = targets["body_quat"].clone()
        for kind in ("root_pos", "root_quat", "root_vel", "joint_pos", "body_pos", "body_quat"):
            self.assertTrue(torch.allclose(task.climb_tracking(env, kind, .3), torch.ones(4), atol=1e-4), kind)


if __name__ == "__main__":
    unittest.main(verbosity=2)
