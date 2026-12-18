"""CPU regression checks: run with `python scripts/tests/test_unified_ppo.py`."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mdp = load_file("stage3_tensors", "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/unified_ppo_utils.py")
transfer = load_file("stage3_transfer", "source/instinct_rl/instinct_rl/utils/student_checkpoint.py")
normalizer_type = load_file("stage3_norm", "source/instinct_rl/instinct_rl/modules/normalizer.py").EmpiricalNormalization


def fake_env(dt=0.02):
    count = 8
    quat = torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1)
    position = torch.zeros(count, 3)
    position[:, 2] = 0.75
    defaults = torch.cat((position.clone(), quat, torch.zeros(count, 6)), -1)
    data = NS(root_pos_w=position, root_quat_w=quat, default_root_state=defaults,
              root_lin_vel_w=torch.tensor([[1., 0., 0.]]).repeat(count, 1),
              root_ang_vel_w=torch.zeros(count, 3), joint_vel=torch.zeros(count, 29),
              projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1))
    ref = NS(assigned_motion_lengths=torch.ones(count), _timestamp=torch.zeros(count),
             data=NS(validity=torch.ones(count, 1, dtype=torch.bool)), ALL_INDICES=torch.arange(count),
             aiming_frame_idx=torch.zeros(count, dtype=torch.long),
             reference_frame=NS(joint_pos=torch.ones(count, 1, 29)))
    class Scene(dict):
        env_origins = torch.zeros(count, 3)
    forces = torch.zeros(count, 2, 3)
    forces[:, :, 2] = 50.
    scene = Scene(robot=NS(data=data), contact_forces=NS(data=NS(net_forces_w=forces)),
                  vault_box=NS(data=NS(root_pos_w=torch.zeros(count, 3), root_quat_w=quat)),
                  motion_reference=ref)
    return NS(num_envs=count, device="cpu", cfg=NS(stage3_box_size=(1.0, 0.7, 0.6), stage3_approach_sign=1.,
              stage3_front_distance_range=(1.5, 2.5), stage3_exit_distance_range=(0.8, 1.5),
              stage3_play_front_distance=2.0, stage3_play_exit_distance=1.0,
              stage3_velocity_arrow_height=1.15, stage3_velocity_arrow_separation=0.18,
              stage3_velocity_arrow_scale=0.7),
              scene=scene, step_dt=dt, command_manager=NS(get_command=lambda _: torch.zeros(count, 3)),
              termination_manager=NS(terminated=torch.zeros(count, dtype=torch.bool)),
              episode_length_buf=torch.ones(count, dtype=torch.long),
              _stage3_goal_reached=torch.zeros(count, dtype=torch.bool),
              _stage3_goal_step=torch.zeros(count, dtype=torch.long), _stage3_foot_ids=[0, 1])


class RewardTests(unittest.TestCase):
    def test_partition_and_commands(self):
        env = fake_env()
        self.assertEqual(mdp.group_ids(env).tolist(), [0, 0, 1, 1, 2, 2, 2, 2])
        self.assertTrue(torch.equal(mdp.velocity_command(env)[:2], torch.zeros(2, 3)))
        self.assertTrue(torch.equal(mdp.velocity_command(env)[2:, 0], torch.ones(6)))

    def test_transition_command_ignores_resampling_and_reset_region(self):
        env = fake_env()
        for region in (0, 1, 2):
            env._stage3_reset_region = torch.full((8,), region)
            sampled = torch.randn(8, 3) * 2
            env.command_manager.get_command = lambda _: sampled
            result = mdp.velocity_command(env)
            self.assertTrue(torch.equal(result[:2], sampled[:2]))
            self.assertTrue(torch.equal(result[2:], torch.tensor([[1., 0., 0.]]).repeat(6, 1)))

    def test_velocity_arrows_show_effective_command_and_measured_world_velocity(self):
        env = fake_env()
        env.command_manager.get_command = lambda _: torch.tensor([[0.5, -0.2, 0.4]]).repeat(8, 1)
        env.scene["robot"].data.root_quat_w[:] = torch.tensor([2**-0.5, 0., 0., 2**-0.5])
        env.scene["robot"].data.root_lin_vel_w[:] = torch.tensor([0., 0.6, -0.2])
        before = env.scene["robot"].data.root_pos_w.clone()
        arrows = mdp.velocity_arrow_data(env)
        directions = mdp.quat_rotate(arrows["orientations"], torch.tensor([[1., 0., 0.]]).repeat(16, 1))
        self.assertTrue(torch.equal(arrows["marker_indices"], torch.tensor([0] * 8 + [1] * 8)))
        self.assertTrue(torch.allclose(directions[0], torch.tensor([0.2, 0.5, 0.]) / (0.29**0.5), atol=1e-6))
        self.assertTrue(torch.allclose(directions[4], torch.tensor([0., 1., 0.]), atol=1e-6))
        self.assertTrue(torch.allclose(directions[12], torch.tensor([0., 1., 0.]), atol=1e-6))
        self.assertAlmostEqual(arrows["scales"][4, 0].item(), 0.7, places=6)
        self.assertAlmostEqual(arrows["scales"][12, 0].item(), 0.42, places=6)
        self.assertAlmostEqual(arrows["translations"][4, 2].item(), 1.9, places=6)
        self.assertAlmostEqual(arrows["translations"][12, 2].item(), 2.08, places=6)
        self.assertTrue(torch.equal(env.scene["robot"].data.root_pos_w, before))

    def test_velocity_arrows_stay_horizontal_when_robot_pitches(self):
        env = fake_env()
        env.scene["robot"].data.root_quat_w[:] = torch.tensor([3**0.5 / 2, 0., 0.5, 0.])
        env.scene["robot"].data.root_lin_vel_w[:] = torch.tensor([1., 0., 2.])
        arrows = mdp.velocity_arrow_data(env)
        directions = mdp.quat_rotate(arrows["orientations"], torch.tensor([[1., 0., 0.]]).repeat(16, 1))
        self.assertTrue(torch.allclose(directions[4], torch.tensor([1., 0., 0.]), atol=1e-6))
        self.assertTrue(torch.allclose(directions[12], torch.tensor([1., 0., 0.]), atol=1e-6))
        self.assertAlmostEqual(arrows["scales"][12, 0].item(), 0.7, places=6)

    def test_velocity_arrows_hide_zero_speed_without_nan(self):
        env = fake_env()
        env.scene["robot"].data.root_lin_vel_w.zero_()
        arrows = mdp.velocity_arrow_data(env)
        self.assertEqual(arrows["scales"][:2].count_nonzero(), 0)
        self.assertEqual(arrows["scales"][8:].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(arrows["orientations"]).all())
        self.assertTrue((arrows["scales"][2:8, 0] > 0).all())

    def test_independent_front_exit_distance_ranges(self):
        env = fake_env()
        front = torch.arange(1000) % 2 == 0
        env.cfg.stage3_front_distance_range = (2.0, 3.0)
        env.cfg.stage3_exit_distance_range = (0.2, 0.4)
        distance = mdp.standing_face_distances(env, front)
        self.assertTrue(((distance[front] >= 2.0) & (distance[front] <= 3.0)).all())
        self.assertTrue(((distance[~front] >= 0.2) & (distance[~front] <= 0.4)).all())

    def test_front_distance_change_does_not_change_exit_samples(self):
        env = fake_env()
        front = torch.tensor([True, False, True, False])
        torch.manual_seed(17)
        original = mdp.standing_face_distances(env, front)
        env.cfg.stage3_front_distance_range = (3.0, 4.0)
        torch.manual_seed(17)
        updated = mdp.standing_face_distances(env, front)
        self.assertTrue(torch.equal(original[~front], updated[~front]))
        self.assertTrue((updated[front] > original[front]).all())

    def test_play_front_exit_distances_are_independent(self):
        env = fake_env()
        front = torch.tensor([True, False, True, False])
        env.cfg.stage3_play_front_distance = 3.0
        env.cfg.stage3_play_exit_distance = 0.9
        self.assertTrue(torch.equal(mdp.standing_face_distances(env, front, randomize=False),
                                    torch.tensor([3.0, 0.9, 3.0, 0.9])))

    def test_rejects_invalid_reset_distances(self):
        for invalid in ((2., 1.), (-1., 2.), (float("nan"), 2.)):
            with self.subTest(invalid=invalid):
                env = fake_env()
                env.cfg.stage3_front_distance_range = invalid
                with self.assertRaises(ValueError):
                    mdp.validate_reset_distances(env.cfg)

    def test_marker_position_follows_robot_without_changing_robot(self):
        env = fake_env()
        env.scene["robot"].data.root_pos_w[4, :] = torch.tensor([2., 3., 1.5])
        before = env.scene["robot"].data.root_pos_w.clone()
        positions = mdp.env_marker_positions(env)
        self.assertTrue(torch.equal(positions[:, :2], before[:, :2]))
        self.assertAlmostEqual(positions[4, 2].item(), 2.45, places=5)
        self.assertTrue(torch.equal(env.scene["robot"].data.root_pos_w, before))

    def test_critic_reference_only_in_skill_anchor(self):
        env = fake_env()
        state = mdp.reference_state(env)
        self.assertEqual(state.shape, (8, 30))
        self.assertEqual(state[[0, 1, 4, 5, 6, 7]].count_nonzero(), 0)
        self.assertTrue((state[2:4] == 1).all())

    def test_velocity_uses_yaw_frame(self):
        env = fake_env()
        env.scene["robot"].data.root_quat_w[:] = torch.tensor([2**-0.5, 0., 0., 2**-0.5])
        env.scene["robot"].data.root_lin_vel_w[:] = torch.tensor([0., 1., 0.])
        self.assertTrue(torch.allclose(mdp.track_velocity(env)[2:], torch.ones(6), atol=1e-6))

    def test_goal_bonus_once_and_recovery(self):
        env = fake_env()
        env.scene["robot"].data.root_pos_w[4:, 1] = 1.85
        env.scene["robot"].data.root_pos_w[5, 2] = 1.5  # Still on the box / airborne.
        env.termination_manager.terminated[6] = True  # No reward on a failure step.
        first = mdp.goal_bonus(env) * env.step_dt
        self.assertEqual(first.tolist(), [0., 0., 0., 0., 1., 0., 0., 1.])
        self.assertEqual(mdp.goal_bonus(env).count_nonzero(), 0)
        self.assertFalse(mdp.recovered(env).any())
        env.episode_length_buf += 100
        self.assertEqual(mdp.recovered(env).tolist(), [False, False, False, False, True, False, False, True])
        env._stage3_goal_reached[4] = False  # An episode reset re-arms just that environment.
        self.assertEqual((mdp.goal_bonus(env) * env.step_dt)[4], 1.)

    def test_bonus_independent_of_control_dt(self):
        for dt in (0.01, 0.02, 0.04):
            env = fake_env(dt)
            env.scene["robot"].data.root_pos_w[4:, 1] = 1.85
            self.assertTrue(torch.equal((mdp.goal_bonus(env) * dt)[4:], torch.ones(4)))

    def test_airborne_goal_is_not_a_landing(self):
        env = fake_env()
        env.scene["robot"].data.root_pos_w[4:, 1] = 1.85
        env.scene["contact_forces"].data.net_forces_w[:] = 0
        self.assertFalse(mdp.goal_bonus(env).any())

    def test_goal_and_corridor_follow_rotated_box(self):
        env = fake_env()
        env.scene["vault_box"].data.root_quat_w[:] = torch.tensor([2**-0.5, 0., 0., 2**-0.5])
        env.scene["robot"].data.root_pos_w[4:, 0] = -1.85
        self.assertTrue(torch.allclose(mdp.goal_delta(env)[4:], torch.zeros(4, 3), atol=1e-6))
        env.scene["robot"].data.root_pos_w[4, 1] = 0.6
        self.assertTrue(mdp.outside_corridor(env)[4])
        self.assertFalse(mdp.outside_corridor(env)[:4].any())

    def test_skill_terminal_goal_uses_clip_end(self):
        env = fake_env()
        self.assertEqual(mdp.proximity(env, terminal=True).count_nonzero(), 0)
        env.scene["motion_reference"]._timestamp[:] = 0.99
        self.assertEqual(mdp.proximity(env, terminal=True).count_nonzero(), 0)
        env.scene["motion_reference"].data.validity[:] = False
        self.assertTrue((mdp.proximity(env, terminal=True) > 0).all())


class TransferTests(unittest.TestCase):
    def fixture(self, directory):
        model = NS(actor=nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2)), critic=nn.Linear(6, 1),
                   std=torch.full((2,), 0.15))
        norm = normalizer_type(3)
        norm(torch.randn(10, 3) + 2)
        path = Path(directory) / "model_123.pt"
        (path.parent / "params").mkdir(exist_ok=True)
        (path.parent / "params/agent.yaml").write_text(yaml.safe_dump({"algorithm": {"student_obs_schema": [["obs", 3]]}}))
        checkpoint = {"model_state_dict": {"actor." + k: v.clone() + 1 for k, v in model.actor.state_dict().items()},
                      "policy_normalizer_state_dict": norm.state_dict(), "iter": 123,
                      "optimizer_state_dict": {"ignored": True}}
        torch.save(checkpoint, path)
        return model, normalizer_type(3), path

    def test_transfer_preserves_actor_output_and_leaves_critic_std(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            critic = {key: value.clone() for key, value in model.critic.state_dict().items()}
            transfer.initialize_student(model, norm, path, [("obs", 3)])
            saved = torch.load(path, weights_only=True)
            source = nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2))
            source.load_state_dict({k.removeprefix("actor."): v for k, v in saved["model_state_dict"].items()})
            obs = torch.randn(8, 3)
            self.assertTrue(torch.equal(model.actor(norm(obs)), source(norm(obs))))
            self.assertFalse(norm.training)
            self.assertTrue(all(torch.equal(v, critic[k]) for k, v in model.critic.state_dict().items()))
            self.assertTrue(torch.equal(model.std, torch.full((2,), .15)))

    def test_rejects_schema_history_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            with self.assertRaisesRegex(ValueError, "order/history"):
                transfer.initialize_student(model, norm, path, [("obs", 15)])

    def test_accepts_hydra_list_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            # Hydra/OmegaConf can turn the runner's list of tuples into lists of lists.
            transfer.initialize_student(model, norm, path, [["obs", 3]])

    def test_schema_mismatch_reports_both_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            with self.assertRaises(ValueError) as error:
                transfer.initialize_student(model, norm, path, [["obs", 15]])
            self.assertIn("3D", str(error.exception))
            self.assertIn("15D", str(error.exception))

    def test_rejects_reordered_terms_with_equal_total_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            (path.parent / "params/agent.yaml").write_text(
                yaml.safe_dump({"algorithm": {"student_obs_schema": [["a", 1], ["b", 2]]}})
            )
            with self.assertRaisesRegex(ValueError, "order/history"):
                transfer.initialize_student(model, norm, path, [["b", 2], ["a", 1]])

    def test_accepts_hist5_schema_after_hydra_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            names = ["height_scan", "velocity_command", "projected_gravity", "base_ang_vel",
                     "joint_pos_rel", "joint_vel", "last_action"]
            dims = [2635, 15, 15, 15, 145, 145, 145]
            schema = [[name, dim] for name, dim in zip(names, dims)]
            (path.parent / "params/agent.yaml").write_text(
                yaml.safe_dump({"algorithm": {"student_obs_dim": 3115, "student_obs_schema": schema}})
            )
            model.actor = nn.Linear(3115, 2)
            norm = normalizer_type(3115)
            torch.save({"model_state_dict": {"actor." + k: v for k, v in model.actor.state_dict().items()},
                        "policy_normalizer_state_dict": norm.state_dict()}, path)
            transfer.initialize_student(model, norm, path, schema)

    def test_invalid_normalizer_does_not_partially_transfer_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            model, norm, path = self.fixture(directory)
            before = {k: v.clone() for k, v in model.actor.state_dict().items()}
            with self.assertRaises(RuntimeError):
                transfer.initialize_student(model, normalizer_type(5), path, [("obs", 3)])
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.actor.state_dict().items()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
