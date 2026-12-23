"""Stage 1B.2 CPU integration: real reference, PPO and checkpoint, synthetic physics."""

import argparse
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, ROOT, _load_buffer
from scripts.tests.test_omni_loco_amp import OnPolicyRunner, config, rollout
from scripts.composable_parkour.evaluate_mirror import load_policy
from scripts.instinct_rl import cli_args
from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.mirror_motion import GROUPS


def adapter(buffer):
    """Use the task functions with the simulator's manager objects replaced by small fixtures."""
    package = "tracking.perceptive.config.g1"
    path = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/mirror_teacher_cfg.py"
    spec = importlib.util.spec_from_file_location(package + ".mirror_teacher_cfg", path)
    module = importlib.util.module_from_spec(spec)
    class Climb58Parent:
        def __post_init__(self):
            pass

    mdp = SimpleNamespace(illegal_contact=None)
    managers = SimpleNamespace(EventTermCfg=Mock(), ManagerTermBase=Mock, SceneEntityCfg=Mock(),
                               TerminationTermCfg=SimpleNamespace)
    with patch.dict(sys.modules, {
        "isaaclab": SimpleNamespace(envs=SimpleNamespace(mdp=mdp)), "isaaclab.envs": SimpleNamespace(mdp=mdp),
        "isaaclab.envs.mdp": mdp, "isaaclab.managers": managers,
        "isaaclab.utils": SimpleNamespace(configclass=lambda x: x),
        "instinctlab.motion_reference.motion_reference_manager": SimpleNamespace(MotionReferenceManager=object),
        package + ".mirror_buffer": buffer,
        package + ".perceptive_parkour_cfg": SimpleNamespace(G1ParkourClimb58EnvCfg=Climb58Parent),
        "tracking.perceptive.perceptive_env_cfg": SimpleNamespace(TerminationsCfg=object),
    }):
        spec.loader.exec_module(module)
    return module


class TrackingFixture:
    num_envs, num_actions, num_rewards, device = 16, 29, 1, "cpu"

    def __init__(self):
        data, buffer = _load_buffer()
        self.mdp = adapter(buffer)
        self.cfg = SimpleNamespace(coordinate_frame="edge", legacy_link_velocity=False)
        n = self.num_envs
        view = SimpleNamespace(shared_metatype=SimpleNamespace(dof_names=G1_JOINT_ORDER),
                               get_dof_limits=lambda: torch.zeros(1, 29, 2))
        self.buf = buffer.MirrorBuffer(buffer.MirrorBufferCfg(terrain="curriculum"), view, LINKS, None, self.device)
        self.buf.enable_trajectories()
        self.buf.set_env_ids_assignments(slice(0, n))
        ref = SimpleNamespace(motion_buffers={"mirror": self.buf}, _timestamp=torch.zeros(n),
                              data=data.MotionReferenceData.make_empty(n, 1, 29, len(LINKS)))
        self.ids = torch.arange(n)
        self.robot = Mock(body_names=BODIES[:2], data=SimpleNamespace())
        sensor = SimpleNamespace(body_names=BODIES, data=SimpleNamespace(net_forces_w=torch.zeros(n, 10, 3)))
        class Scene(dict):
            env_origins = torch.arange(n * 3).view(n, 3).float()
            sensors = {"contact_forces": sensor}
        self.ref = ref
        self.scene = Scene(robot=self.robot, motion_reference=ref)
        self.extras = {}
        self.failure = torch.zeros(n, dtype=torch.bool)
        self.termination_manager = SimpleNamespace(
            get_term=lambda key: self.failure if key == "fall" else torch.zeros_like(self.failure))
        self.end = self.mdp.SegmentEnd(None, self)

    def get_obs_format(self):
        return {"policy": {"reference": (67,), "scan": (279,), "edge": (6,), "proprio": (96,)},
                "critic": {"state": (610,)}}

    def _target(self):
        d = self.ref.data
        self.buf.fill_motion_data(self.ids, self.ref._timestamp[:, None], self.scene.env_origins, d)
        self.robot.data = SimpleNamespace(root_pos_w=d.base_pos_w[:, 0], root_lin_vel_w=d.base_lin_vel_w[:, 0],
                                          root_link_pos_w=d.base_pos_w[:, 0], root_link_lin_vel_w=d.base_lin_vel_w[:, 0],
                                          body_link_pos_w=d.link_pos_w[:, 0, 2:4], body_link_quat_w=d.link_quat_w[:, 0, 2:4])

    def reset(self):
        self.buf.reset(self.ids, torch.zeros_like(self.failure))
        self.end.reset(self.ids)
        self.ref._timestamp.zero_()
        self._target()
        return self.get_observations()

    def get_observations(self):
        d = self.ref.data
        obs = torch.cat([d.joint_pos[:, 0], d.joint_vel[:, 0], torch.zeros(self.num_envs, 9 + 279),
                         self.mdp.pelvis_position(self), self.mdp.pelvis_velocity(self), torch.zeros(self.num_envs, 96)], 1)
        critic = torch.cat([obs, torch.zeros(self.num_envs, 162)], 1)
        return obs, {"observations": {"policy": obs, "critic": critic}}

    def step(self, actions):
        self.ref._timestamp.add_(.02)
        self._target()
        end = self.end(self)
        done = end | self.failure
        ids = done.nonzero().flatten()
        self.end.reset(ids)
        self.buf.reset(ids, torch.zeros_like(done))
        self.ref._timestamp[ids] = 0.
        self._target()
        obs, infos = self.get_observations()
        infos.update(time_outs=end, mirror=self.mirror_step)
        return obs, -.01 * actions.square().sum(1, keepdim=True), done.long(), infos


class TeacherIntegrationTests(unittest.TestCase):
    def test_train_and_play_monitor_config(self):
        _, buffer = _load_buffer()
        module = adapter(buffer)
        with patch.object(module, "_configure_platforms"):
            for cls in (module.MirrorTeacherEnvCfg, module.MirrorTeacherPlayEnvCfg):
                cfg = cls()
                cfg.scene = SimpleNamespace(motion_reference=SimpleNamespace())
                cfg.sim = SimpleNamespace(physx=SimpleNamespace(gpu_max_rigid_contact_count=2**27))
                cfg.events, cfg.terminations, cfg.curriculum = Mock(), Mock(), Mock()
                cfg.observations, cfg.rewards = Mock(), Mock()
                tracking = object()
                cfg.monitors = SimpleNamespace(dataset=object(), shadowing_position=tracking)
                cfg.__post_init__()
                self.assertEqual(cfg.monitors, {"shadowing_position": tracking})
                self.assertIsNone(cfg.scene.robot_reference)
                self.assertEqual(cfg.sim.physx.gpu_max_rigid_contact_count,
                                 2**20 if cls is module.MirrorTeacherPlayEnvCfg else 2**27)

    def test_coordinate_ablation(self):
        env = TrackingFixture()
        env.reset()
        t = env.buf.terrain
        # Nonzero COM offset distinguishes the original Climb58 velocity from the old v2 link velocity.
        env.robot.data.root_lin_vel_w = env.robot.data.root_link_lin_vel_w + .1
        parser = argparse.ArgumentParser()
        cli_args.add_instinct_rl_args(parser)
        parser.set_defaults(task="Instinct-Composable-Climb58-Mirror-G1-v0")
        for frame in ("global", "object", "edge"):
            cli_args.configure_mirror_frame(env.cfg, parser.parse_args(["--coordinate_frame", frame]))
            self.assertEqual(env.cfg.run_name, f"Climb58Mirror_{frame}")
            actor, info = env.get_observations()
            critic = info["observations"]["critic"]
            self.assertEqual((actor.size(1), critic.size(1)), (448, 610))
            torch.testing.assert_close(actor[:, 346:352], critic[:, 346:352])
            p, v = actor[:, 346:349], actor[:, 349:352]
            if frame == "global":
                baseline = actor
            else:
                torch.testing.assert_close(actor[:, :346], baseline[:, :346])
                torch.testing.assert_close(actor[:, 352:], baseline[:, 352:])
                if frame == "object":
                    w, _, _, z = t.box_pose[:, 3:].unbind(1)
                    c, s = 1 - 2 * z.square(), 2 * w * z
                    def rotate(x):
                        return torch.stack([c*x[:, 0] - s*x[:, 1], s*x[:, 0] + c*x[:, 1], x[:, 2]], 1)
                    p, v = rotate(p) + t.box_pose[:, :3], rotate(v)
                else:
                    p = (t.edge_basis @ p[..., None]).squeeze(-1) + t.edge_origin
                    v = (t.edge_basis @ v[..., None]).squeeze(-1)
            torch.testing.assert_close(p, env.robot.data.root_pos_w - env.scene.env_origins)
            torch.testing.assert_close(v, env.robot.data.root_lin_vel_w)

    def test_local_end_and_edge_frame(self):
        env = TrackingFixture()
        obs, _ = env.reset()
        # Remove the lateral sign to compare the mirrored initial states.
        torch.testing.assert_close(obs[:4:2, 346:352] * torch.tensor([1, -1, 1, 1, -1, 1]),
                                   obs[1:4:2, 346:352], atol=1e-5, rtol=1e-5)
        env.ref._timestamp.copy_(env.buf.assigned_motion_lengths)
        env._target()
        env.failure[0] = True
        end = env.end(env)
        self.assertFalse(end[0])
        self.assertTrue(end[1:].all())
        self.assertEqual(env.mirror_step["source_frame"].tolist(), [270., 270., 362., 362.] * 4)
        self.assertEqual(env.mirror_step["reason"].tolist(), [1] + [0] * 15)
        env.buf.start_index.zero_()
        self.assertTrue((env.mirror_step["start_index"] > 0).any())

    def test_four_group_update_and_resume(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        env = TrackingFixture()
        env.cfg.coordinate_frame = "object"

        def make_runner():
            cfg = config(steps=24, ppo_only=True)
            cfg["algorithm"].update(class_name="MirrorTeacherPPO", entropy_coef=.005)
            cfg["policy"].update(actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128],
                                 init_noise_std=1.)
            return OnPolicyRunner(env, cfg)

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            runner = make_runner()
            before = next(runner.alg.actor_critic.actor.parameters()).detach().clone()
            rollout(runner)
            losses, stats = runner.alg.update(0)
            self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
            self.assertFalse(torch.equal(before, next(runner.alg.actor_critic.actor.parameters())))
            for group in GROUPS:
                self.assertEqual(float(stats[f"Mirror/{group}/step_share"]), .25)
            self.assertIn("Height/nominal/episodes", stats)
            self.assertIn("Mirror/down_original/last_window_strict_completion", stats)
            course = runner.alg.course
            course.level = 2
            course.window[:] = torch.tensor([42., 27., 18.])
            course.last_rates.fill_(.875)
            course.last_strict_rates.fill_(.5)
            runner.current_learning_iteration = 1
            ckpt = Path(folder) / "model_1.pt"
            runner.save(ckpt)
            env.cfg.coordinate_frame = "edge"
            args = SimpleNamespace(task="Instinct-Composable-Climb58-Mirror-G1-v0", coordinate_frame=None)
            cli_args.configure_mirror_frame(env.cfg, args, ckpt)
            self.assertEqual(env.cfg.run_name, "Climb58Mirror_object")
            course.level = 0
            course.window.zero_()
            resumed = make_runner()
            resumed.load(ckpt)
            self.assertEqual(env.cfg.coordinate_frame, "object")
            self.assertEqual(resumed.current_learning_iteration, 1)
            self.assertTrue((env.buf.terrain.stage == 2).all())
            self.assertEqual(resumed.alg.course.window.tolist(), [[42., 27., 18.]] * 4)
            self.assertEqual(resumed.alg.course.last_strict_rates.tolist(), [.5] * 4)
            probe = env.get_observations()[0]
            torch.testing.assert_close(load_policy(resumed, ckpt)(probe), runner.get_inference_policy()(probe))
            state = resumed.alg.state_dict()
            # A pre-change v2 checkpoint must keep its level and discard strict-only history.
            state["mirror_curriculum"] = dict(level=1, window=torch.full((4, 2), 42.),
                                              last_rates=torch.full((4,), .5))
            resumed.alg.load_state_dict(state)
            self.assertEqual(resumed.alg.course.level, 1)
            self.assertTrue((env.buf.terrain.stage == 1).all())
            self.assertFalse(resumed.alg.course.window.any())
            self.assertFalse(resumed.alg.course.last_rates.any())
            self.assertFalse(resumed.alg.course.last_strict_rates.any())
            state.pop("mirror_teacher_version")
            with self.assertRaisesRegex(ValueError, "Stage 1B.2"):
                resumed.alg.load_state_dict(state)


if __name__ == "__main__":
    unittest.main()
