"""Step35 clock, real reference adapter and PPO. Only physics and Kit are stubbed."""
from contextlib import redirect_stdout
from dataclasses import dataclass
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_mirror_motion import ROOT, G1_JOINT_ORDER, LINKS, _load_buffer
from scripts.tests.test_mirror_teacher import TrackingFixture, adapter
from scripts.tests.test_omni_loco_amp import config, rollout, OnPolicyRunner
from scripts.instinct_rl.cli_args import configure_mirror_frame
from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.step35_motion import Step35Cache, source_clock, tracking_scale


def load_modules():
    data, mirror = _load_buffer()
    parent = adapter(mirror)
    folder = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"

    def load(name):
        spec = importlib.util.spec_from_file_location("g1." + name, folder / (name + ".py"))
        mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    with patch.dict(sys.modules, {
        "g1.mirror_buffer": mirror, "g1.mirror_teacher_cfg": parent,
        "instinctlab.motion_reference.motion_buffer": SimpleNamespace(MotionBuffer=mirror.MotionBuffer),
        "isaaclab.utils": SimpleNamespace(configclass=dataclass),
        "isaaclab.managers": SimpleNamespace(TerminationTermCfg=SimpleNamespace),
    }):
        buffer = load("step35_buffer")
        sys.modules["isaaclab.utils"].configclass = lambda x: x
        teacher = load("step35_teacher_cfg")
    return data, buffer, parent, teacher


class StepFixture(TrackingFixture):
    def __init__(self, modules, cache, **options):
        data, buffer, self.mdp, teacher = modules
        cfg = buffer.Step35BufferCfg(**options)
        self.cfg = SimpleNamespace(coordinate_frame="edge", legacy_link_velocity=False,
                                   scene=SimpleNamespace(motion_reference=SimpleNamespace(motion_buffers={"mirror": cfg})))
        n = self.num_envs
        view = SimpleNamespace(shared_metatype=SimpleNamespace(dof_names=G1_JOINT_ORDER),
                               get_dof_limits=lambda: torch.zeros(1, 29, 2))
        self.buf = cfg.class_type(cfg, view, LINKS, None, self.device)
        self.buf.cache = cache
        self.buf.set_env_ids_assignments(slice(0, n))
        self.ref = SimpleNamespace(motion_buffers={"mirror": self.buf}, _timestamp=torch.zeros(n),
                                   data=data.MotionReferenceData.make_empty(n, 1, 29, len(LINKS)))
        self.ids = torch.arange(n)
        self.robot = Mock(body_names=BODIES[:2])
        sensor = SimpleNamespace(body_names=BODIES, data=SimpleNamespace(net_forces_w=torch.zeros(n, len(BODIES), 3)))

        class Scene(dict):
            env_origins = torch.arange(n * 3).view(n, 3).float()
            sensors = {"contact_forces": sensor}

        self.scene = Scene(robot=self.robot, motion_reference=self.ref)
        self.extras = {}
        self.failure = torch.zeros(n, dtype=torch.bool)
        self.termination_manager = SimpleNamespace(
            get_term=lambda name: self.failure if name == "fall" else torch.zeros_like(self.failure))
        self.end = teacher.Step35End(None, self)
        self.auxiliary = teacher.auxiliary_support

    def step(self, actions):
        self.ref._timestamp.add_(.02)
        self._target()
        aux = self.auxiliary(self)
        end = self.end(self)
        done = end | self.failure | aux
        ids = done.nonzero().flatten()
        self.end.reset(ids)
        self.buf.reset(ids, torch.zeros_like(done))
        self.ref._timestamp[ids] = 0.
        self._target()
        obs, infos = self.get_observations()
        infos.update(time_outs=end, step35=self.step35_step)
        return obs, -.01 * actions.square().sum(1, keepdim=True), done.long(), infos


class Step35TeacherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.modules = load_modules()
        cls.cache = Step35Cache(G1_JOINT_ORDER, LINKS)

    def test_clock_endpoint_and_all_channels(self):
        group = torch.arange(4)
        start, tail, end = self.cache.windows[:, 2:].unbind(1)
        for speed, expected in (([1.] * 4, [89, 89, 55, 55]), ([.85, .85, .90, .90], [104, 104, 61, 61])):
            alpha = torch.tensor(speed)
            elapsed = torch.arange(108)[:, None] * .02
            frame, valid, reached = source_clock(start, end, alpha, elapsed)
            self.assertEqual((reached & valid).sum(0).tolist(), [1] * 4)
            self.assertEqual((valid.sum(0) - 1).tolist(), expected)
            torch.testing.assert_close(frame[expected, group], end.float())
            torch.testing.assert_close(frame[1], start + 1.2 * alpha)
            torch.testing.assert_close(tracking_scale(tail, tail, end, .3), torch.ones(4))
            torch.testing.assert_close(tracking_scale(end, tail, end, .3), torch.full((4,), .3))
            phase = torch.full((4,), .35)
            dh = torch.tensor([.011, -.033, .04, -.04])
            slow = self.cache.sample_phase(group >= 2, group % 2, phase, dh, alpha)
            normal = self.cache.sample(group, start + phase * (end-start), dh, torch.ones_like(alpha))
            for key, value in normal.items():
                factor = alpha.view(4, *([1] * (value.ndim - 1))) if "vel" in key else 1.
                torch.testing.assert_close(slow[key], value * factor)
                if "quat" in key:
                    torch.testing.assert_close(value.norm(dim=-1), torch.ones_like(value[..., 0]))

    def test_asynchronous_reset_and_terminal_priority(self):
        env = StepFixture(self.modules, self.cache, rsi=False, xy_noise=0., variable_speed=False, height_delta=.01)
        env.reset()
        buf = env.buf
        self.assertTrue(buf.is_full.all())
        self.assertEqual(buf.start_index.tolist(), [670, 670, 765, 765] * 4)
        state = self.modules[0].MotionReferenceState.make_empty(env.num_envs, 29)
        buf.fill_init_reference_state(env.ids, env.scene.env_origins, state)
        for name in ("joint_pos", "joint_vel", "base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w"):
            torch.testing.assert_close(getattr(state, name), getattr(env.ref.data, name)[:, 0])
        env.ref._timestamp.copy_(buf.assigned_motion_lengths)
        env.failure[0] = True
        env._target()
        end = env.end(env)
        self.assertFalse(end[0])
        self.assertTrue(end[1:].all())
        self.assertEqual(env.step35_step["reason"].tolist(), [1] + [0] * 15)
        self.assertTrue(env.step35_step["is_full"].all())
        torch.testing.assert_close(buf.tracking_weight, torch.full_like(buf.alpha, .3))
        pose = buf.terrain.box_pose.clone()
        buf.cfg.rsi, buf.cfg.variable_speed, buf.cfg.xy_noise = True, True, .01
        for _ in range(2):
            buf.reset(env.ids[:4], env.failure)
        self.assertFalse(buf.is_full[:4].any())
        torch.testing.assert_close(buf.terrain.box_pose[4:], pose[4:])
        self.assertTrue(env.step35_step["is_full"].all())
        buf.fill_init_reference_state(env.ids, env.scene.env_origins, state)
        buf.fill_motion_data(env.ids, torch.zeros(env.num_envs, 1), env.scene.env_origins, env.ref.data)
        displacement = state.base_pos_w - env.ref.data.base_pos_w[:, 0]
        local = torch.bmm(displacement[:, None], buf.edge_basis).squeeze(1)
        self.assertLessEqual(float(local.abs().max()), .01001)
        # The Full descent starts close to the exit. Both original and mirror
        # must keep the most forward sphere of the supporting foot behind it.
        ids = env.ids[4:][buf.group[4:] >= 2]
        group = buf.group[ids]
        index = buf.start_index[ids] - buf.cache.start[group]
        contacts = buf.cache.contacts[group, index]
        spheres = buf.cache.feet[group, 2:4, index, :, :, 0].mean(1)
        front = spheres[contacts].amax(1)
        self.assertTrue((front + local[ids, 0] <= -.00599).all())

    def test_train_play_and_imitation_only_fade(self):
        _, _, _, teacher = self.modules
        for play in (False, True):
            cfg = (teacher.Step35TeacherPlayEnvCfg if play else teacher.Step35TeacherEnvCfg)()
            cfg.scene = SimpleNamespace(motion_reference=SimpleNamespace())
            cfg.sim = SimpleNamespace(physx=SimpleNamespace())
            cfg.events, cfg.terminations, cfg.curriculum = Mock(), Mock(), Mock()
            cfg.observations, cfg.rewards = Mock(), Mock()
            cfg.monitors = SimpleNamespace(dataset=object())
            terms = cfg.rewards.rewards
            regularizer = terms.action_rate_l2.func
            names = ("base_position", "base_rot", "link_pos", "link_rot", "link_lin_vel", "link_ang_vel")
            for name in names:
                getattr(terms, name + "_imitation_gauss").params = {"std": .3}
            with patch.object(teacher, "_configure_platforms") as platforms:
                cfg.__post_init__()
            buf = cfg.scene.motion_reference.motion_buffers["mirror"]
            platforms.assert_called_once_with(cfg.scene, buf.settings, thickness=.40)
            self.assertEqual(buf.rsi, not play)
            self.assertEqual(buf.xy_noise, 0. if play else .01)
            self.assertIs(regularizer, terms.action_rate_l2.func)
            reward = SimpleNamespace(motion_reference=Mock())
            buf.tracking_weight = torch.tensor([1., .3])
            env = SimpleNamespace(scene={"motion_reference": cfg.scene.motion_reference})
            with patch.dict(sys.modules, {"instinctlab.envs.mdp.rewards": reward}):
                for channel in names:
                    name = channel + "_imitation_gauss"
                    getattr(reward.motion_reference, name).return_value = torch.ones(2)
                    term = getattr(terms, name)
                    torch.testing.assert_close(term.func(env, **term.params), buf.tracking_weight)

    def test_update_and_checkpoint(self):
        torch.manual_seed(42)
        env = StepFixture(self.modules, self.cache)
        env.cfg.coordinate_frame = "object"
        env.buf.cfg.sampling.ema_alpha = .125

        def runner():
            cfg = config(steps=24, ppo_only=True)
            cfg["algorithm"].update(class_name="Step35TeacherPPO")
            return OnPolicyRunner(env, cfg)

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            original = runner()
            env.failure[2] = True
            rollout(original)
            losses, stats = original.alg.update(0)
            self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
            self.assertIn("Step35/down_original/last_window_completion", stats)
            self.assertGreater(original.alg.transition_metrics()["Step35/down_original/full/episodes"], 0)
            self.assertGreater(float(env.buf.rsi.visits[2].sum()), 0.)
            ema = env.buf.rsi.ema.clone()
            original.alg.course.level = 2
            original.current_learning_iteration = 1
            ckpt = Path(folder) / "model_1.pt"
            original.save(ckpt)
            env.buf.cfg.sampling.ema_alpha = .05
            env.buf.rsi.ema.zero_()
            original.alg.course.level = 0
            env.cfg.coordinate_frame = "edge"
            args = SimpleNamespace(task="Instinct-Composable-Step35-Mirror-G1-v0", coordinate_frame=None)
            configure_mirror_frame(env.cfg, args, ckpt)
            self.assertEqual(env.cfg.run_name, "Step35Mirror_object")
            self.assertEqual(env.buf.cfg.sampling.ema_alpha, .125)
            resumed = runner()
            resumed.load(ckpt)
            self.assertEqual(resumed.current_learning_iteration, 1)
            self.assertTrue((env.buf.terrain.stage == 2).all())
            torch.testing.assert_close(env.buf.rsi.ema, ema)
            probe = env.get_observations()[0]
            torch.testing.assert_close(resumed.get_inference_policy()(probe), original.get_inference_policy()(probe))
            with self.assertRaisesRegex(ValueError, "Step35"):
                resumed.alg.load_state_dict({"mirror_teacher_version": 2})


if __name__ == "__main__":
    unittest.main()
