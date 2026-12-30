"""Run the real 4A.1 student, teacher, optimizer and runner against a small CPU scene."""

import contextlib
from copy import deepcopy
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests import test_stage4a_dagger as base
from scripts.tests.test_stage4a1_metrics import events
from scripts.tests.test_stage5a_entry import settings
from scripts.tests.test_stage5a_ppo import G1_JOINT_ORDER, OnPolicyRunner, policy_config
from scripts.tests.test_stage5a_sensors import defaults, sensors
from instinct_rl.composable_parkour.depth_stage4a import DEPTH_SCHEMA, load_student
from instinct_rl.composable_parkour.depth_stage4a1 import configure_stage4a1
from instinct_rl.composable_parkour.depth_stage5a import PushCfg


class Scene:
    num_envs, num_actions, num_rewards = 8, 29, 1

    def __init__(self, cfg, fmt):
        self.unwrapped = self.transition = self
        self.cfg, self.v3, self.fmt = cfg.transition, cfg.v3, fmt
        self.executed, self.inputs = [], []
        offset = torch.zeros(8, 29)
        term = NS(_joint_names=G1_JOINT_ORDER, _scale=1., _joint_ids=slice(None), _offset=offset,
                  cfg=NS(use_default_offset=True, clip=None))
        self.action_manager = NS(get_term=lambda name: term)
        self.scene = {"robot": NS(data=NS(default_joint_pos=offset))}

    def get_obs_format(self):
        return self.fmt

    def sensor_metrics(self):
        return {"Depth/alpha": 1., "Depth/actor_invalid_fraction": torch.tensor(.1)}

    def get_observations(self):
        student = torch.rand(8, 6612)
        student[:, :3] = 0.
        student[1, 0] = 1.1
        student[:, 323:468] = self.history
        teacher = torch.cat((torch.rand(8, 527), student[:, :468]), 1)
        student[:, 3:323] += .1  # Only the proprioceptive measurements differ.
        self.current = student, teacher
        return student, {"observations": dict(policy=student, teacher=teacher)}

    def reset(self):
        self.history = torch.zeros(8, 145)
        return self.get_observations()

    def step(self, action):
        self.inputs.append(self.current)
        self.executed.append(action.clone())
        self.history = torch.cat((self.history[:, 29:], action), 1)
        student, info = self.get_observations()
        row = events([0, 0, 1, 2, 1, 2, 1, 2])
        row["phase"][4:] = torch.tensor([2, 2, 3, 3])
        row["success"][-2] = True
        info["stage4a"] = dict(row, fall=torch.zeros(8, dtype=torch.bool),
                               age_ms=torch.ones(8) * 20, distinct_frames=torch.ones(8) * 4)
        return student, torch.zeros(8, 1), (torch.arange(8) >= 6).long(), info


def runner(folder, cfg, agent, fmt):
    config = dict(
        policy=dict(class_name="instinct_rl.composable_parkour.depth_stage4a1:DepthDaggerActor",
                    actor_hidden_dims=[256, 128, 128], encoder_configs=policy_config()["encoder_configs"]),
        algorithm=vars(agent.algorithm).copy(), num_steps_per_env=agent.num_steps_per_env, save_interval=1,
        normalizers=dict(policy=dict(class_name="EmpiricalNormalizationWithPassthrough",
                                     passthrough_slices=[(468, 6612)])), frozen_normalizers=["policy"],
    )
    result = OnPolicyRunner(Scene(cfg, fmt), config, log_dir=str(folder))
    result.writer = Mock()
    return result


class Stage4A1DaggerTest(unittest.TestCase):
    def setUp(self):
        base.Stage4ADaggerTest.setUp(self)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(OnPolicyRunner.learn.__globals__, store_code_state=Mock()))
        stack.enter_context(patch("torch.cuda.mem_get_info", return_value=(0, 0)))
        self.cache = self.folder / "bank.npz"
        self.cache.write_bytes(b"test IK cache for digest binding")
        alg, rms = base.Stage4ADaggerTest.build(self)
        rms(self.raw)
        self.source = self.folder / "model_7000.pt"
        torch.save(dict(alg.state_dict(), iter=7000, policy_normalizer_state_dict=rms.state_dict(),
                        optimizer_state_dict={"do_not_transfer": True}), self.source)

    def configure(self, *, resume=None, p=0.):
        env, _ = settings()
        env.v3.reference.ik_path = str(self.cache)
        env.sensors = sensors.Stage5ASensorCfg(curriculum_enabled=False)
        env.depth_dr = defaults("masked_transition_depth_ppo_cfg.py", "DepthPpoRandomizationCfg")
        env.push = PushCfg(enabled=False)
        algo = NS(class_name="ComposableDepthStage4A1Dagger", teachers=[self.spec], camera_metadata=self.camera,
                  student_obs_dim=6612, student_obs_schema=DEPTH_SCHEMA, learning_rate=3.e-5, num_learning_epochs=1,
                  num_mini_batches=2, max_grad_norm=1., optimizer_class_name="Adam", teacher_takeover_probability=p)
        agent = NS(algorithm=algo, init_checkpoint=str(self.source), num_steps_per_env=4)
        configure_stage4a1(env, agent, resume=resume)
        return env, agent

    def test_online_labels_frozen_rms_and_continuation(self):
        env, agent = self.configure()
        train = runner(self.folder, env, agent, self.fmt)
        train.initialize_from_student(agent.init_checkpoint)
        alg = train.alg
        actor, _ = load_student(self.source)
        rms = deepcopy(alg.policy_rms.state_dict())
        net = deepcopy(alg.actor_critic.state_dict())
        teacher = alg.teacher_adapters[0]
        weights = deepcopy(teacher.actor.state_dict())
        teacher_rms = deepcopy(teacher.normalizer.state_dict())
        self.assertEqual(alg.current_learning_iteration, 0)
        self.assertFalse(alg.optimizer.state)
        self.assertTrue(all(k.startswith(("actor.", "encoders.")) for k in net))
        self.assertFalse(hasattr(alg, "reference_policy") or hasattr(alg, "prior"))
        train.learn(1)
        self.assertTrue(alg._checked_shared_inputs)
        self.assertFalse(alg.policy_rms.training or teacher.actor.training or teacher.normalizer.training)
        torch.testing.assert_close(alg.policy_rms.state_dict(), rms, rtol=0, atol=0)
        torch.testing.assert_close(teacher.actor.state_dict(), weights, rtol=0, atol=0)
        torch.testing.assert_close(teacher.normalizer.state_dict(), teacher_rms, rtol=0, atol=0)
        for i, (student, clean) in enumerate(train.env.inputs):
            torch.testing.assert_close(train.env.executed[i], actor(student))
            torch.testing.assert_close(alg.storage.action_labels[i], teacher.act(clean))
        self.assertFalse(torch.equal(alg.storage.actions, alg.storage.action_labels))
        for part in ("actor.", "encoders."):
            self.assertTrue(any(not torch.equal(net[k], v) for k, v in alg.actor_critic.state_dict().items()
                                if k.startswith(part)))
        batch = next(alg.storage.mini_batch_generator(1, 1))
        losses, _, _ = alg.compute_losses(batch)
        self.assertEqual(list(losses), ["distillation_loss"])
        expected = (alg.actor_critic.act_inference(batch.obs) - batch.action_labels).square().mean()
        torch.testing.assert_close(losses["distillation_loss"], expected)
        logs = {c.args[0]: c.args[1] for c in train.writer.add_scalar.call_args_list}
        self.assertEqual(logs["Distill/rollin_rate"], 0.)
        self.assertEqual(logs["Distill/depth_alpha"], 1.)
        self.assertEqual(logs["Distill/phase/fast_turn/samples"], 4.)
        self.assertEqual(logs["Distill/up/window_attempts"], 4.)
        self.assertEqual(logs["Distill/up/training_success_rate"], 1.)

        self.source.unlink()
        path = self.folder / "model_1.pt"
        cfg, opts = self.configure(resume=path, p=1.)
        self.assertIsNone(opts.init_checkpoint)
        self.assertEqual(cfg.stage5a_iteration, 1)
        again = runner(self.folder, cfg, opts, self.fmt)
        again.load(path)
        self.assertEqual(again.current_learning_iteration, 1)
        self.assertEqual(again.alg._teacher_rollin_prob(), 0.)
        self.assertEqual(again.alg.diagnostics.attempts, [4, 4])
        self.assertTrue(again.alg.optimizer.state)
        torch.testing.assert_close(again.alg.optimizer.state_dict(), alg.optimizer.state_dict())
        online, _ = load_student(path)
        torch.testing.assert_close(again.get_inference_policy()(self.raw), online(self.raw))
        again.learn(1)
        self.assertEqual(again.alg.diagnostics.attempts, [8, 8])
        self.assertEqual(again.current_learning_iteration, 2)
        torch.testing.assert_close(again.alg.policy_rms.state_dict(), rms, rtol=0, atol=0)

    def test_takeover_and_version_guards(self):
        env, agent = self.configure(p=1.)
        train = runner(self.folder, env, agent, self.fmt)
        train.initialize_from_student(agent.init_checkpoint)
        train.learn(1)
        torch.testing.assert_close(train.alg.storage.actions, train.alg.storage.action_labels)
        with self.assertRaisesRegex(ValueError, "resume"):
            self.configure(resume=self.source)
        with self.assertRaisesRegex(ValueError, "original Stage 4A"):
            train.initialize_from_student(self.folder / "model_1.pt")
        train.alg._checked_shared_inputs = False
        train.alg.storage.step = 1
        for idx in (0, 467):
            wrong = self.raw.clone()
            wrong[:, idx] += 1.
            with self.assertRaisesRegex(RuntimeError, "command or executed-action"):
                train.alg.prepare_observation_pack(dict(self.pack, policy=wrong))


if __name__ == "__main__":
    unittest.main()
