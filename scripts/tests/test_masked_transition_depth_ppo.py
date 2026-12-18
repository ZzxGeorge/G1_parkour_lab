"""CPU integration tests for depth-student transfer and a real CNN PPO update."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl import modules
from instinct_rl.algorithms.ppo import PPO
from instinct_rl.algorithms.critic_warmup_ppo import CriticWarmupPPO
from instinct_rl.utils.student_checkpoint import initialize_student

torch.set_num_threads(1)

NAMES = ["velocity_command", "projected_gravity", "base_ang_vel", "joint_pos_rel", "joint_vel", "last_action"]


def schema(history):
    return [(name, width * history) for name, width in zip(NAMES, [3, 3, 3, 29, 29, 29])] + [("depth_image", 6144)]


def model(history=5, critic_width=667):
    fmt = {"policy": {name: (width,) for name, width in schema(history)[:-1]},
           "critic": {"privileged": (critic_width,)}}
    fmt["policy"]["depth_image"] = (4, 32, 48)
    policy = modules.build_actor_critic("EncoderActorCritic", dict(
        actor_hidden_dims=[256,128,128], critic_hidden_dims=[128,128], activation="elu", init_noise_std=.05,
        encoder_configs={"depth": dict(class_name="Conv2dHeadModel", component_names=["depth_image"],
            takeout_input_components=True, channels=[16,32,64], kernel_sizes=[3]*3,
            strides=[2]*3, paddings=[1]*3, hidden_sizes=[], nonlinearity="ELU", output_size=64)}),
        fmt, 29, 1)
    norm = modules.EmpiricalNormalizationWithPassthrough(96*history+6144,
        passthrough_slices=[(96*history,96*history+6144)])
    return policy, norm, fmt


class DepthPpoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def fixture(self, folder, history=5):
        # DAgger's unused critic has a different input than PPO's privileged critic.
        source, source_norm, _ = model(history, critic_width=96*history)
        raw = torch.rand(8,96*history+6144)
        source_norm(raw); source_norm.eval()
        folder=Path(folder); (folder/"params").mkdir()
        path=folder/"model_100.pt"
        (folder/"params/agent.yaml").write_text(yaml.safe_dump({"algorithm":{
            "class_name":"HeterogeneousMultiExpertDagger", "student_obs_schema":schema(history)}}),encoding="utf8")
        torch.save({"model_state_dict":source.state_dict(), "policy_normalizer_state_dict":source_norm.state_dict(),
                    "iter":100, "optimizer_state_dict":{"do_not_load":True}},path)
        return source, source_norm, raw, path

    def rollout(self, algo, norm):
        with torch.no_grad():
            for _ in range(4):
                obs=norm(torch.rand(8,6624)); critic=torch.randn(8,667)
                algo.act(obs,critic)
                algo.process_env_step(torch.randn(8,1)+1.,torch.zeros(8),
                    {'observations':{},'step':{}},obs,critic)
            algo.compute_returns(torch.randn(8,667))

    def warmup_algo(self, target, fmt, iterations=2):
        algo=CriticWarmupPPO(target,critic_warmup_iterations=iterations,
            critic_warmup_learning_rate=1e-4,learning_rate=1e-5,schedule='adaptive',desired_kl=.01,
            clip_param=.1,num_learning_epochs=3,num_mini_batches=2,entropy_coef=.0005,clip_min_std=.05)
        algo.init_storage(8,4,fmt,29)
        return algo

    def test_full_visual_policy_transfer_preserves_output_for_both_histories(self):
        for history in (1,5):
            with self.subTest(history=history), tempfile.TemporaryDirectory() as tmp:
                source, source_norm, raw, path = self.fixture(tmp,history)
                target, norm, _ = model(history)
                critic = deepcopy(target.critic.state_dict()); std=target.std.detach().clone()
                initialize_student(target,norm,path,schema(history))
                torch.testing.assert_close(target.act_inference(norm(raw)),source.act_inference(source_norm(raw)),rtol=0,atol=0)
                self.assertFalse(norm.training)
                torch.testing.assert_close(norm(raw)[:,96*history:],raw[:,96*history:],rtol=0,atol=0)
                for key,value in critic.items(): torch.testing.assert_close(target.critic.state_dict()[key],value,rtol=0,atol=0)
                torch.testing.assert_close(target.std,std,rtol=0,atol=0)

    def test_missing_or_nonfinite_encoder_is_rejected_without_partial_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, path = self.fixture(tmp)
            good = torch.load(path,weights_only=True)
            for invalid in ("missing", "nan"):
                target,norm,_=model(); before=deepcopy(target.state_dict()); norm_before=deepcopy(norm.state_dict())
                saved=deepcopy(good)
                keys=[k for k in saved['model_state_dict'] if k.startswith('encoders.')]
                if invalid=='missing':
                    for key in keys: del saved['model_state_dict'][key]
                else: saved['model_state_dict'][keys[0]].flatten()[0]=float('nan')
                torch.save(saved,path)
                with self.assertRaises((ValueError,RuntimeError)): initialize_student(target,norm,path,schema(5))
                for key,value in before.items(): torch.testing.assert_close(target.state_dict()[key],value,rtol=0,atol=0)
                for key,value in norm_before.items(): torch.testing.assert_close(norm.state_dict()[key],value,rtol=0,atol=0)

    def test_wrong_passthrough_mask_is_rejected_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,_,path=self.fixture(tmp)
            saved=torch.load(path,weights_only=True)
            mask=saved['policy_normalizer_state_dict']['_normalize_mask']
            mask[0]=False; mask[-1]=True  # Same number of normalized pixels, wrong positions.
            torch.save(saved,path)
            target,norm,_=model(); before=deepcopy(target.state_dict())
            with self.assertRaisesRegex(ValueError,'passthrough mask'): initialize_student(target,norm,path,schema(5))
            for key,value in before.items(): torch.testing.assert_close(target.state_dict()[key],value,rtol=0,atol=0)

    def test_real_ppo_updates_cnn_actor_critic_and_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,_,path=self.fixture(tmp)
            target,norm,fmt=model(); initialize_student(target,norm,path,schema(5))
            algo=PPO(target,learning_rate=1e-5,schedule='adaptive',desired_kl=.01,
                clip_param=.1,num_learning_epochs=3,num_mini_batches=2,entropy_coef=.0005,clip_min_std=.05)
            self.assertFalse(algo.optimizer.state)
            algo.init_storage(8,4,fmt,29)
            before={name: next(getattr(target,name).parameters()).detach().clone() for name in ('encoders','actor','critic')}
            norm_before=deepcopy(norm.state_dict())
            with torch.no_grad():
                for step in range(4):
                    obs=norm(torch.rand(8,6624)); critic=torch.randn(8,667)
                    algo.act(obs,critic)
                    algo.process_env_step(torch.randn(8,1),torch.zeros(8),{'observations':{},'step':{}},obs,critic)
                algo.compute_returns(torch.randn(8,667))
            losses,_=algo.update(0)
            self.assertTrue(all(torch.isfinite(value).all() for value in losses.values()))
            for name,old in before.items(): self.assertFalse(torch.equal(old,next(getattr(target,name).parameters())))
            for key,value in norm_before.items(): torch.testing.assert_close(norm.state_dict()[key],value,rtol=0,atol=0)
            torch.save(algo.state_dict(),Path(tmp)/'ppo.pt')
            restored,restored_norm,_=model()
            resumed=PPO(restored); resumed.load_state_dict(torch.load(Path(tmp)/'ppo.pt',weights_only=True))
            restored_norm.load_state_dict(norm.state_dict()); restored_norm.eval()
            raw=torch.rand(8,6624)
            torch.testing.assert_close(target.act_inference(norm(raw)),restored.act_inference(restored_norm(raw)),rtol=0,atol=0)

    def test_warmup_preserves_actor_encoder_std_and_then_unfreezes_ppo(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,source_norm,raw,path=self.fixture(tmp)
            target,norm,fmt=model()
            initialize_student(target,norm,path,schema(5))
            # A value below clip_min_std catches accidental std clipping during warmup.
            target.std.data.fill_(.02)
            algo=self.warmup_algo(target,fmt)
            frozen={key:value.clone() for key,value in target.state_dict().items() if not key.startswith('critic.')}
            critic_before=deepcopy(target.critic.state_dict())
            norm_before=deepcopy(norm.state_dict())
            for iteration in range(2):
                self.rollout(algo,norm)
                losses,stats=algo.update(iteration)
                self.assertNotIn('surrogate_loss',losses)
                self.assertNotIn('entropy',losses)
                self.assertEqual(stats['critic_warmup_active'],1.)
                for key,value in frozen.items(): torch.testing.assert_close(target.state_dict()[key],value,rtol=0,atol=0)
                torch.testing.assert_close(target.act_inference(norm(raw)),source.act_inference(source_norm(raw)),rtol=0,atol=0)
                self.assertTrue(any(not torch.equal(value,critic_before[key]) for key,value in target.critic.state_dict().items()))
                self.assertFalse(any(parameter in algo.optimizer.state for parameter in target.actor.parameters()))
            self.assertFalse(algo.in_critic_warmup)
            self.assertEqual(algo.learning_rate,1e-5)
            self.assertTrue(all(p.requires_grad for p in target.parameters()))
            self.rollout(algo,norm)
            losses,stats=algo.update(2)
            self.assertIn('surrogate_loss',losses)
            self.assertEqual(stats['critic_warmup_active'],0.)
            for name in ('actor','encoders'):
                self.assertTrue(any(not torch.equal(value,frozen[name+'.'+key])
                    for key,value in getattr(target,name).state_dict().items()))
            for key,value in norm_before.items(): torch.testing.assert_close(norm.state_dict()[key],value,rtol=0,atol=0)

    def test_warmup_resume_restores_progress_and_transitions_once(self):
        target,norm,fmt=model(); norm.eval()
        algo=self.warmup_algo(target,fmt)
        self.rollout(algo,norm); algo.update(0)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'warmup.pt'
            torch.save(algo.state_dict(),checkpoint)
            state=torch.load(checkpoint,weights_only=True)
        restored,restored_norm,_=model(); restored_norm.load_state_dict(norm.state_dict()); restored_norm.eval()
        resumed=self.warmup_algo(restored,fmt,iterations=500)
        resumed.load_state_dict(state)
        self.assertEqual(resumed.critic_warmup_iterations,2)
        self.assertEqual(resumed.critic_warmup_completed,1)
        self.assertTrue(resumed.in_critic_warmup)
        self.assertFalse(restored.std.requires_grad)
        self.assertEqual(resumed.learning_rate,1e-4)
        self.rollout(resumed,restored_norm); resumed.update(1)
        self.assertFalse(resumed.in_critic_warmup)
        self.assertEqual(resumed.learning_rate,1e-5)
        finished=deepcopy(resumed.state_dict())
        another,_,_=model(); after=self.warmup_algo(another,fmt)
        after.load_state_dict(finished)
        self.assertFalse(after.in_critic_warmup)
        self.assertTrue(all(p.requires_grad for p in another.parameters()))
        for name,value in restored.state_dict().items(): torch.testing.assert_close(another.state_dict()[name],value,rtol=0,atol=0)

    def test_old_ppo_checkpoint_skips_warmup_and_restores_learning_rate(self):
        target,_,fmt=model()
        old=PPO(target,learning_rate=3e-5)
        restored,_,_=model(); resumed=self.warmup_algo(restored,fmt)
        resumed.load_state_dict(old.state_dict())
        self.assertFalse(resumed.in_critic_warmup)
        self.assertEqual(resumed.learning_rate,3e-5)

    def test_zero_warmup_starts_normal_ppo_immediately(self):
        target,norm,fmt=model(); norm.eval()
        algo=self.warmup_algo(target,fmt,iterations=0)
        self.assertTrue(all(p.requires_grad for p in target.parameters()))
        self.assertEqual(algo.learning_rate,1e-5)
        self.rollout(algo,norm)
        losses,stats=algo.update(0)
        self.assertIn('surrogate_loss',losses)
        self.assertEqual(stats['critic_warmup_active'],0.)

    def test_warmup_freezes_actor_running_buffers_after_runner_train_mode(self):
        target,norm,fmt=model(); norm.eval()
        target.actor.add_module('normalization',torch.nn.BatchNorm1d(29))
        algo=self.warmup_algo(target,fmt)
        before=deepcopy(target.actor.state_dict())
        target.train()
        self.rollout(algo,norm); algo.update(0)
        for key,value in before.items(): torch.testing.assert_close(target.actor.state_dict()[key],value,rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
