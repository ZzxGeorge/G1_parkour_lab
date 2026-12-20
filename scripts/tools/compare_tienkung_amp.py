"""CPU parity check against a trusted local TienKung-Lab checkout (tested at e09a70b).

Run as python -m scripts.tools.compare_tienkung_amp PATH_TO_TIENKUNG_LAB
from this repository. The checkout is read directly, without installing its packages.
"""

import argparse
from collections import defaultdict
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.tests.test_omni_loco_amp import OnPolicyRunner, VectorFixture, config, rollout


class FixedBatch:
    """Inject identical raw state pairs into the two implementations."""

    def __init__(self, *args):
        self.pair = None

    def feed_forward_generator(self, *args):
        yield self.pair.chunk(2, dim=-1)


def load_reference(root):
    def load(path):
        spec = importlib.util.spec_from_file_location("tk_reference", root / "rsl_rl/rsl_rl" / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # Bypass Kit, package imports and randomized storage. Run the upstream
    # discriminator, normalizer and AMPPPO.update implementations unchanged.
    with patch.dict(sys.modules, {
        "git": SimpleNamespace(),
        "rsl_rl.modules": SimpleNamespace(ActorCritic=None),
        "rsl_rl.modules.rnd": SimpleNamespace(RandomNetworkDistillation=None),
        "rsl_rl.storage": SimpleNamespace(ReplayBuffer=FixedBatch, RolloutStorage=SimpleNamespace(Transition=dict)),
        "rsl_rl.utils": SimpleNamespace(string_to_callable=None),
    }):
        return (load("utils/utils.py").Normalizer, load("modules/discriminator.py").Discriminator,
                load("algorithms/amp_ppo.py").AMPPPO)


def compare(root):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    normalizer, discriminator, amp_ppo = load_reference(root)
    cfg = config(steps=4)
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, amp_num_preload_transitions=200000,
                            amp_replay_buffer_size=100000)
    with contextlib.redirect_stdout(io.StringIO()):
        runner = OnPolicyRunner(VectorFixture(32), cfg)
    alg = runner.alg
    ref = discriminator(140, .3, [1024, 512, 256], "cpu", .7)
    ref.trunk.load_state_dict(alg.discriminator.trunk.state_dict())
    ref.amp_linear.load_state_dict(alg.discriminator.amp_linear.state_dict())
    rms = normalizer(70)
    policy = copy.deepcopy(alg.actor_critic)
    upstream = amp_ppo(policy, ref, FixedBatch(), rms, learning_rate=.001, entropy_coef=.005,
                       gamma=.99, schedule="adaptive", desired_kl=.01)
    rollout(runner)
    batch = next(alg.storage.mini_batch_generator(1, 1))
    n = len(batch.obs)
    upstream.storage = SimpleNamespace(
        num_envs=32, num_transitions_per_env=4, clear=lambda: None,
        mini_batch_generator=lambda *args: [(*batch[:9], (None, None), None, None)],
    )
    expert = alg.expert_pairs[:n]
    valid = alg._pairs[alg.eligible]
    actor = valid[torch.arange(n) % len(valid)]
    upstream.amp_storage.pair, upstream.amp_data.pair = actor, expert
    alg.replay.insert(actor)
    for raw in (actor, expert):
        rms.update(raw[:, :70].numpy())
    for name in ("mean", "var", "count"):
        getattr(alg.discriminator, name).copy_(torch.as_tensor(getattr(rms, name), dtype=torch.float64))

    def check(label, a, b):
        a, b = torch.as_tensor(a).detach(), torch.as_tensor(b).detach()
        print(f"{label:24s} max_abs_diff={(a - b).abs().max().item():.9g}")
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    task = torch.linspace(-.045, .045, n)
    mixed, score = ref.predict_amp_reward(*expert.chunk(2, dim=-1), task, rms)
    check("score", score, alg.discriminator(alg.discriminator.normalize(expert)))
    alg.storage.clear()
    with torch.inference_mode():
        for frames, reward in zip(expert.chunk(4), task.chunk(4), strict=True):
            obs, info = runner.env.get_observations()
            pack = info["observations"]
            pack["amp"][:, :70] = frames[:, :70]
            alg.act_with_obs_pack(obs, pack["critic"], pack)
            pack["amp"][:, :70] = frames[:, 70:]
            alg.process_env_step(reward[:, None], torch.zeros(32, dtype=torch.long), info, obs, pack["critic"])
    check("mixed reward", mixed, alg.storage.rewards.flatten())

    result = upstream.update()
    with patch.object(alg.replay, "sample", return_value=actor), patch.object(torch, "randint", return_value=torch.arange(n)):
        losses, _, stats = alg.compute_losses(batch)
    loss = sum(getattr(alg, name + "_coef", 1.) * term for name, term in losses.items())
    alg.gradient_step(loss, defaultdict(float))
    for key, value in (
        ("amp", losses["discriminator_loss"]), ("amp_grad_pen", 10 * losses["discriminator_gradient_penalty"]),
        ("value_function", losses["value_loss"]), ("surrogate", losses["surrogate_loss"]),
        ("entropy", -losses["entropy"]), ("amp_expert_pred", stats["discriminator_reference"]),
        ("amp_policy_pred", stats["discriminator_actor"]),
    ):
        print(f"{key:24s} reference={result[key]:.9g} local={value.item():.9g}")
        torch.testing.assert_close(result[key], value.item(), atol=1e-6, rtol=1e-5)
    for name, a, b in (("D", ref, alg.discriminator), ("PPO", policy, alg.actor_critic)):
        for attr in ("grad", "data"):
            check(f"{name} {attr}", *(torch.cat([getattr(p, attr).flatten() for p in model.parameters()])
                                      for model in (a, b)))
    check("mean", rms.mean, alg.discriminator.mean)
    check("variance", rms.var, alg.discriminator.var)
    check("learning rate", upstream.learning_rate, alg.learning_rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Trusted TienKung-Lab source directory")
    compare(parser.parse_args().root)
