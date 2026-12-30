"""Stage 5A.1 diagnostics on one PPO minibatch, before the optimizer's backward pass."""

import torch


def gradient_metrics(actor_critic, surrogate_loss, weighted_keep_loss):
    """Compare the clipped policy objective and the full weighted Keep objective."""
    actor = tuple(actor_critic.actor.parameters())
    params = actor + tuple(actor_critic.encoders.parameters())
    # Two traversals for both modules. Leave .grad and the graph for PPO's actual update intact.
    ppo = torch.autograd.grad(surrogate_loss, params, retain_graph=True)
    keep = torch.autograd.grad(weighted_keep_loss, params, retain_graph=True)
    metrics = {}
    for name, group in (("actor", slice(len(actor))), ("cnn", slice(len(actor), None))):
        p = torch.cat([g.flatten() for g in ppo[group]])
        k = torch.cat([g.flatten() for g in keep[group]])
        pn, kn = p.norm(), k.norm()
        prefix = f"Gradient/{name}/"
        metrics[prefix + "ppo_norm"] = pn
        metrics[prefix + "keep_norm"] = kn
        metrics[prefix + "ratio"] = kn / (pn + 1.e-8)
        metrics[prefix + "cosine"] = k.dot(p) / (kn * pn + 1.e-8)
    return metrics
