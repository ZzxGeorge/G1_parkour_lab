"""Least-squares AMP discriminator following TienKung-Lab's walk training loop."""

import torch
from torch import nn


def style_reward(score: torch.Tensor) -> torch.Tensor:
    """Unweighted style reward from the scalar discriminator output."""
    return (1.0 - 0.25 * (score - 1.0).square()).clamp_min(0.0)


class AmpDiscriminator(nn.Module):
    """Score consecutive state pairs using a shared, per-frame running normalizer."""

    def __init__(self, frame_dim: int, hidden_sizes=(1024, 512, 256)):
        super().__init__()
        if frame_dim < 1 or not hidden_sizes or min(hidden_sizes) < 1:
            raise ValueError("Expected a positive frame width and positive discriminator hidden widths.")
        self.frame_dim = frame_dim
        layers = []
        width = 2 * frame_dim
        for size in hidden_sizes:
            layers.extend((nn.Linear(width, size), nn.ReLU()))
            width = size
        self.trunk = nn.Sequential(*layers)
        self.amp_linear = nn.Linear(width, 1)

        # Keep long-run moments on device and preserve the initial unit-variance
        # pseudo-sample. Only these small buffers need double precision.
        self.register_buffer("mean", torch.zeros(frame_dim, dtype=torch.float64))
        self.register_buffer("var", torch.ones(frame_dim, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.amp_linear(self.trunk(pair))

    def normalize(self, pair: torch.Tensor) -> torch.Tensor:
        frames = pair.unflatten(-1, (2, self.frame_dim))
        std = (self.var + 1e-4).to(dtype=pair.dtype).sqrt()
        z = (frames - self.mean.to(dtype=pair.dtype)) / std
        return z.clamp(-10.0, 10.0).flatten(-2)

    @torch.no_grad()
    def update_normalizer(self, policy: torch.Tensor, expert: torch.Tensor) -> None:
        """After the optimizer step, merge the two normalized first-frame batches.

        TienKung-Lab e09a70b uses the classification inputs computed before the
        step for both batches. The successor frames do not update the moments.
        """
        for pair in (policy, expert):
            frames = pair.reshape(-1, 2 * self.frame_dim)[:, :self.frame_dim]
            n = frames.shape[0]
            if not n:
                continue
            var, mean = torch.var_mean(frames, dim=0, unbiased=False)
            delta = mean - self.mean
            total = self.count + n
            # Parallel merge of the population moments, with a between-mean term.
            m2 = self.var * self.count + var.double() * n + delta.square() * self.count * n / total
            self.mean.add_(delta * n / total)
            self.var.copy_(m2 / total)
            self.count.copy_(total)

    def losses(self, policy: torch.Tensor, expert: torch.Tensor):
        """Return classification loss, unscaled GP, scores and normalizer inputs."""
        with torch.no_grad():
            policy_pair = self.normalize(policy)
            expert_pair = self.normalize(expert)
        policy_d = self(policy_pair)
        expert_d = self(expert_pair)
        mse = 0.5 * ((policy_d + 1.0).square().mean() + (expert_d - 1.0).square().mean())

        # The gradient penalty in the walk implementation uses the raw expert
        # pair. Keep a separate input so replay and expert storage stay detached.
        raw = expert.detach().clone().requires_grad_(True)
        gradient = torch.autograd.grad(self(raw).sum(), raw, create_graph=True)[0]
        gp = gradient.norm(2, dim=-1).square().mean()
        return mse, gp, policy_d, expert_d, policy_pair, expert_pair
