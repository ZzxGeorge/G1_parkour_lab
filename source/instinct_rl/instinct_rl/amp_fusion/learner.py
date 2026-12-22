"""Online four-frame history, detached replay, and independent Fusion LSGAN."""

import math

import torch
from torch import nn


STEP_DT = 0.02
STATE_DIM = 35
FRAME_DIM = 58
WINDOW_DIM = 4 * FRAME_DIM


class WindowHistory:
    """Keep the two preceding decision frames. A step supplies the last pair.

    A repeated observation read never advances this history. The reset generation
    also catches explicit resets performed between two decisions without a done.
    """

    def __init__(self, num_envs, device):
        self.previous = torch.zeros(num_envs, 2, STATE_DIM, device=device)
        self.depth = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.generation = torch.full_like(self.depth, -1)

    def reset(self, ids=slice(None)):
        self.depth[ids] = 0
        self.generation[ids] = -1
        self.previous[ids] = 0

    @torch.no_grad()
    def step(self, current, following, ended, before, after):
        self.depth.masked_fill_(self.generation != before, 0)
        self.generation.copy_(after)
        usable = ~(ended | (before != after))
        usable &= torch.isfinite(current).all(1) & torch.isfinite(following).all(1)
        valid = usable & (self.depth >= 2)
        frames = torch.cat((self.previous, current[:, None], following[:, None]), dim=1)
        self.previous.copy_(frames[:, 1:3])
        self.depth.copy_(torch.where(usable, (self.depth + 1).clamp_max(2), 0))
        return frames.masked_fill_(~valid[:, None, None], 0), valid


class WindowReplay:
    """Ring buffer of unnormalized, unbatched-in-time 232-dimensional windows."""

    def __init__(self, capacity, device):
        self.data = torch.empty(capacity, WINDOW_DIM, device=device)
        self.size = self.cursor = 0

    @torch.no_grad()
    def insert(self, features):
        capacity = len(self.data)
        features = features[-capacity:]
        n = len(features)
        first = min(n, capacity - self.cursor)
        self.data[self.cursor:self.cursor + first].copy_(features[:first])
        self.data[:n - first].copy_(features[first:])
        self.cursor = (self.cursor + n) % capacity
        self.size = min(self.size + n, capacity)

    def sample(self, count):
        return self.data[torch.randint(self.size, (count,), device=self.data.device)]


def mix_rewards(task, score, valid, *, task_weight, style_scale):
    """Task reward already includes dt. No broadcasting across environments."""
    n = len(valid)
    task = task.reshape(n, 1)
    raw = (1.0 - 0.25 * (score.reshape(n, 1) - 1.0).square()).clamp_min(0.0)
    raw = torch.where(valid.reshape(n, 1), raw, 0.0)
    style = (1.0 - task_weight) * STEP_DT * style_scale * raw
    return task_weight * task + style, raw, style


class FusionDiscriminator(nn.Module):
    """One RMS per 58-D feature shared by the four time positions."""

    def __init__(self, hidden_dims):
        super().__init__()
        layers = []
        width = WINDOW_DIM
        for dim in hidden_dims:
            layers.extend((nn.Linear(width, dim), nn.ReLU()))
            width = dim
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))
        self.register_buffer("mean", torch.zeros(FRAME_DIM))
        self.register_buffer("variance", torch.ones(FRAME_DIM))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update_rms(self, expert, policy):
        if expert.shape != policy.shape or not len(expert):
            raise ValueError("Fusion RMS requires equal nonempty raw batches.")
        frames = torch.cat((expert, policy)).reshape(-1, FRAME_DIM)
        variance, mean = torch.var_mean(frames, dim=0, unbiased=False)
        # Parallel variance merge. Integer count avoids lost increments in long runs.
        self.count.add_(len(frames))
        w = len(frames) / self.count.float()
        delta = mean - self.mean
        self.mean.add_(w * delta)
        self.variance.lerp_(variance, w).add_(w * (1 - w) * delta.square())

    def normalize(self, features):
        x = features.view(-1, 4, FRAME_DIM)
        return ((x - self.mean) * torch.rsqrt(self.variance + 1e-5)).clamp(-10, 10).flatten(1)

    def forward(self, raw):
        return self.net(self.normalize(raw))

    def losses(self, expert, policy):
        # Make a leaf in normalized coordinates. GP uses exactly the classifier
        # input, and cannot backpropagate through policy, RMS or expert storage.
        x = self.normalize(expert.detach()).clone().requires_grad_(True)
        positive = self.net(x)
        negative = self(policy.detach())
        grad = torch.autograd.grad(positive.sum(), x, create_graph=True)[0]
        gp = grad.square().sum(1).mean()
        mse = 0.5 * ((positive - 1).square().mean() + (negative + 1).square().mean())
        return mse, gp, positive.detach().mean(), negative.detach().mean()


class MotionPrior:
    """Update only between rollouts. The first collection has no style score."""

    def __init__(self, library, device, *, disc_hidden_dims, disc_learning_rate, disc_updates,
                 disc_batch_size, disc_gp, disc_grad_clip, replay_capacity):
        if any(type(n) is not int or n < 1 for n in (disc_updates, disc_batch_size, replay_capacity, *disc_hidden_dims)):
            raise ValueError("Expected positive Fusion discriminator sizes and update count.")
        if (not all(math.isfinite(v) for v in (disc_learning_rate, disc_grad_clip, disc_gp))
                or min(disc_learning_rate, disc_grad_clip) <= 0 or disc_gp < 0):
            raise ValueError("Invalid Fusion optimizer settings.")
        self.library = library
        self.model = FusionDiscriminator(disc_hidden_dims).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=disc_learning_rate)
        self.replay = WindowReplay(replay_capacity, device)
        self.updates = disc_updates
        self.batch = disc_batch_size
        self.gp = disc_gp
        self.clip = disc_grad_clip
        self.ready = False

    @torch.inference_mode(False)
    @torch.enable_grad()
    def update(self):
        if not self.replay.size:
            return {}, {}
        # One balanced draw per rollout, split into disjoint minibatches. The
        # raw frames enter RMS exactly once, including the initialization batch.
        count = self.updates * self.batch
        expert = self.library.sample_expert(count).detach().clone()
        policy = self.replay.sample(count).detach().clone()
        self.model.update_rms(expert, policy)
        metrics = []
        for real, fake in zip(expert.split(self.batch), policy.split(self.batch), strict=True):
            mse, penalty, pos, neg = self.model.losses(real, fake)
            total = mse + self.gp * penalty
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.optimizer.step()
            metrics.append(torch.stack((mse.detach(), penalty.detach(), total.detach(), pos, neg, norm)))
        mse, penalty, total, pos, neg, norm = torch.stack(metrics).mean(0)
        self.ready = True
        return ({"fusion_lsgan": mse, "fusion_gp": penalty, "fusion_disc_total": total},
                {"Fusion/D_expert": pos, "Fusion/D_policy": neg, "Fusion/D_grad_norm": norm})
