"""Warmup-only UP REF trajectories, committed at the first physical recovery."""

import torch

from .height_stage2 import STUDENT_DIM


class SuccessfulMotionReplay:
    """Store raw student observations and deterministic Stage 2 labels on the training device."""

    def __init__(self, capacity, up_ids, max_steps, *, frozen=False):
        self.up_ids = up_ids
        self.max_steps = int(max_steps)
        self.data = torch.empty(capacity, STUDENT_DIM + 29, device=up_ids.device)
        self.ticks = torch.empty(capacity, dtype=torch.long, device=up_ids.device)
        self.size = self.cursor = self.successful_episodes = 0
        self._order = None
        if frozen:
            self.freeze()  # Post-warmup runs never need per-environment trajectory storage.
        else:
            self._start_collection()

    def _start_collection(self):
        self.frozen = False
        # Only UP replicas need scratch space. Tick indices keep asynchronous
        # trajectories separate even when CORE spans several PPO rollouts.
        shape = len(self.up_ids), self.max_steps
        self._pending = self.data.new_empty((*shape, self.data.shape[1]))
        self._valid = self.up_ids.new_zeros(shape, dtype=torch.bool)

    @torch.no_grad()
    def append(self, ids, obs, labels, ticks):
        if self.frozen or not len(ids):
            return
        # Both ids and the fixed UP partition come from nonzero() on 1-D masks.
        rows = torch.searchsorted(self.up_ids, ids)
        self._valid[rows] &= ticks[:, None] != 0  # explicit reset before a new CORE
        self._pending[rows, ticks, :STUDENT_DIM] = obs
        self._pending[rows, ticks, STUDENT_DIM:] = labels
        self._valid[rows, ticks] = True

    @torch.no_grad()
    def finish(self, recovered, ended):
        """Commit valid ticks on recovery, discard failures and ignore post-command outcomes."""
        if self.frozen:
            return
        success = recovered.reshape(-1)[self.up_ids].bool()
        rows, ticks = (self._valid & success[:, None]).nonzero(as_tuple=True)
        closed = success | ended.reshape(-1)[self.up_ids].bool()
        self._valid.logical_and_(~closed[:, None])
        if not len(rows):
            return
        self.successful_episodes += len(torch.unique_consecutive(rows))
        capacity = len(self.data)
        if len(rows) > capacity:
            # A simultaneous batch may exceed a small pool. Keep time quantiles
            # across all those successes rather than clipping to the last frames.
            positions = (torch.arange(capacity, device=rows.device) + .5) * (len(rows) / capacity)
            take = ticks.argsort()[positions.long()]
            rows, ticks = rows[take], ticks[take]
        slots = (self.cursor + torch.arange(len(rows), device=rows.device)) % capacity
        self.data[slots] = self._pending[rows, ticks]
        self.ticks[slots] = ticks
        self.size = min(self.size + len(rows), capacity)
        self.cursor = (self.cursor + len(rows)) % capacity
        self._order = None

    def freeze(self):
        self.frozen = True
        self._pending = self._valid = None

    def sample(self, batch_size):
        # Sort once after warmup. Each draw covers the full empirical clock
        # distribution, including short trajectories that recovered early.
        if self._order is None:
            self._order = self.ticks[:self.size].argsort()
        strata = torch.arange(batch_size, device=self.data.device)
        rank = (strata + torch.rand(batch_size, device=self.data.device)) * (self.size / batch_size)
        idx = self._order[rank.long().clamp_max_(self.size - 1)]
        batch = self.data.index_select(0, idx)
        return batch[:, :STUDENT_DIM], batch[:, STUDENT_DIM:], self.ticks[idx]

    def metrics(self):
        result = {"V31/replay/buffer_size": self.size, "V31/replay/successful_episodes": self.successful_episodes}
        if self.size:
            # Same reference-time bins as online BC at 50 Hz.
            t = self.ticks[:self.size]
            phase = (t < 25, (t >= 25) & (t < 75), t >= 75)
            for name, mask in zip(("early", "middle", "late"), phase):
                result["V31/replay/reference_phase_distribution/" + name] = mask.float().mean()
        return result

    def state_dict(self):
        # A new simulator cannot resume partially collected physical episodes.
        return dict(data=self.data[:self.size].clone(), ticks=self.ticks[:self.size].clone(),
                    cursor=self.cursor, successful_episodes=self.successful_episodes, frozen=self.frozen)

    def load_state_dict(self, state):
        self.size, self.cursor = len(state["ticks"]), state["cursor"]
        self.successful_episodes = state["successful_episodes"]
        self.data[:self.size].copy_(state["data"])
        self.ticks[:self.size].copy_(state["ticks"])
        self._order = None
        if state["frozen"]:
            self.freeze()
        elif self.frozen:
            self._start_collection()
        else:
            self._valid.zero_()
