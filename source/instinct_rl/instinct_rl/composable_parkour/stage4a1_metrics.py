"""Stage 4A.1 diagnostics only. The DAgger objective uses every label equally."""

import torch

from .transition_metrics import TransitionMetrics
from .transition_sampling import DOWN, NATURAL, UP
from .v32_walk import WalkBCCfg


class Stage4A1Metrics(TransitionMetrics):
    """Reuse the C.2 natural-attempt windows and their checkpoint state at fixed Level 2."""

    def __init__(self, device, walk_cfg=None, window=256):
        # Defer these imports until after the training algorithms have been registered.
        from instinct_rl.algorithms.composable_depth_stage5a_ppo import keep_segments
        from instinct_rl.algorithms.composable_depth_stage5a1_ppo import PHASES

        super().__init__("cpu", window=window, fixed=(2, 2))
        self.classify = keep_segments
        self.names = PHASES
        self.walk_cfg = walk_cfg or WalkBCCfg()
        self.phase_totals = torch.zeros(len(PHASES), 2, device=device)

    @torch.no_grad()
    def record(self, row, done, command, mse):
        # The action producing recovery still belongs to CORE. Only the next action sees FOLLOW.
        group, phase = row["group"], row["phase"]
        context = torch.stack((group, phase == 2, phase == 3, torch.zeros_like(group)), 1)
        ids = self.classify(command, context, self.walk_cfg, split_follow=True)
        self.phase_totals.index_add_(0, ids, torch.stack((torch.ones_like(mse), mse), 1))

        # Only ended crossing attempts receive a direction code. Transfer in temporal order
        # once at the rollout boundary, without nonzero() or a device sync per control tick.
        direction = group * (done.reshape(-1).bool() & row["requires_cross"])
        self._steps.append(torch.stack((
            direction, row["source"] == NATURAL, row["recovered"], row["success"],
            row["timeout"] | row["core_timeout"], row["core_timeout"],
        ), 1).to(torch.uint8))

    @torch.no_grad()
    def summary(self):
        counts, sums = self.phase_totals.clone().unbind(1)
        self.phase_totals.zero_()
        fractions = counts / counts.sum().clamp_min(1)
        errors = sums / counts.clamp_min(1)
        out = {}
        for i, name in enumerate(self.names):
            prefix = f"Distill/phase/{name}/"
            out[prefix + "samples"] = counts[i]
            out[prefix + "fraction"] = fractions[i]
            out[prefix + "mse"] = errors[i]

        if self._steps:
            rows = torch.cat(self._steps).cpu()
            self._steps.clear()
        else:
            rows = torch.empty(0, 6, dtype=torch.uint8)
        for i, (group, name) in enumerate(((UP, "up"), (DOWN, "down"))):
            prefix = f"Distill/{name}/"
            attempts = rows[rows[:, 0] == group]
            self._advance(i, attempts[attempts[:, 1].bool(), 3])
            # As in 4A, these rates include all required crossings, even failed starts.
            rates = attempts[:, 2:].sum(0) / max(1, len(attempts))
            for key, rate in zip(("recovery", "success", "timeout", "core_timeout"), rates, strict=True):
                out[prefix + key + "_rate"] = rate
            out[prefix + "window_attempts"] = torch.tensor(float(self.attempts[i]))
            out[prefix + "windows"] = torch.tensor(float(self.windows[i]))
            out[prefix + "last_window_success"] = torch.tensor(self.last_rates[i])
        return out

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.phase_totals.zero_()
