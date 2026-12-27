"""UP-only limb tracking in the physical entry edge frame for Stage 3 V3.1."""

from typing import NamedTuple

import torch

from .erem import tracking_terms
from .v3_reference import V3Reference


class V31Sample(NamedTuple):
    valid: torch.Tensor
    trusted: torch.Tensor
    score: torch.Tensor
    errors: torch.Tensor
    edge_errors: torch.Tensor  # x/z RMS in metres, wrists / right knee / ankles


class V31Reference(V3Reference):
    def bc_diagnostics(self, index, root, joints, delta_h):
        """Return the original 3D trust mask and its two distances before the action."""
        _, valid, trusted, _, root_sq, joint_mse = self._compare(index, root, joints, delta_h)
        return trusted, root_sq.masked_fill(~valid, 0.).sqrt(), joint_mse.masked_fill(~valid, 0.).sqrt()

    def evaluate(self, index, s, joints, delta_h):
        valid, trusted, diff, q_error, source = self._residuals(index, s, joints, delta_h)
        # Link error in the edge frame = pelvis-relative error + pelvis error.
        # Their height corrections sum to (alpha_link - 1) * delta_h. The
        # edge's lateral axis does not constrain where along it the robot climbs.
        root_xz = diff[:, None, :3:2]
        # live_features orders each bilateral pair left, right.
        ankle = diff[:, 7:13].unflatten(1, (2, 3))[:, :, ::2]
        wrist = diff[:, 19:25].unflatten(1, (2, 3))[:, :, ::2]
        right = diff[:, None, 28:31:2]
        edge_mse = torch.stack(tuple((limb + root_xz).square().mean((1, 2))
                                     for limb in (ankle, wrist, right)), 1)
        errors, score = tracking_terms(
            diff, q_error, source, self.down, self.cfg, self.weights,
            edge_mse=edge_mse if self.cfg.up_edge_tracking_enabled else None,
            edge_alpha=self.cfg.up_edge_tracking_alpha,
        )
        edge_errors = edge_mse.roll(-1, dims=1).sqrt()
        return V31Sample(valid, trusted, score.masked_fill(~valid, 0.), errors.sqrt(), edge_errors)
