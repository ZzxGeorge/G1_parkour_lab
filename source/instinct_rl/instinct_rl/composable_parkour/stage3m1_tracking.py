"""Step35 tracking in the selected edge frame. No Climb58 crossing-band rules."""

import torch

from .erem import tracking_terms
from .erem_match import features
from .geometry import SIDES


class StepTracking:
    def __init__(self, links, cfg, device, alpha):
        self.bodies = [links.index(f"{side}_{part}_link")
                       for part in ("ankle_roll", "wrist_yaw", "knee") for side in SIDES]
        self.cfg, self.alpha = cfg, alpha
        self.weights = torch.tensor(cfg.track_weights, device=device)

    def score(self, ref, basis, root, velocity, gravity, feet, wrists, knees, joints):
        """Use the same seven C.2 scales and weights for both Step35 directions."""
        # The common translated origin cancels. Project world residuals once.
        dr = torch.bmm((root - ref["base_pos_w"])[:, None], basis).squeeze(1)
        dv = torch.bmm((velocity - ref["base_lin_vel_w"])[:, None], basis).squeeze(1)
        w, x, y, z = ref["base_quat_w"].unbind(1)
        dg = gravity - torch.stack((2*(w*y - x*z), -2*(w*x + y*z), 2*(x*x + y*y) - 1), 1)
        dl = torch.bmm(torch.cat((feet, wrists, knees), 1) - ref["link_pos_w"][:, self.bodies], basis)
        relative = dl - dr[:, None]
        diff = features(dr, dv, dg, relative, torch.zeros_like(feet))
        # Keep wrist and knee errors strictly pelvis-relative. The last two
        # columns match the normal terms exactly, so only the ankles are mixed.
        edge = torch.stack((dl[:, :2, ::2].square().mean((1, 2)),
                            diff[:, 19:25].square().mean(1), diff[:, 25:31].square().mean(1)), 1)
        # The 'down' argument enables Climb58-specific frame weighting AND
        # disables edge mixing. Neither exception applies to Step35 DOWN.
        climb_down = torch.zeros(len(root), dtype=torch.bool, device=root.device)
        _, score = tracking_terms(diff, joints - ref["joint_pos"], dr[:, 0]*0., climb_down,
                                  self.cfg, self.weights, edge_mse=edge, edge_alpha=self.alpha)
        return score
