"""Decision-time scene labels and the valid-count Walk BC objective."""

from dataclasses import dataclass

import torch

from .transition_sampling import LOCO


SCENES = ("skill", "stand", "fast_turn", "ordinary")


@dataclass
class WalkBCCfg:
    fast_vx: float = 1.
    turn_vx: float = .4
    turn_wz: float = .35
    skill: float = 1.
    stand: float = 1.
    fast_turn: float = .25
    ordinary: float = .5
    uniform: bool = False

    def weights(self, device):
        return torch.tensor([1. if self.uniform else getattr(self, k) for k in SCENES],
                            device=device, dtype=torch.float32)


def walk_scene(command, group, cfg):
    vx, vy, wz = command.unbind(1)
    stand = (vx == 0) & (vy == 0) & (wz == 0)
    fast = (vx >= cfg.fast_vx) | ((vx >= cfg.turn_vx) & (wz.abs() >= cfg.turn_wz))
    return torch.where(group != LOCO, 0, torch.where(stand, 1, torch.where(fast, 2, 3)))


def walk_loss(error, valid, scene, weights):
    # Weaken supervision without renormalizing by the sum of its coefficients.
    return (error * valid * weights[scene]).sum() / valid.sum().clamp_min(1.)
