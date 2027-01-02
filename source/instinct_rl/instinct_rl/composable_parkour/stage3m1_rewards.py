"""Step35 modulation of the *active* Fusion terms, before the shared rate integration."""

import torch


# Unlisted terms (slip, contacts, action rate, limits, power, yaw, etc.) keep their weights.
# The current Fusion contract has no explicit height target. Never synthesize one.
ALIGN_END = {
    "body_orientation_l2": .7, "flat_orientation_l2": .7,
    "base_height_l2": .5, "pelvis_height": .5,
    "foot_clearance": 0., "foot_clearance_reward": 0., "moving_swing_clearance": 0.,
    "flight_low_speed": 0.,
    "feet_force": .2, "feet_too_near": .2, "feet_stumble": .2, "feet_y_distance": .2,
    "turn_flight": .2, "loaded_foot_spin": .2,
    "joint_deviation_hip": .2, "joint_deviation_arms": .2, "joint_deviation_legs": .2,
    "ankle_action": .2, "hip_roll_action": .2, "hip_yaw_action": .2,
}


def align_tracking(error, heading, beta, narrow_std, broad_std):
    # Heading = yaw(pelvis) - yaw(edge normal). Rotate both yaw-frame error
    # components into the edge frame. Relax only positive normal overspeed.
    x, y = error.unbind(1)
    normal = x * heading.cos() - y * heading.sin()
    distance2 = x.square() + y.square() - .6 * beta * normal.clamp_min(0.).square()
    return .5 * (torch.exp(-distance2 / narrow_std**2) + torch.exp(-distance2 / broad_std**2))


class AlignRates:
    def __init__(self, offset, beta, heading, measured, command, *, aux_contacts=None):
        self.offset, self.beta, self.heading = offset, beta, heading
        self.error = measured[:, :2] - command[:, :2]
        self.aux_contacts = aux_contacts

    def __call__(self, name, params, rate):
        if name == "track_lin_vel_xy_exp":
            track = align_tracking(self.error, self.heading, self.beta, params["narrow_std"], params["broad_std"])
            value = torch.where(self.beta > 0, track, rate[self.offset:])
        elif name == "undesired_contacts" and self.aux_contacts is not None:
            # In ALIGN the two-tick terminal rule replaces the wrist/knee
            # contact penalty. Keep the shoulder, elbow and trunk penalties.
            value = (rate[self.offset:] - self.aux_contacts).clamp_min(0.)
        elif name in ALIGN_END:
            value = rate[self.offset:] * (1. + (ALIGN_END[name] - 1.) * self.beta)
        else:
            return rate
        # Some reward functions return views. Leave the source signals untouched.
        return torch.cat((rate[:self.offset], value))


def step_reward(score, fusion, regularizers, weights, v3, dt):
    """All masks are for the executed action. The next observation may already be FOLLOW."""
    action, limits, power = regularizers
    regular = weights.action_rate * action + weights.limits * limits + weights.power * power
    rate = torch.where(score["walking"], .70 * fusion, v3.tracking_rate * score["tracking"] + regular)
    return (dt * rate + v3.recover_bonus * (score["recover"] & ~score["failed"])
            + v3.failure_penalty * score["failed"])
