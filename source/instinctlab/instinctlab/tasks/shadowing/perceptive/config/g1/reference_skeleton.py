"""Viewport-only NPZ reference overlay; no USD geometry or camera observations."""

from types import SimpleNamespace

import numpy as np
import torch

from . import masked_transition_utils as task


CHAINS = (
    ("pelvis", "torso_link"),
    ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link"),
    ("torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link"),
    ("torso_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
)
BODY_NAMES = tuple(dict.fromkeys(name for chain in CHAINS for name in chain))
EDGES = tuple((BODY_NAMES.index(a), BODY_NAMES.index(b))
              for chain in CHAINS for a, b in zip(chain, chain[1:]))


def sample_skeleton(env, positions, env_ids):
    """Use the reward clock/interpolator and the same obstacle-relative transform."""
    time = task.reference_time(env)[env_ids]
    proxy = SimpleNamespace(_motion=env._motion, _motion_tensors={"body_pos": positions})
    sampled = task.interpolate_motion(proxy, time)["body_pos"]
    box = env.scene["vault_box"].data
    center = box.root_pos_w[env_ids]
    old_quat = center.new_tensor(env._motion.box_quat).expand(len(center), -1)
    delta = task.quat_mul(box.root_quat_w[env_ids], task.conjugate(old_quat))
    return center[:, None] + task.quat_rotate(
        delta[:, None], sampled - center.new_tensor(env._motion.box_pos))


class ReferenceSkeleton:
    def __init__(self, env):
        # Import/enable only in interactive Play, never in headless training.
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.util.debug_draw")
        from isaacsim.util.debug_draw import _debug_draw

        self.draw = _debug_draw.acquire_debug_draw_interface()
        self.positions = torch.as_tensor(
            np.stack([env._motion.body_pos[name] for name in BODY_NAMES], axis=1),
            dtype=torch.float32, device=env.device)
        print("[Reference skeleton] orange=climb reference; blue=start/end reference outside climb. "
              "Box-aligned NPZ clock; viewport only.")

    def update(self, env):
        ids = (task.group_ids(env) == 1).nonzero(as_tuple=False).flatten()
        ids = ids[:max(0, int(env.cfg.reference_skeleton_max_envs))]
        self.clear()
        if ids.numel() == 0:
            return
        points = sample_skeleton(env, self.positions, ids).detach().cpu().tolist()
        active = task.climb_mask(env)[ids].cpu().tolist()
        starts, ends, colors, joints, joint_colors = [], [], [], [], []
        for skeleton, climb in zip(points, active):
            color = (1.0, 0.45, 0.05, 1.0) if climb else (0.1, 0.65, 1.0, 0.65)
            starts.extend(tuple(skeleton[a]) for a, _ in EDGES)
            ends.extend(tuple(skeleton[b]) for _, b in EDGES)
            colors.extend([color] * len(EDGES))
            joints.extend(tuple(point) for point in skeleton)
            joint_colors.extend([color] * len(skeleton))
        self.draw.draw_lines(starts, ends, colors, [3.0] * len(starts))
        self.draw.draw_points(joints, joint_colors, [6.0] * len(joints))

    def clear(self):
        self.draw.clear_lines()
        self.draw.clear_points()

    def close(self):
        self.clear()
