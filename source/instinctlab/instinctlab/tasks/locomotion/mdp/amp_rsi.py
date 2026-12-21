"""Reference state initialization for the flat G1 AMP teacher only."""

import torch
from isaaclab.utils.math import quat_apply, quat_mul


class AmpReferenceReset:
    """Mix expert phases with ordinary resets. Share the discriminator's motion tensors."""

    def __init__(self, probability):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("rsi_probability must be in [0, 1]")
        self.probability = probability
        self.motions = None
        self.total = self.selected = 0
        self.direction_counts = {}

    def apply(self, scene, env_ids, command=None):
        # The vector wrapper probes the environment once before the runner
        # loads motions. The runner then resets again before the first action.
        if self.motions is None or not self.probability or not len(env_ids):
            return
        robot = scene["robot"]
        ids = torch.as_tensor(env_ids, device=scene.env_origins.device, dtype=torch.long)
        self.total += len(ids)
        if self.probability < 1.0:
            ids = ids[torch.rand(len(ids), device=ids.device) < self.probability]
        if not len(ids):
            return

        # The command manager has already reset these environments. Index the
        # full buffer only after the independent RSI coin flip for each reset.
        requested = None if command is None else command[ids].to(self.motions.pairs.device)
        pose, frame, counts = self.motions.sample_reset(len(ids), requested, return_directions=True)
        for name, value in counts.items():
            self.direction_counts[name] = self.direction_counts.get(name, 0) + value
        pose, frame = pose.to(ids.device), frame.to(ids.device)
        lin_b, ang_b, _, q, qd = frame.split((3, 3, 3, 29, 29), dim=-1)
        # reset_base has already drawn a world XY and a pure yaw. Rotate
        # the complete expert state by that yaw, preserving roll and pitch.
        pos = robot.data.root_link_pos_w[ids]
        pos[:, 2] = scene.env_origins[ids, 2] + pose[:, 0]
        quat = quat_mul(robot.data.root_link_quat_w[ids], pose[:, 1:])
        root = torch.cat((pos, quat, quat_apply(quat, lin_b), quat_apply(quat, ang_b)), dim=1)
        # Velocities describe the pelvis origin. Isaac Lab handles the COM offset.
        robot.write_root_link_state_to_sim(root, env_ids=ids)
        robot.write_joint_state_to_sim(q, qd, env_ids=ids)
        self.selected += len(ids)

    def rollout_stats(self):
        # Count reset events, not control steps or the discarded wrapper reset.
        stats = {"AMP/rsi_count": self.selected, "AMP/reset_count": self.total,
                 "AMP/rsi_fraction": self.selected / max(self.total, 1)}
        result = {k: self.motions.pairs.new_tensor(v) for k, v in stats.items()}
        for name in ("backward", "side_left", "side_right"):
            count = self.direction_counts.get(name)
            result[f"AMP/rsi_{name}_count"] = count.float() if count is not None else self.motions.pairs.new_zeros(())
        self.total = self.selected = 0
        self.direction_counts.clear()
        return result
