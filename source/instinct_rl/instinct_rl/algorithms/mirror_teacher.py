"""Climb58-specific bookkeeping. All losses, updates and storage are the original PPO's."""

import torch

from .ppo import PPO


class MirrorTeacherPPO(PPO):
    # Save model_500 after exactly 500 updates, including after resuming a run.
    save_completed_iterations = True

    def __init__(self, *args, **kwargs):
        from instinct_rl.composable_parkour.mirror_terrain import HEIGHT_BINS

        super().__init__(*args, **kwargs)
        # Rows 0..3 start at the true beginning, 4..7 start from an interior RSI.
        self.counts = torch.zeros((8, 8), device=self.device)
        self.heights = torch.zeros((len(HEIGHT_BINS), 3), device=self.device)

    def configure_action_contract(self, env):
        """Use the existing runner binding hook. Actions and PPO losses are unchanged."""
        self.env = env
        raw = getattr(env, "unwrapped", env)
        self.env_cfg = raw.cfg
        ref = raw.scene["motion_reference"]
        self.course = ref.motion_buffers["mirror"].terrain.course

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)
        row = infos["mirror"]
        ids = row["group"] + 4 * (row["start_index"] > 0).long()
        done = dones.bool().view(-1)
        complete = done & row["completed"]
        eligible = done & (row["stage"] == self.course.level)
        error = torch.where(done, row["pelvis_error"], 0.)
        values = torch.stack((torch.ones_like(done), done, complete, complete & row["correct_side"],
                              error, eligible, eligible & complete, eligible & row["strict_completed"]), dim=1)
        self.counts.index_add_(0, ids, values)
        # Only full starts contribute to the height table and the promotion window.
        score = torch.stack((done, complete, error), dim=1)
        self.heights.index_add_(0, row["height_bin"], score * (ids < 4)[:, None])

    def update(self, current_learning_iteration):
        from instinct_rl.composable_parkour.mirror_motion import GROUPS
        from instinct_rl.composable_parkour.mirror_terrain import HEIGHT_BINS

        losses, stats = super().update(current_learning_iteration)
        self.course.update(self.counts[:4, 5:])
        stats["Mirror/stage"] = self.counts.new_tensor(self.course.level)
        stats["Mirror/window_min_episodes"] = self.course.window[:, 0].amin()
        # Count transitions, not resets. A descent is much shorter than an ascent.
        steps = self.counts[:4, 0] + self.counts[4:, 0]
        share = steps / steps.sum().clamp_min(1)
        for i, group in enumerate(GROUPS):
            stats[f"Mirror/{group}/step_share"] = share[i]
            stats[f"Mirror/{group}/last_window_completion"] = self.course.last_rates[i].clone()
            if group.startswith("down_"):
                stats[f"Mirror/{group}/last_window_strict_completion"] = self.course.last_strict_rates[i].clone()
            for name, j in (("full", i), ("rsi", i + 4)):
                _, n, complete, correct, error = self.counts[j, :5]
                stats[f"Mirror/{group}/{name}_episodes"] = n.clone()
                stats[f"Mirror/{group}/{name}_completion"] = complete / n.clamp_min(1)
                if name == "full":
                    stats[f"Mirror/{group}/completed_correct"] = correct / n.clamp_min(1)
                    stats[f"Mirror/{group}/pelvis_error_m"] = error / n.clamp_min(1)
        for band, (n, complete, error) in zip(HEIGHT_BINS, self.heights):
            stats[f"Height/{band}/episodes"] = n.clone()
            stats[f"Height/{band}/completion"] = complete / n.clamp_min(1)
            stats[f"Height/{band}/pelvis_error_m"] = error / n.clamp_min(1)
        self.counts.zero_()
        self.heights.zero_()
        return losses, stats

    def state_dict(self):
        return dict(super().state_dict(), mirror_teacher_version=2, mirror_curriculum=self.course.state_dict(),
                    coordinate_frame=self.env_cfg.coordinate_frame,
                    legacy_link_velocity=self.env_cfg.legacy_link_velocity)

    def load_state_dict(self, state_dict):
        from instinct_rl.composable_parkour.mirror_frames import configure_frame

        # A legacy 448D checkpoint has the same shapes but incompatible pelvis features.
        if state_dict.get("mirror_teacher_version") != 2:
            raise ValueError("Resume requires a Stage 1B.2 terrain mirror teacher checkpoint (version 2).")
        configure_frame(self.env_cfg, state=state_dict)
        super().load_state_dict(state_dict)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        if self.course.enabled:
            old_level = self.course.level
            self.course.load_state_dict(state_dict["mirror_curriculum"])
            if old_level != self.course.level:
                self.env.reset()  # the runner's initial reset happened before checkpoint loading
