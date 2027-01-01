"""Step35 rollout accounting and checkpoint contract. PPO itself stays unchanged."""

from .ppo import PPO


class Step35TeacherPPO(PPO):
    save_completed_iterations = True

    def configure_action_contract(self, env):
        from instinct_rl.composable_parkour.step35_metrics import Step35Stats

        self.env = env
        raw = getattr(env, "unwrapped", env)
        self.env_cfg = raw.cfg
        self.buffer = raw.scene["motion_reference"].motion_buffers["mirror"]
        self.course = self.buffer.terrain.course
        self.scores = Step35Stats(self.device)

    def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
        super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)
        row = infos["step35"]
        self.scores.record(row, dones, self.course.level)
        self.buffer.rsi.record(row, dones)

    def update(self, current_learning_iteration):
        losses, stats = super().update(current_learning_iteration)
        stats.update(self.scores.update(self.course))
        stats.update(self.buffer.rsi.update())
        return losses, stats

    def transition_metrics(self):
        return self.scores.details()

    def state_dict(self):
        from instinct_rl.composable_parkour.step35_motion import WINDOWS, reference_config

        return dict(super().state_dict(), step35_version=1, step35_windows=WINDOWS,
                    step35_config=reference_config(self.buffer.cfg), step35_slots=self.buffer.cfg.settings.sizes,
                    step35_curriculum=self.course.state_dict(), step35_rsi=self.buffer.rsi.state_dict(),
                    coordinate_frame=self.env_cfg.coordinate_frame, legacy_link_velocity=self.env_cfg.legacy_link_velocity)

    def load_state_dict(self, state_dict):
        from instinct_rl.composable_parkour.step35_motion import WINDOWS

        # The CLI resolves saved settings before gym.make. Do not mutate live slot or bin layouts here.
        if state_dict.get("step35_version") != 1 or state_dict.get("step35_windows") != WINDOWS:
            raise ValueError("Resume requires a matching Stage 1B.3 Step35 teacher checkpoint.")
        if self.env_cfg.coordinate_frame != state_dict["coordinate_frame"]:
            raise ValueError("Step35 checkpoint pelvis frame differs from the active observation frame.")
        super().load_state_dict(state_dict)
        self.learning_rate = self.optimizer.param_groups[0]["lr"]
        if self.course.enabled:
            self.course.load_state_dict(state_dict["step35_curriculum"])
            self.buffer.rsi.load_state_dict(state_dict["step35_rsi"])
            self.env.reset()  # Resample with the restored course and RSI distribution.
