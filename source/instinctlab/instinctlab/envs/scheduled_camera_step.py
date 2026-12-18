"""Manager-based RL step with explicit camera deadlines.

Preserves Isaac Lab 2.3 manager/recorder/reset ordering. Only selected depth
environments opt in through InstinctRlEnv; other tasks retain upstream step().
"""


def scheduled_camera_step(env, action):
    env.action_manager.process_action(action.to(env.device))
    env.recorder_manager.record_pre_step()
    clock = env._depth_capture_clock
    for _ in range(env.cfg.decimation):
        env._sim_step_counter += 1
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.recorder_manager.record_post_physics_decimation_step()
        due = clock.tick(env.physics_dt)
        if due:
            env.sim.render()
        env.scene.update(dt=env.physics_dt)
        if due:
            env.scene["depth_camera"].capture()
            env._capture_depth_frame()

    env.episode_length_buf += 1
    env.common_step_counter += 1
    env.reset_buf = env.termination_manager.compute()
    env.reset_terminated = env.termination_manager.terminated
    env.reset_time_outs = env.termination_manager.time_outs
    env.reward_buf = env.reward_manager.compute(dt=env.step_dt)
    if len(env.recorder_manager.active_terms) > 0:
        env.obs_buf = env.observation_manager.compute()
        env.recorder_manager.record_post_step()
    ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(ids) > 0:
        env.recorder_manager.record_pre_reset(ids)
        env._reset_idx(ids)
        if env.sim.has_rtx_sensors():
            for _ in range(env.cfg.num_rerenders_on_reset):
                env.sim.render()
        env.recorder_manager.record_post_reset(ids)
    env.command_manager.compute(dt=env.step_dt)
    if "interval" in env.event_manager.available_modes:
        env.event_manager.apply(mode="interval", dt=env.step_dt)
    env.obs_buf = env.observation_manager.compute(update_history=True)
    return env.obs_buf, env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras
