"""Check OmniLoco Gym registrations and effective configs without building a scene."""

import argparse
import math
import os
import sys
from importlib import import_module
from pathlib import Path
from unittest import TestCase


BASE = "Instinct-Unified-OmniLoco-G1"
AMP = "Instinct-Unified-OmniLoco-AMP-G1"

# Locked reference for the training and Play defaults. The three gait clock
# terms in TienKung's LiteRewardCfg are deliberately absent.
AMP_REWARD_WEIGHTS = {
    "track_lin_vel_xy_exp": 1.0, "track_ang_vel_z_exp": 1.0,
    "lin_vel_z_l2": -1.0, "ang_vel_xy_l2": -0.05, "energy": -1e-3,
    "dof_acc_l2": -2.5e-7, "action_rate_l2": -0.01, "undesired_contacts": -1.0,
    "body_orientation_l2": -2.0, "flat_orientation_l2": -1.0, "termination_penalty": -200.0,
    "feet_slide": -0.25, "feet_force": -0.003, "feet_too_near": -2.0,
    "feet_stumble": -2.0, "dof_pos_limits": -2.0,
    "joint_deviation_hip": -0.15, "joint_deviation_arms": -0.10, "joint_deviation_legs": -0.05,
    "ankle_torque": -0.0001, "ankle_action": -0.001, "hip_roll_action": -0.30, "hip_yaw_action": -0.20,
    "feet_y_distance": -2.0, "foot_clearance_reward": 0.5,
}


def check_configs():
    # An Isaac extension may have preloaded modules during AppLauncher startup.
    original_modules = {
        f"instinctlab.tasks.locomotion.config.g1.{name}"
        for name in ("flat_env_cfg", "omni_loco_env_cfg", "agents.omni_loco_ppo_cfg")
    }
    preloaded = original_modules.intersection(sys.modules)

    import gymnasium as gym
    import torch
    from isaaclab.envs import mdp
    from isaaclab.managers import ObservationTermCfg, RewardTermCfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from instinct_rl.amp_features import validate_front_scan

    import instinctlab.tasks  # noqa: F401
    from instinctlab.tasks.locomotion.config.g1 import omni_loco_amp_env_cfg as independent
    from instinctlab.tasks.locomotion.mdp.amp_commands import AmpVelocityCommand, AmpVelocityCommandCfg
    from instinctlab.tasks.locomotion.mdp.rewards import foot_clearance_reward

    check = TestCase()

    def terms(group):
        return tuple(name for name, value in vars(group).items() if isinstance(value, ObservationTermCfg))

    def check_commands(commands, amp):
        check.assertEqual(tuple(commands.to_dict()), ("base_velocity",))
        cmd = commands.base_velocity
        check.assertIs(type(cmd), AmpVelocityCommandCfg if amp else mdp.UniformVelocityCommandCfg)
        check.assertIs(cmd.class_type, AmpVelocityCommand if amp else mdp.UniformVelocityCommand)
        check.assertIsInstance(cmd, mdp.UniformVelocityCommandCfg)
        check.assertEqual(cmd.asset_name, "robot")
        check.assertEqual((cmd.heading_control_stiffness, cmd.debug_vis), (0.5, True))
        check.assertEqual((cmd.rel_standing_envs, cmd.rel_heading_envs, cmd.heading_command), (0.15, 0.0, False))
        # CmdV4 expanded its envelope at 9994545. The original PPO stayed unchanged.
        check.assertEqual(cmd.ranges.lin_vel_x, (-0.7, 1.5) if amp else (-0.5, 1.0))
        check.assertEqual(cmd.ranges.lin_vel_y, (-0.7, 0.7) if amp else (-0.5, 0.5))
        check.assertEqual(cmd.ranges.ang_vel_z, (-1.57, 1.57) if amp else (-1.5, 1.5))
        check.assertEqual(cmd.ranges.heading, None if amp else (-math.pi, math.pi))
        check.assertEqual(cmd.resampling_time_range, (5.0, 10.0) if amp else (10.0, 10.0))
        if amp:
            check.assertEqual(cmd.final_resampling_time_range, (2.0, 5.0))
            check.assertEqual(cmd.curriculum_steps, 20500 * 24)
            check.assertEqual(cmd.group_probabilities, (0.15, 0.20, 0.15, 0.10, 0.20, 0.10, 0.05, 0.05))

    def check_scan(scan, front_only):
        check.assertEqual(scan.prim_path, "{ENV_REGEX_NS}/Robot/torso_link")
        check.assertEqual(scan.ray_alignment, "yaw")
        check.assertEqual(scan.offset.pos, (0.75 if front_only else 0.0, 0.0, 20.0))
        pattern = scan.pattern_cfg
        check.assertEqual(pattern.size, (1.5 if front_only else 3.0, 1.6))
        check.assertEqual((pattern.resolution, pattern.ordering), (0.1, "xy"))
        # Use the configured Isaac Lab generator. With xy ordering x varies fastest.
        starts, directions = pattern.func(pattern, "cpu")
        x = torch.arange(0 if front_only else -15, 16, dtype=starts.dtype, device="cpu") / 10
        y = torch.arange(-8, 9, dtype=starts.dtype, device="cpu") / 10
        xy = torch.stack((x.repeat(len(y)), y.repeat_interleave(len(x))), dim=1)
        shifted = starts + starts.new_tensor(scan.offset.pos)
        if front_only:
            validate_front_scan(shifted)
        torch.testing.assert_close(shifted[:, :2], xy, atol=1e-6, rtol=0)
        torch.testing.assert_close(shifted[:, 2], starts.new_full((len(xy),), 20.0))
        torch.testing.assert_close(directions, directions.new_tensor([0, 0, -1]).expand_as(starts))
        return shifted

    def load(task, play=False):
        task_id = task + ("-Play-v0" if play else "-v0")
        env = load_cfg_from_registry(task_id, "env_cfg_entry_point")
        agent = load_cfg_from_registry(task_id, "instinct_rl_cfg_entry_point")
        env.validate()
        agent.validate()
        check_commands(env.commands, task == AMP)
        entry = gym.spec(task_id).entry_point
        if isinstance(entry, str):
            module, name = entry.split(":")
            entry = getattr(import_module(module), name)
        if task == AMP:
            check.assertIs(entry, independent.G1OmniLocoAmpEnv)
            check.assertEqual(env.rsi_probability, 0.0 if play else 0.5)
            check.assertIs(type(env), independent.G1OmniLocoAmpPlayEnvCfg if play else independent.G1OmniLocoAmpEnvCfg)
            check.assertIs(type(env.rewards), independent.G1OmniLocoAmpRewardsCfg)
            weights = {k: v.weight for k, v in vars(env.rewards).items() if isinstance(v, RewardTermCfg)}
            check.assertEqual(weights, AMP_REWARD_WEIGHTS)
            check.assertEqual(env.rewards.feet_too_near.params["threshold"], 0.16)
            width = env.rewards.feet_y_distance.params
            check.assertEqual(tuple(width[k] for k in ("minimum", "maximum", "lateral_threshold", "yaw_threshold")),
                              (0.15, 0.25, 0.1, 0.35))
            check.assertEqual(env.rewards.joint_deviation_legs.params["pose_scale"], 0.42)
            check.assertEqual(env.rewards.body_orientation_l2.params["asset_cfg"].body_names, "torso_link")
            term = env.rewards.foot_clearance_reward
            check.assertIs(term.func, foot_clearance_reward)
            check.assertEqual(term.weight, 0.5)
            check.assertTrue(env.scene.contact_forces.track_air_time)
            check.assertEqual(term.params["command_name"], "base_velocity")
            check.assertEqual(tuple(term.params[k] for k in ("target_height", "std", "tanh_mult")), (0.08, 0.05, 2.0))
            for key, entity in (("asset_cfg", "robot"), ("sensor_cfg", "contact_forces")):
                feet = term.params[key]
                check.assertEqual(feet.name, entity)
                check.assertTrue(feet.preserve_order)
                check.assertEqual(tuple(feet.body_names), ("left_ankle_roll_link", "right_ankle_roll_link"))
            # The two routes share Isaac Lab and robot assets, never the original environment classes.
            configs = (
                env, env.scene, env.actions, env.commands, env.observations, env.observations.policy,
                env.observations.critic, env.rewards, env.events, env.terminations, env.curriculum, agent,
            )
            for cls in (entry, *map(type, configs)):
                for base in cls.__mro__:
                    check.assertNotIn(base.__module__, original_modules, cls.__name__)
        else:
            from instinctlab.tasks.locomotion.config.g1 import omni_loco_env_cfg as original

            check.assertFalse(hasattr(env, "rsi_probability"))
            check.assertIs(entry, original.G1OmniLocoTeacherEnv)
            check.assertIs(type(env), original.G1OmniLocoEnvCfg_PLAY if play else original.G1OmniLocoEnvCfg)
            check.assertEqual(terms(env.observations.policy), original.OMNI_LOCO_OBSERVATION_TERMS)
            check.assertEqual(independent.G1_JOINT_ORDER, original.OMNI_LOCO_JOINT_ORDER)
            check.assertEqual(original.OMNI_LOCO_OBSERVATION_DIMS, (527, 3, 3, 3, 29, 29, 29))
            amp_dims = (272, *original.OMNI_LOCO_OBSERVATION_DIMS[1:])
            amp_terms = tuple(zip(original.OMNI_LOCO_OBSERVATION_TERMS, amp_dims, strict=True))
            check.assertEqual(independent.POLICY_TERMS, amp_terms)
        training_amp = task == AMP and not play
        check.assertEqual(agent.experiment_name, "g1_unified_omni_loco_amp" if task == AMP else "g1_unified_omni_loco")
        check.assertEqual(agent.algorithm.class_name, "OmniLocoAmpPPO" if training_amp else "PPO")
        check.assertEqual(hasattr(agent.algorithm, "motion_dir"), training_amp)
        check.assertEqual(hasattr(agent.algorithm, "amp_dataset"), training_amp)
        if training_amp:
            check.assertEqual(agent.algorithm.motion_dir, "data/amp_locomotion")
            check.assertEqual(agent.algorithm.amp_dataset, "mixed")
            check.assertEqual(agent.algorithm.discriminator_reward_coef, 0.3)
            check.assertEqual(agent.algorithm.amp_task_reward_lerp, 0.7)
            check.assertEqual(agent.algorithm.amp_discr_hidden_dims, [1024, 512, 256])
            check.assertEqual(agent.algorithm.amp_replay_buffer_size, 100000)
            check.assertEqual(agent.algorithm.amp_num_preload_transitions, 200000)
            check.assertEqual(agent.algorithm.discriminator_gradient_penalty_coef, 10.0)
            check.assertEqual(agent.algorithm.optimizer_class_name, "Adam")
            check.assertEqual(agent.algorithm.entropy_coef, 0.005)
            endpoints = env.observations.amp.state.params["asset_cfg"]
            check.assertTrue(endpoints.preserve_order)
            check.assertEqual(tuple(endpoints.body_names), independent.ENDPOINT_BODIES)
        check.assertEqual(getattr(env.observations, "amp", None) is not None, training_amp)
        return env, agent

    def compare_contract(base, candidate, play=False):
        # Rewards and run names are independently configurable. Compare only the shared contract.
        expected, actual = base.to_dict(), candidate.to_dict()
        actual["observations"].pop("amp", None)
        # Keep the central column and all forward rays in each torso-aligned row.
        full = check_scan(base.scene.height_scanner, front_only=False).reshape(17, 31, 3)
        front = check_scan(candidate.scene.height_scanner, front_only=True).reshape(17, 16, 3)
        torch.testing.assert_close(front, full[:, 15:], atol=1e-6, rtol=0)
        for scene in (expected["scene"], actual["scene"]):
            scan = scene["height_scanner"]
            del scan["offset"]["pos"], scan["pattern_cfg"]["size"]
        if play:
            expected["observations"]["policy"]["enable_corruption"] = False
            expected["events"]["push_robot"] = None
        for key in (
            "actions", "observations", "terminations", "events", "scene", "sim", "monitors",
            "decimation", "episode_length_s", "curriculum",
        ):
            check.assertEqual(actual[key], expected[key], key)
        check.assertEqual(terms(candidate.observations.policy), terms(base.observations.policy))
        check.assertEqual(terms(candidate.observations.critic), terms(base.observations.critic))
        check.assertNotEqual(actual["rewards"], expected["rewards"])

    amp, runner = load(AMP)
    play, play_runner = load(AMP, play=True)
    from instinct_rl import algorithms

    check.assertEqual(original_modules.intersection(sys.modules), preloaded, "AMP loaded a baseline module")
    if preloaded:
        print(f"[INFO] Already loaded before the check: {sorted(preloaded)}")
    check.assertTrue(issubclass(getattr(algorithms, runner.algorithm.class_name), algorithms.PPO))
    check.assertEqual(terms(amp.observations.amp), ("state", "command"))
    check.assertFalse(amp.observations.amp.enable_corruption)
    check.assertFalse(amp.observations.amp.concatenate_terms)
    baseline, ppo = load(BASE)
    env_before, agent_before = baseline.to_dict(), ppo.to_dict()
    compare_contract(baseline, amp)
    agent = runner.to_dict()
    for field in ("run_name", "experiment_name", "max_iterations"):
        agent[field] = agent_before[field]
    # The new algorithm adds discriminator/data options to the inherited PPO options.
    agent["algorithm"] = {key: agent["algorithm"][key] for key in agent_before["algorithm"]}
    agent["algorithm"]["class_name"] = "PPO"
    for key in ("optimizer_class_name", "entropy_coef"):
        agent["algorithm"][key] = agent_before["algorithm"][key]
    check.assertEqual(agent, agent_before)

    # Probe nested mutable defaults before constructing the baseline again.
    commands_before = amp.commands.to_dict()
    amp.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    amp.scene.height_scanner.offset.pos = (0.0, 0.0, 0.0)
    rewards_before = amp.rewards.to_dict()
    reward = next(term for term in vars(amp.rewards).values() if isinstance(term, RewardTermCfg))
    reward.weight += 1.0
    runner.policy.actor_hidden_dims[0] = 1
    old_play, old_runner = load(BASE, play=True)
    compare_contract(old_play, play, play=True)
    check.assertEqual(play.commands.to_dict(), commands_before)
    check.assertEqual(old_play.commands.to_dict(), env_before["commands"])
    check.assertEqual(play.rewards.to_dict(), rewards_before)
    check.assertEqual(play_runner.algorithm.to_dict(), old_runner.algorithm.to_dict())
    check.assertEqual(play_runner.policy.to_dict(), ppo.policy.to_dict())
    check.assertEqual(play_runner.normalizers.to_dict(), ppo.normalizers.to_dict())
    check.assertFalse(play.observations.policy.enable_corruption)
    check.assertIsNone(play.events.push_robot)
    check.assertTrue(old_play.observations.policy.enable_corruption)
    check.assertIsNotNone(old_play.events.push_robot)
    for env, agent in ((baseline, ppo), load(BASE)):
        check.assertEqual(env.to_dict(), env_before)
        check.assertEqual(agent.to_dict(), agent_before)
    fresh, fresh_runner = load(AMP)
    compare_contract(baseline, fresh)
    check.assertEqual(fresh.commands.to_dict(), commands_before)
    check.assertEqual(fresh.rewards.to_dict(), rewards_before)
    check.assertEqual(fresh_runner.policy.to_dict(), ppo.policy.to_dict())
    print("[PASS] Independent AMP (272 rays, 368 inputs) and PPO (527 rays, 623 inputs) configs and Play entries.")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    launcher = AppLauncher(parser.parse_args())
    try:
        # Resolve the same source packages as train.sh in this process only.
        source = Path(__file__).resolve().parents[2] / "source"
        sys.path[:0] = [str(source / name) for name in ("instinctlab", "instinct_rl")]
        os.environ.pop("AMP_MOTION_DIR", None)
        check_configs()
    finally:
        launcher.app.close()
