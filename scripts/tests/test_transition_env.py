"""Stage 3A CPU adapter check with the real Climb58 cache and Fusion command clock."""

from dataclasses import dataclass
import importlib.util
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_composable_velocity import velocity
from scripts.tests.test_height_995_env import BODIES, G1_JOINT_ORDER, LINKS, ROOT, _load_buffer, task_module
from instinct_rl.composable_parkour.transition_sampling import NATURAL, REF


def transition_module(buffer):
    height = task_module(buffer)
    path = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/composable_transition_cfg.py"
    spec = importlib.util.spec_from_file_location("stage3.composable_transition_cfg", path)
    module = importlib.util.module_from_spec(spec)
    managers = NS(EventTermCfg=NS, ObservationTermCfg=NS, RewardTermCfg=NS, TerminationTermCfg=NS)
    with patch.object(height, "ScalarGroupCfg", NS), patch.dict(sys.modules, {
        "isaaclab.envs": NS(mdp=NS()), "isaaclab.managers": managers,
        "isaaclab.utils": NS(configclass=lambda c: dataclass(c) if c.__name__ == "TransitionBufferCfg" else c),
        "instinctlab.tasks.locomotion.mdp.amp_rewards": NS(joint_power=None),
        "stage3.composable_height_cfg": height,
        "stage3.composable_velocity": NS(ComposableVelocity=velocity.ComposableVelocity, ComposableVelocityCfg=NS),
        "stage3.mirror_buffer": buffer, "stage3.mirror_teacher_cfg": NS(_buffer=height._buffer),
    }):
        spec.loader.exec_module(module)
    return module


class TransitionEnvTest(unittest.TestCase):
    def test_reset_then_publish(self):
        torch.manual_seed(43)
        data, buffer = _load_buffer()
        task = transition_module(buffer)
        n = 160
        ids = torch.arange(n)
        origins = torch.randn(n, 3)
        view = NS(shared_metatype=NS(dof_names=G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = task.TransitionBuffer(task.TransitionBufferCfg(), view, LINKS, None, torch.device("cpu"))
        buf.enable_trajectories()
        buf.set_env_ids_assignments(slice(0, n))
        flags = torch.zeros(n, dtype=torch.bool)
        buf.reset(ids, flags)
        self.assertEqual(buf.sample_group.bincount().tolist(), [32, 56, 72])
        state = data.MotionReferenceState.make_empty(n, 29)

        def initial(rows):
            buf.fill_init_reference_state(rows, origins, state)
            return state[rows]

        ref = NS(motion_buffers={"mirror": buf}, get_init_reference_state=initial)
        root = torch.zeros(n, 13)
        root[:, 2:4] = torch.tensor([.7585, 1.])
        robot = Mock(body_names=(*BODIES, "pelvis", "torso_link"), data=NS(
            default_root_state=root, default_joint_pos=torch.zeros(n, 29), default_joint_vel=torch.zeros(n, 29),
            root_lin_vel_b=torch.zeros(n, 3)))

        class Scene(dict):
            env_origins = origins
            sensors = {"contact_forces": NS(body_names=robot.body_names)}

        env = task.ComposableTransitionEnv()
        env.num_envs, env.device, env.step_dt, env.common_step_counter = n, "cpu", .02, 0
        env.scene = Scene(robot=robot, motion_reference=ref, platforms=Mock())
        env.cfg = NS(transition=task.TransitionSettings(), entry_match=task.EntryMatchCfg(), entry_match_enabled=True)
        with patch.object(task.ComposableHeightEnv, "load_managers"):
            env.load_managers()
        task.reset_transition(env, ids)
        stage = env.transition
        reference = stage.source == REF
        natural = ~stage.loco & (stage.source == NATURAL)
        self.assertTrue(reference.any() and natural.any())
        self.assertTrue((buf.start_index[stage.up] == 37).all())
        self.assertTrue((buf.start_index[stage.down] == 0).all())
        spawns = robot.write_root_link_state_to_sim.call_args.args[0]
        torch.testing.assert_close(spawns[reference, 7:10], state.base_lin_vel_w[reference])
        torch.testing.assert_close(spawns[natural, 7:], torch.zeros_like(spawns[natural, 7:]))
        self.assertEqual(task.privileged(env).shape, (n, 16))
        torch.testing.assert_close(task.keep_weights(env)[:, 1], reference.float())

        term = task.TransitionVelocity(velocity.ComposableVelocityCfg(), env)
        term.reset()
        self.assertTrue((term.vel_command_b[natural] == 0.).all())
        stage.tick.copy_(stage.wait)
        env.common_step_counter += 1
        term.compute(.02)
        torch.testing.assert_close(term.vel_command_b[~stage.loco, 0], stage.vx[~stage.loco])
        before = term.vel_command_b.clone()
        subset = ids[stage.loco][:2]  # no reference rows in this partial reset
        buf.reset(subset, flags)
        task.reset_transition(env, subset)
        term.reset(subset)
        torch.testing.assert_close(term.vel_command_b[~stage.loco], before[~stage.loco])
        self.assertIs(task.TransitionObservationsCfg.policy.__class__, task.HeightPolicyCfg)
        self.assertIs(velocity.ComposableVelocityCfg.class_type, velocity.ComposableVelocity)

        # Exercise the manager call order with a trunk impact visible only in
        # an earlier physics substep. Reading rewards must not advance the clock.
        bodies = len(robot.body_names)
        data = robot.data
        data.root_link_pos_w = spawns[:, :3]
        data.body_link_pos_w = spawns[:, None, :3].expand(n, bodies, 3)
        data.body_link_quat_w = spawns[:, None, 3:7].expand(n, bodies, 4)
        data.body_link_lin_vel_w = torch.zeros(n, bodies, 3)
        data.root_link_lin_vel_w = data.root_lin_vel_w = data.root_ang_vel_w = torch.zeros(n, 3)
        data.projected_gravity_b = torch.tensor([0., 0., -1.]).expand(n, 3)
        data.heading_w = torch.zeros(n)
        data.joint_pos = data.default_joint_pos
        history = torch.zeros(n, 3, bodies, 3)
        history[0, 1, -1, 2] = 60.
        env.scene.sensors["contact_forces"].data = NS(net_forces_w=history[:, 0], net_forces_w_history=history)
        env.command_manager = NS(get_command=lambda name: term.vel_command_b)
        task.joint_power = task.mdp.action_rate_l2 = task.mdp.joint_pos_limits = lambda e: torch.zeros(n)
        old_tick = stage.tick.clone()
        with torch.inference_mode():
            self.assertTrue(task.transition_outcome(env)[0])
            torch.testing.assert_close(task.transition_reward(env) * env.step_dt, stage.reward)
        torch.testing.assert_close(stage.tick, old_tick + 1)
