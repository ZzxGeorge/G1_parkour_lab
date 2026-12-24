"""CPU coverage of the Stage 2 scene adapter using real Climb58 cache data."""

from dataclasses import dataclass
import importlib.util
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests.test_mirror_motion import G1_JOINT_ORDER, LINKS, ROOT, _load_buffer
from scripts.tests.test_mirror_teacher import adapter
from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.height_stage2 import (
    STUDENT_SCHEMA, STUDENT_TERMS, end_reason, native_scan, sample_groups,
)
from instinct_rl.composable_parkour.mirror_terrain import box_geometry


def task_module(buffer):
    """Import the actual reset, observation and scoring functions without launching Kit."""
    name = "tracking.perceptive.config.g1"
    path = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/composable_height_cfg.py"
    spec = importlib.util.spec_from_file_location(name + ".composable_height_cfg", path)
    module = importlib.util.module_from_spec(spec)
    managers = NS(ObservationGroupCfg=object, EventTermCfg=NS, ObservationTermCfg=NS, TerminationTermCfg=NS)
    mdp = NS(illegal_reset_contact=object)
    lab = NS(envs=NS(mdp=mdp))
    with patch.dict(sys.modules, {
        "isaaclab.envs": NS(mdp=NS(time_out=lambda env: env.timeout)),
        "isaaclab.managers": managers, "isaaclab.sensors.ray_caster": NS(patterns=None),
        "isaaclab.utils": NS(configclass=lambda c: dataclass(c) if c.__name__ in (
            "HeightBufferCfg", "HeightPlayCommandsCfg",
        ) else c),
        "instinctlab": lab, "instinctlab.envs": lab.envs, "instinctlab.envs.mdp": mdp,
        "instinctlab.managers": NS(DummyRewardCfg=object),
        "instinctlab.tasks.locomotion.config.g1.omni_loco_amp_env_cfg": NS(AmpPolicyCfg=object, AmpTerminationsCfg=object),
        "tracking.perceptive.perceptive_env_cfg": NS(CommandCfg=object),
        name + ".composable_velocity": NS(ComposableVelocityCfg=type("VelocityCfg", (), {"debug_vis": False})),
        name + ".mirror_buffer": buffer, name + ".mirror_teacher_cfg": adapter(buffer),
    }):
        lab.envs.InstinctRlEnv = object
        spec.loader.exec_module(module)
    return module


class HeightEnvironmentTests(unittest.TestCase):
    def test_schema_and_physical_ray_order(self):
        self.assertEqual([w for _, w in STUDENT_SCHEMA], [527, 3, 15, 15, 145, 145, 145])
        self.assertEqual([f for _, _, f in STUDENT_TERMS], [1, 1, 5, 5, 5, 5, 5])

        def grid(length, width, offset):
            x, y = torch.meshgrid(torch.arange(-length / 2, length / 2 + 1.e-9, .1) + offset,
                                  torch.arange(-width / 2, width / 2 + 1.e-9, .1), indexing="xy")
            return torch.stack((x.flatten(), y.flatten()))

        raw = grid(3., 1.6, 0.)
        torch.testing.assert_close(native_scan(raw, "loco"), grid(1.5, 1.6, .75))
        torch.testing.assert_close(native_scan(raw, "mirror"), grid(3., .8, 0.))

    def test_five_groups_and_failure_priority(self):
        self.assertEqual(sample_groups(torch.arange(4096)).bincount().tolist(), [2048] + [512] * 4)
        self.assertEqual(sample_groups(torch.arange(8), "skills").tolist(), [1, 2, 3, 4] * 2)
        self.assertEqual(sample_groups(torch.arange(2), "down_mirror").tolist(), [4, 4])
        group = torch.tensor([0, 0, 0, 1, 2, 3, 4])
        i = torch.arange(len(group))
        result = end_reason(group, i != 0, i == 1, i == 2, i == 6, (i == 0) | (i >= 5), i >= 4)
        self.assertEqual(result.tolist(), [-1, 0, 4, 0, 3, 2, 1])

    def test_reset_and_mask(self):
        data, buffer = _load_buffer()
        task = task_module(buffer)
        n = 32
        cfg = task.HeightBufferCfg(loco_surface="platform")
        view = NS(shared_metatype=NS(dof_names=G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = task.HeightBuffer(cfg, view, LINKS, None, torch.device("cpu"))
        buf.enable_trajectories()
        buf.set_env_ids_assignments(slice(0, n))
        ids = torch.arange(n)
        flags = torch.zeros(n, dtype=torch.bool)
        buf.reset(ids, flags)
        self.assertEqual(buf.terrain.course.level, 2)
        self.assertTrue((buf.group[~buf.loco] == buf.sample_group[~buf.loco] - 1).all())
        self.assertEqual(buf.start_index[buf.loco].sum(), 0)
        for group in range(1, 5):
            self.assertEqual((buf.start_source[buf.sample_group == group] == 1).sum(), 2)
            full = (buf.sample_group == group) & (buf.start_source == task.FULL)
            self.assertEqual(buf.start_index[full].tolist(), [37, 37] if group < 3 else [0, 0])
        origins = torch.arange(n * 3).float().reshape(n, 3)
        state = data.MotionReferenceState.make_empty(n, 29)
        buf.fill_init_reference_state(ids, origins, state)
        ref = NS(motion_buffers={"mirror": buf}, _timestamp=torch.zeros(n), get_init_reference_state=lambda i: state[i],
                 data=data.MotionReferenceData.make_empty(n, 1, 29, len(LINKS)))
        buf.fill_motion_data(ids, ref._timestamp[:, None], origins, ref.data)
        root = torch.zeros(n, 13)
        root[:, 2:4] = torch.tensor([.7585, 1.])
        robot = Mock(data=NS(default_root_state=root, default_joint_pos=torch.zeros(n, 29),
                             default_joint_vel=torch.zeros(n, 29)))
        class Scene(dict):
            env_origins = origins

        scene = Scene(robot=robot, motion_reference=ref, platforms=Mock())
        env = NS(scene=scene, episode_length_buf=torch.ones(n))
        task.reset_height(env, ids, 0., 0.)
        spawns = robot.write_root_link_state_to_sim.call_args.args[0]
        boxes = scene["platforms"].write_object_pose_to_sim.call_args.args[0]
        torch.testing.assert_close(spawns[~buf.loco, :3], ref.data.base_pos_w[~buf.loco, 0])
        torch.testing.assert_close(spawns[~buf.loco, 7:10], ref.data.base_lin_vel_w[~buf.loco, 0])
        torch.testing.assert_close(boxes[~buf.loco], buf.terrain.poses(ids[~buf.loco], origins))
        torch.testing.assert_close(spawns[buf.loco, 2], boxes[buf.loco, 0, 2] + box_geometry()[1] / 2 + .7585)
        self.assertTrue((boxes[buf.loco, 1:, 2] < origins[buf.loco, 2:3]).all())
        self.assertEqual(task.route_id(env).flatten().tolist(), (~buf.loco).float().tolist())

        # Compare to the actual collision poses, with nonzero origins and randomized skill heights.
        env.cfg = task.ComposableHeightEnvCfg()
        scanner = NS(name="height_scanner")
        sensor = NS(pos_w=spawns[:, :3].clone(), ray_hits_w=torch.randn(n, 527, 3))
        scene.sensors = {scanner.name: NS(data=sensor)}
        saved = sensor.ray_hits_w.clone()
        task.mdp.height_scan = lambda env, cfg, offset: sensor.pos_w[:, 2:3] - sensor.ray_hits_w[..., 2] - offset
        plane = task.teacher_scan(env, scanner, "loco")
        self.assertEqual(plane.shape, (n, 272))
        z = boxes[buf.loco, 0, 2] + box_geometry()[1] / 2
        expected = sensor.pos_w[buf.loco, 2] - z - .5
        torch.testing.assert_close(plane[buf.loco], expected[:, None].expand(-1, 272))
        sensor.pos_w[:, 2] += .08
        raised = task.teacher_scan(env, scanner, "loco", offset=.4)
        torch.testing.assert_close(raised, plane + .18)
        raw = task.mdp.height_scan(env, scanner, .5)
        torch.testing.assert_close(task.teacher_scan(env, scanner, "mirror"), native_scan(raw, "mirror"))
        env.cfg.fusion_height_scan_mode = "real"
        torch.testing.assert_close(task.teacher_scan(env, scanner, "loco"), native_scan(raw, "loco"))
        torch.testing.assert_close(sensor.ray_hits_w, saved)

        # Expired references never block locomotion. Bad tracking excludes skill labels.
        ref._timestamp[0:2] = 30.
        task.instinct_mdp.pos_far_from_ref = lambda *a, **kw: ids == 3
        task.instinct_mdp.projected_gravity_far_from_ref = lambda *a, **kw: ids == 5
        task.instinct_mdp.link_pos_far_from_ref = lambda *a, **kw: ids == 7
        self.assertEqual(task.valid_mask(env, None, .5, .5, .8)[:10, 0].tolist(), [1, 0, 1, 0, 1, 0, 1, 0, 1, 1])

        # Expire one loco placeholder and one real reference in the same step.
        # The next platform row is already at its safety margin.
        robot.body_names = BODIES[:2]
        robot.data.root_link_pos_w = ref.data.base_pos_w[:, 0].clone()
        robot.data.root_link_pos_w[buf.loco] = origins[buf.loco]
        robot.data.root_link_pos_w[2, 0] += 1.
        robot.data.root_link_lin_vel_w = ref.data.base_lin_vel_w[:, 0]
        robot.data.body_link_pos_w = ref.data.link_pos_w[:, 0, 2:4]
        robot.data.body_link_quat_w = ref.data.link_quat_w[:, 0, 2:4]
        robot.data.root_lin_vel_b = robot.data.root_ang_vel_b = torch.zeros(n, 3)
        robot.data.projected_gravity_b = torch.tensor([0., 0., -1.]).expand(n, 3).clone()
        robot.data.projected_gravity_b[3, 2] = 1.
        robot.data.root_link_pos_w[3, 2] = origins[3, 2] + .2
        scene.sensors = {"contact_forces": NS(body_names=BODIES, data=NS(net_forces_w=torch.zeros(n, len(BODIES), 3)))}
        env.num_envs, env.device, env.extras, env.timeout = n, "cpu", {}, flags
        env.termination_manager = NS(get_term=lambda key: ((ids == 3) | (ids == 5)) if key == "tracking_lost" else flags)
        env.command_manager = NS(get_command=lambda key: torch.ones(n, 3))
        env.cfg = NS(student_only=False)
        end = task.HeightSegmentEnd(None, env)
        end.reset(ids)
        self.assertEqual(end(env)[:3].tolist(), [False, True, True])
        self.assertEqual(env.stage2_step["reason"][:3].tolist(), [-1, 0, 4])
        self.assertEqual(env.stage2_step["physical_failure"][[1, 3, 5]].tolist(), [True, True, False])
        torch.testing.assert_close(env.stage2_step["error_vx"], torch.ones(n))

        starts = buf.start_index.clone()
        buf.cfg.loco_surface = "flat"
        buf.reset(ids[:1], flags)
        self.assertTrue(env.extras["stage2"]["platform_loco"][0])
        task.reset_height(env, ids[:1], 0., 0.)
        boxes = scene["platforms"].write_object_pose_to_sim.call_args.args[0]
        self.assertTrue((boxes[0, :, 2] < origins[0, 2]).all())
        env.cfg.fusion_height_scan_mode = "support_plane"
        scene.sensors[scanner.name] = NS(data=sensor)
        sensor.pos_w[0, 2] = origins[0, 2] + .87
        torch.testing.assert_close(task.teacher_scan(env, scanner, "loco")[0], torch.full((272,), .37))
        torch.testing.assert_close(buf.start_index, starts)
        self.assertEqual(buf._reset_count.tolist(), [4] * 4)

    def test_play_velocity_command_group(self):
        task = task_module(_load_buffer()[1])
        play = task.ComposableHeightPlayEnvCfg()
        play.scene = NS(motion_reference=NS(motion_buffers={"mirror": task.HeightBufferCfg()}))
        play.configure(group="loco", direction="forward", loco_surface="flat")
        self.assertEqual(list(vars(play.commands)), ["base_velocity"])
        self.assertEqual(play.commands.base_velocity.direction, "forward")
        # CommandManager sets this attribute after reading the configured terms.
        play.commands.debug_vis = play.commands.base_velocity.debug_vis
        self.assertFalse(play.commands.debug_vis)
        self.assertIsInstance(task.ComposableHeightEnvCfg().commands, task.HeightCommandsCfg)

    def test_student_full_starts_share_the_reference_clock(self):
        data, buffer = _load_buffer()
        task = task_module(buffer)
        cfg = task.HeightBufferCfg()
        play = task.ComposableHeightPlayEnvCfg()
        play.scene = NS(motion_reference=NS(motion_buffers={"mirror": cfg}))
        view = NS(shared_metatype=NS(dof_names=G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = task.HeightBuffer(cfg, view, LINKS, None, torch.device("cpu"))
        buf.enable_trajectories()
        ids, origins = torch.arange(4), torch.zeros(4, 3)
        for requested, tick, actual in ((44, 37, 44.4), (0, 0, 0.)):
            play.configure(group="skills", up_start_frame=requested)
            buf.set_env_ids_assignments(slice(0, 4))
            buf.reset(ids, torch.zeros(4, dtype=torch.bool))
            self.assertIsNone(buf.sampler)
            self.assertTrue((buf.start_source == task.FULL).all())
            self.assertEqual(buf.start_index.tolist(), [tick, tick, 0, 0])
            torch.testing.assert_close(buf.source_frame_at(torch.zeros(4)), torch.tensor([actual, actual, 250., 250.]))
            elapsed = buf.assigned_motion_lengths
            torch.testing.assert_close(elapsed, torch.tensor([225 - tick, 225 - tick, 94, 94]) / 50)
            torch.testing.assert_close(buf.source_frame_at(elapsed), torch.tensor([270., 270., 362., 362.]))
            state = data.MotionReferenceState.make_empty(4, 29)
            buf.fill_init_reference_state(ids, origins, state)
            torch.testing.assert_close(state.joint_pos, buf.cache.data["joint_pos"][ids, buf.start_index])


if __name__ == "__main__":
    unittest.main()
