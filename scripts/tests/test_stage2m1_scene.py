"""Exercise the mixed Isaac adapter on CPU with real motion banks and synthetic physics."""

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_stage4a_scene, test_step35_teacher, test_v33c2_training as c2
from scripts.tests.test_depth_timing import load
from instinct_rl.composable_parkour.stage2m1_config import configure_play, configure_stage2m1
from instinct_rl.composable_parkour.stage2m1_step import Stage2M1Step, StepSettings
from instinct_rl.composable_parkour.step35_motion import Step35Cache, WINDOWS, reference_config
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings


def adapter():
    base = c2.base
    c2.TrainingTests.setUpClass()
    old, mirror = c2.TrainingTests.module, c2.TrainingTests.teacher
    _, step, _, _ = test_step35_teacher.load_modules()
    depth = test_stage4a_scene.load_scene()
    transition = base.transition_module(base._load_buffer()[1])
    folder = Path(old.__file__).parent
    mdp = NS()
    with patch.dict(sys.modules, {
        "isaaclab.managers": NS(ObservationTermCfg=NS, SceneEntityCfg=NS, EventTermCfg=NS, TerminationTermCfg=NS),
        "isaaclab.utils": NS(configclass=lambda x: dataclass(x) if x.__name__ == "Stage2M1BufferCfg" else x),
        "instinctlab": NS(envs=NS(mdp=mdp)), "instinctlab.envs": NS(mdp=mdp), "instinctlab.envs.mdp": mdp,
        "instinctlab.managers": NS(DummyRewardCfg=object),
        "mix.composable_depth_stage4a_cfg": depth,
        "mix.composable_height_cfg": NS(AmpPolicyCfg=object, HeightCommandsCfg=NS, HeightPolicyCfg=object,
                                         ScalarGroupCfg=NS, teacher_policy=None),
        "mix.composable_transition_cfg": transition, "mix.composable_v33a1_velocity": NS(V33A1Velocity=object),
        "mix.composable_v33c2_cfg": old, "mix.mirror_teacher_cfg": mirror,
        "mix.perceptive_vault_cfg": NS(PhpTeacherPolicyObsCfg=object, TEACHER_TRACKING_DISTANCE_THRESHOLD=.5),
        "mix.step35_buffer": step,
    }):
        return load("mix.composable_stage2m1_cfg", folder / "composable_stage2m1_cfg.py")


def config(module):
    cfg = c2.base.settings(v3=V33C2Settings(), entry_match_enabled=False, group_fractions=(.4, .3, .3))
    cfg.entry_initial_levels = cfg.height_initial_levels = cfg.size_initial_levels = (2, 2)
    cfg.step35_teacher = module.Step35BufferCfg(terrain="late")
    cfg.task_fractions = (.40, .15, .15, .15, .15)
    cfg.step = StepSettings()
    return cfg


class MixedSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = adapter()
        cls.cache = Step35Cache(c2.base.G1_JOINT_ORDER, c2.base.LINKS)

    def test_checkpoint_configuration(self):
        cfg = config(self.mod)
        algo = NS(teachers=[dict(name=n) for n in ("c2", "step35", "fusion")], group_weights=cfg.task_fractions,
                  rollout_mode="teacher_rollin", teacher_rollin_start_prob=1., teacher_rollin_end_prob=0.,
                  teacher_rollin_decay_iterations=2000, learning_rate=1e-4)
        args = NS(stage2m1_step35_level=None)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for spec in algo.teachers:
                path = folder / (spec["name"] + ".pt")
                setattr(args, f"stage2m1_{spec['name']}_checkpoint", str(path))
                path.touch()
            args.stage2m1_ik_path = args.stage2m1_fusion_checkpoint
            torch.save(dict(stage3_v33c2_version=1, joint_config={"env": c2.base.environment_options(cfg)}),
                       args.stage2m1_c2_checkpoint)
            teacher = cfg.step35_teacher
            teacher.up_alpha = (.87, 1.)
            course = dict(level=1, last_rates=torch.ones(4), last_correct_rates=torch.zeros(4))
            torch.save(dict(step35_version=1, step35_windows=WINDOWS, step35_config=reference_config(teacher),
                            step35_slots=teacher.settings.sizes, step35_curriculum=course,
                            coordinate_frame="edge", legacy_link_velocity=False), args.stage2m1_step35_checkpoint)
            cfg = config(self.mod)
            configure_stage2m1(cfg, NS(algorithm=algo), args)
            self.assertEqual(cfg.step35_teacher.terrain, "middle")
            self.assertEqual(cfg.step35_teacher.up_alpha, (.87, 1.))
            self.assertEqual(cfg.v3.size.fixed_levels, (2, 2))
            self.assertFalse(algo.resume_training)
            state = dict(stage2m1_version=1, stage2m1_config=algo.training_settings,
                         stage2m1_teachers={s["name"]: s["checkpoint"] for s in algo.teachers})
            file = folder / "resume.pt"
            torch.save(state, file)
            cfg.step.entry_frames = (720, 770)
            args.stage2m1_step35_level = 0
            configure_stage2m1(cfg, NS(algorithm=algo), args, file)
            self.assertTrue(algo.resume_training)
            self.assertEqual(cfg.step.entry_frames, (711, 765))
            self.assertEqual(cfg.step35_teacher.terrain, "early")
        configure_play(cfg, state)
        self.assertTrue(cfg.step.evaluation)
        self.assertEqual(cfg.step35_teacher.terrain, "middle")
        self.assertEqual(cfg.v3.reference.up_mode, "support_linear")

    def build(self, n=200, cases=()):
        torch.manual_seed(13)
        m, base = self.mod, c2.base
        ids = torch.arange(n)
        view = NS(shared_metatype=NS(dof_names=base.G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = m.Stage2M1Buffer(m.Stage2M1BufferCfg(eval_cases=cases), view, base.LINKS, None, torch.device("cpu"))
        buf.cache = c2.TrainingTests.cache
        buf.set_env_ids_assignments(slice(0, n))
        cfg = config(m)
        if cases or not Path(cfg.v3.reference.ik_path).is_file():
            cfg.v3.reference.up_mode = "support_linear"
        origins = torch.rand(n, 3)
        data = NS(heading_w=torch.zeros(n), root_link_pos_w=origins.clone(),
                  root_com_vel_w=torch.zeros(n, 6), joint_pos=torch.zeros(n, 29))
        stage = m.Stage2M1State(buf, cfg, .02, base.Trial([base.UP]).task.limits, origins[:, 2], data,
                                base.environment_options(cfg))
        step = buf.step35 = Stage2M1Step(buf.task_group[buf.offset:] == 4, self.cache, cfg.step35_teacher, cfg.step,
                                        links=buf.link_of_interests)
        step.eval_plan = buf.plan
        buf.slot_map = ids.new_tensor([buf.cfg.settings.sizes.index(s) for s in cfg.step35_teacher.settings.sizes])
        buf.reset(ids, torch.ones(n, dtype=torch.bool))
        return stage, buf, ids, origins

    @torch.inference_mode()
    def test_partition_geometry_teacher_timing_and_partial_reset(self):
        stage, buf, ids, origins = self.build()
        self.assertEqual(buf.task_group.bincount().tolist(), [80, 30, 30, 30, 30])
        old, step = ids[:buf.offset], ids[buf.offset:]
        starts = stage.draw(old)
        self.assertTrue((starts.level == 2).all())
        t, runtime = buf.terrain, buf.step35
        flat = stage.loco[old] & (starts.loco_type == 0)
        self.assertTrue(((t.poses(old, origins, hidden=flat)[..., 2] > -1.).sum(1) == ~flat).all())
        pose = t.poses(step, origins)[torch.arange(len(step)), t.slot[step]]
        torch.testing.assert_close(pose[:, 2] + t.thickness/2, origins[step, 2] + runtime.terrain.top)
        torch.testing.assert_close(t.sizes[t.slot[step]], runtime.terrain.sizes[runtime.terrain.slot])
        torch.testing.assert_close(t.edge_origin[step], runtime.terrain.edge_origin)
        self.assertTrue((t.top[step] < .4).all())
        self.assertTrue((t.top[old] >= .45).all())
        data = c2.TrainingTests.data.MotionReferenceData.make_empty(len(ids), 1, 29, len(c2.base.LINKS))
        runtime.frame += .1
        buf.fill_motion_data(ids, torch.full((len(ids), 1), 100.), origins, data)
        ref = runtime.sample(ids[:len(step)], origins[step])
        for key in ("joint_pos", "joint_vel", "base_pos_w", "base_lin_vel_w", "link_pos_w"):
            torch.testing.assert_close(getattr(data, key)[step, 0], ref[key])
        previous = t.poses(ids, origins)
        times = runtime.frame.clone()
        buf.reset(ids[[2, 80, 120, 140, 180]], torch.ones(len(ids), dtype=torch.bool))
        mask = torch.ones(len(ids), dtype=torch.bool)
        mask[[2, 80, 120, 140, 180]] = False
        torch.testing.assert_close(t.poses(ids, origins)[mask], previous[mask])
        torch.testing.assert_close(runtime.frame[mask[step]], times[mask[step]])

    @torch.inference_mode()
    def test_visibility_single_label_and_play(self):
        cases = ("loco_forward", "climb58_up", "climb58_down", "step35_up_original", "step35_down_natural")
        stage, buf, ids, origins = self.build(10, cases)
        old, step = ids[:6], ids[6:]
        starts = stage.draw(old)
        stage.reset(old, starts, torch.zeros(6, 3), starts.yaw)
        cmd = torch.zeros(10, 3)
        buf.plan.publish(stage, old, cmd)
        runtime = buf.step35
        root = torch.zeros(4, 13)
        root[:, 2] = .8
        q = torch.zeros(4, 29)
        runtime.initial(ids[:4], origins[step], root, q, q)
        top = buf.terrain.top
        scan = self.mod.fusion_scan(origins[:, 2]+1., origins[:, 2], top, buf.task_group, .5)
        self.assertEqual(scan.shape, (10, 272))
        torch.testing.assert_close(scan[6:8], torch.full((2, 272), .5))
        torch.testing.assert_close(scan[8:, 0], .5-top[8:])
        hits = origins[step, None].expand(-1, 527, -1).clone()
        hits[0, 0, 2] += top[6]
        route, valid = self.mod.label_routes(buf.task_group, runtime, origins[step], hits,
                                             torch.ones(4, dtype=torch.bool), torch.tensor([1, 1, 1, 0]).bool())
        self.assertEqual(route.flatten().tolist(), [0]*6 + [1, 1, 2, 1])
        self.assertEqual(valid.flatten().tolist(), [1]*6 + [1, 0, 1, 0])

    @torch.inference_mode()
    def test_pre_reset_score_and_auxiliary_isolation(self):
        stage, buf, ids, origins = self.build(5, ("loco_forward", "climb58_up", "climb58_down",
                                                "step35_up_original", "step35_down_mirror"))
        starts = stage.draw(ids[:3])
        trial = c2.base.Trial(stage.group.tolist())
        stage.reset(ids[:3], starts, trial.s.root[:3], starts.yaw)
        step = buf.step35
        command = torch.zeros(5, 3)
        command[:, 0] = .8
        stage.begin_action(command)
        ref = step.sample(ids[:2], origins[3:])
        robot = NS()
        for target, key in (("root_link_pos_w", "base_pos_w"), ("root_link_quat_w", "base_quat_w"),
                            ("root_link_lin_vel_w", "base_lin_vel_w"), ("body_link_pos_w", "link_pos_w"),
                            ("body_link_quat_w", "link_quat_w"), ("body_link_lin_vel_w", "link_lin_vel_w"),
                            ("joint_pos", "joint_pos")):
            value = ref[key]
            setattr(robot, target, torch.cat((value.new_zeros(3, *value.shape[1:]), value)))
        forces = torch.zeros(5, len(self.mod.BODIES), 3)
        forces[[1, 3], 2, 2] = 120.
        trial.s.knee_top[1, 0] = True

        class Scene(dict):
            env_origins = origins
            sensors = {"contact_forces": NS(data=NS(net_forces_w=forces))}

        sensor = NS(_is_outdated=torch.zeros(5, dtype=torch.bool))
        env = NS(transition=stage, step35=step, extras={}, scene=Scene(robot=NS(data=robot), motion_reference=sensor),
                 step_feet=[c2.base.LINKS.index(name) for name in self.mod.BODIES[:2]],
                 step_bodies=list(range(len(self.mod.BODIES))))
        measurement = trial.s, buf.terrain.top, trial.yaw, command, command, None
        with patch.object(self.mod, "transition_measurement", return_value=measurement):
            self.mod.mixed_outcome(env)
            done = self.mod.mixed_outcome(env)
        row = env.extras["stage2m1"]
        self.assertTrue(done[3])
        self.assertFalse(done[1])
        self.assertEqual(sensor._is_outdated.tolist(), [False]*3 + [True]*2)
        buf.reset(ids[3:4], torch.ones(5, dtype=torch.bool))
        self.assertEqual(row["episode_step"][3].item(), 2)
        self.assertEqual(step.metrics.steps.tolist(), [0, 2])
        self.assertEqual(row["aux_support"].tolist(), [False, False, False, True, False])
        self.assertEqual(row["step35_group"].tolist(), [-1, -1, -1, 0, 3])


if __name__ == "__main__":
    unittest.main()
