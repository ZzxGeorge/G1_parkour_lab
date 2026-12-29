"""C.2 integration with the real Climb58 motion, terrain and training command classes, without Kit."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_mirror_teacher, test_v33b_reference as b
from instinct_rl.composable_parkour.transition_sampling import GROUND, NATURAL, NEAR, REF
from instinct_rl.composable_parkour.v33c2_commands import SOLE
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2Settings, V33C2State

base = b.base


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, adapter = base._load_buffer()
        cls.teacher = test_mirror_teacher.adapter(adapter)
        old = b.module_for_tests(base.transition_module(adapter))
        path = Path(old.__file__).with_name("composable_v33c2_cfg.py")
        spec = importlib.util.spec_from_file_location("stage3.composable_v33c2_cfg", path)
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "isaaclab.utils": NS(configclass=lambda c: dataclass(c) if c.__name__ == "V33C2BufferCfg" else c),
            "stage3.composable_v33b_cfg": old, "stage3.mirror_teacher_cfg": cls.teacher,
        }):
            spec.loader.exec_module(cls.module)
        cls.cache = base.build_cache(base.G1_JOINT_ORDER, base.LINKS)

    def scene(self, n=2048):
        torch.manual_seed(42)
        ids = torch.arange(n)
        cfg = base.settings(v3=V33C2Settings(), entry_match_enabled=False, group_fractions=(.4, .3, .3))
        cfg.entry_initial_levels = cfg.height_initial_levels = cfg.size_initial_levels = (2, 2)
        path = base.ROOT / cfg.v3.reference.ik_path
        if not path.exists():
            cfg.v3.reference.up_mode = "support_linear"
        cfg.v3.reference.ik_path = str(path)
        view = NS(shared_metatype=NS(dof_names=base.G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = self.module.V33C2Buffer(self.module.V33C2BufferCfg(group_fractions=cfg.group_fractions),
                                      view, base.LINKS, None, torch.device("cpu"))
        buf.cache = self.cache
        buf.set_env_ids_assignments(slice(0, n))
        origins = torch.rand(n, 3)
        data = NS(heading_w=torch.zeros(n), root_link_pos_w=origins.clone(),
                  root_com_vel_w=torch.zeros(n, 6), joint_pos=torch.zeros(n, 29))
        s = V33C2State(buf, cfg, .02, base.Trial([base.UP]).task.limits, origins[:, 2], data,
                       base.environment_options(cfg))
        buf.reset(ids, torch.ones(n, dtype=torch.bool))
        return s, buf, ids, origins

    def test_mesh_targets_and_collision_shapes(self):
        s, buf, _, _ = self.scene(20)
        scene = NS(height_scanner=NS())
        template = NS(copy=lambda: NS(spawn=NS(), init_state=NS()))
        with patch.dict(sys.modules, {
            "isaaclab.assets": NS(RigidObjectCollectionCfg=NS),
            "isaaclab.sensors.ray_caster": NS(MultiMeshRayCasterCfg=NS(RaycastTargetCfg=NS)),
        }):
            self.teacher._configure_platforms(scene, buf.cfg.settings, template=template,
                                              thickness=buf.cfg.platform_thickness)
        meshes = scene.height_scanner.mesh_prim_paths
        self.assertEqual((len(scene.platforms.rigid_objects), len(meshes)), (16, 17))
        self.assertEqual(meshes[0], "/World/ground")
        for i, (length, width) in enumerate(s.v3.size.sizes):
            name = f"MirrorPlatform{i}"
            self.assertEqual(scene.platforms.rigid_objects[name].spawn.size, (width, length, .75))
            self.assertTrue(meshes[i+1].track_mesh_transforms and meshes[i+1].prim_expr.endswith("/"+name))

    @torch.inference_mode()
    def test_real_level_two_active_pose_and_partial_reset(self):
        s, buf, ids, origins = self.scene()
        starts = s.draw(ids)
        flat = s.loco & (starts.loco_type == GROUND)
        t = buf.terrain
        poses = t.poses(ids, origins, hidden=flat)
        z = poses[..., 2] - origins[:, None, 2]
        self.assertEqual(t.slot[~flat].unique().numel(), 16)
        self.assertTrue(((z > -1).sum(1) == (~flat).long()).all())
        torch.testing.assert_close(z[ids, t.slot][~flat] + .375, s.heights.height[~flat])
        local = (buf.edge_origin - self.cache.edge_origin[0]) @ self.cache.edge_basis[0]
        torch.testing.assert_close(local[:, 0], torch.where(flat, 3., s.depth * (~s.up)))
        self.assertFalse(t.shift[:, 2].any())
        self.assertGreater(t.top[t.short_box & s.up].std(), .01)
        if buf.up_ik is not None:
            ik = buf.up_ik
            torch.testing.assert_close(torch.lerp(ik.nodes[ik.lo], ik.nodes[ik.hi], ik.weight)[s.up], t.top[s.up])
        stable = ids % 3 != 1
        old = torch.cat((buf.edge_origin, t.box_pose, t.slot[:, None]), 1)
        buf.reset(ids[~stable], torch.zeros_like(flat))
        s.draw(ids[~stable])
        new = torch.cat((buf.edge_origin, t.box_pose, t.slot[:, None]), 1)
        self.assertTrue(torch.equal(old[stable], new[stable]))
        self.assertFalse(torch.equal(old[~stable], new[~stable]))

    @torch.inference_mode()
    def test_short_down_and_retention(self):
        s, buf, ids, _ = self.scene(4096)
        starts = s.draw(ids)
        box = s.loco & (starts.loco_type != GROUND)
        down = s.down & (starts.source != REF)
        small = down & (s.depth < .8)
        self.assertTrue(s.sizes.down_limited[small].all())
        self.assertEqual(set(starts.source[small].tolist()), {NATURAL, NEAR})
        self.assertGreater(starts.distance[small].std(), .035)
        self.assertTrue((starts.distance[small] >= .27).all())
        self.assertTrue((starts.distance[small] <= s.depth[small] - .27).all())
        on = box | down
        self.assertTrue((starts.lateral[on].abs() <= s.span[on]/2-SOLE).all())
        self.assertTrue((starts.distance[on] >= SOLE).all())
        self.assertTrue((starts.distance[on] <= s.depth[on]-SOLE).all())
        ref = ids[s.down & buf.terrain.short_box]
        noise = s.fit_ref_noise(ref, torch.ones(len(ref), 2))
        self.assertLess(noise.abs().max(), .25)
        self.assertEqual(s.fit_ref_noise(ids[:0], noise[:0]).shape, (0, 2))
        root = torch.stack((-starts.distance, starts.lateral, torch.zeros_like(starts.vx)), 1)
        s.reset(ids, starts, root, starts.yaw)
        plan = torch.zeros_like(root)
        plan[:, 0] = 1.
        fitted, hold = s.fit_platform_plan(ids, plan, torch.ones_like(starts.vx), box)
        self.assertFalse(fitted[box & (s.depth < .8), 0].any())
        self.assertTrue(torch.equal(plan[~box], fitted[~box]))
        end = s.xy + hold[:, None]*fitted[:, :2]
        self.assertTrue((end[box, 0] <= -s.platform_margin[box]+1.e-6).all())

    @torch.inference_mode()
    def test_up_follow_only_changes_after_recovery(self):
        s, _, ids, _ = self.scene()
        starts = s.draw(ids)
        starts.vx.fill_(.8)
        root = torch.zeros_like(s.entry_command)
        root[:, 0] = -s.trigger_distance
        s.reset(ids, starts, root, torch.zeros_like(starts.yaw))
        c = s.commands
        c.switch_step.fill_(-1)
        c.second_step.fill_(-1)
        c.change_after.fill_(-1)
        forward = torch.zeros_like(root)
        forward[:, 0] = .8
        s.begin_action(forward)
        s.core_ticks.fill_(10)
        torch.testing.assert_close(s.skill_command()[s.up], forward[s.up])
        # One more physically supported tick completes the original recovery rule.
        trial = base.Trial(s.group.tolist())
        trial.s.root[s.up] = torch.tensor([.38, -.115, .76])
        trial.s.knees = trial.s.wrists = trial.s.feet
        trial.s.top_load[s.up] = 150.
        s.double[s.up] = s.limits.steps - 1
        s.walk = lambda z, first, valid, **kw: base.rates(z, first, valid)
        s.advance(trial.s, s.buffer.terrain.top, trial.yaw, forward, forward, (trial.z,) * 3)
        self.assertTrue(s.recovered[s.up].all())
        out = s.skill_command()
        short, long = s.up & (s.depth < .8), s.up & (s.depth == 3.) & (s.span == 3.)
        torch.testing.assert_close(out[long], forward[long])
        self.assertTrue((out[short, 0] <= .3).all())
        self.assertTrue(out[short, 2].any() and (out[short] == 0.).all(1).any())
        self.assertTrue((s.post_length[short & (out[:, 2] != 0.)] == s.turn_steps).all())
        self.assertTrue((s.post_length[short & (out[:, 2] == 0.)] == s.follow_steps).all())
        s.post_ticks.fill_(s.follow_steps-s.tail)
        self.assertFalse(s.skill_command()[short, 0].any())


if __name__ == "__main__":
    unittest.main()
