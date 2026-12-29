"""Real Climb58 UP IK, reference timing and platform placement without an Isaac runtime."""

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests import test_v3_stage3 as base
from instinct_rl.composable_parkour.transition_sampling import GROUND, PLATFORM, REF, NATURAL
from instinct_rl.composable_parkour.v31_reference import V31Reference
from instinct_rl.composable_parkour.v33b_stage3 import V33BSettings, V33BState


def module_for_tests(transition):
    path = base.ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/composable_v33b_cfg.py"
    spec = importlib.util.spec_from_file_location("stage3.composable_v33b_cfg", path)
    module = importlib.util.module_from_spec(spec)
    # V3 only overrides reset in TransitionBuffer, and B supplies its own reset.
    with patch.dict(sys.modules, {
        "isaaclab.utils": NS(configclass=lambda c: dataclass(c) if c.__name__ == "V33BBufferCfg" else c),
        "stage3.composable_transition_cfg": transition,
        "stage3.composable_v3_cfg": NS(V3Buffer=transition.TransitionBuffer),
        "stage3.composable_v33a1_cfg": NS(ComposableV33A1Env=object, ComposableV33A1EnvCfg=object),
    }):
        spec.loader.exec_module(module)
    return module


class V33BReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, adapter = base._load_buffer()
        cls.old = base.transition_module(adapter)
        cls.module = module_for_tests(cls.old)
        cls.joints = base.G1_JOINT_ORDER[::-1]  # also exercise name-based packing
        cls.cache = base.build_cache(cls.joints, base.LINKS)
        cls.h0 = float(cls.cache.edge_origin[0, 2])
        cls.path = Path(os.getenv("V33B_TEST_CACHE", base.ROOT / V33BSettings().reference.ik_path))

    def scene(self, use_ik=True):
        if use_ik and not self.path.exists():
            self.skipTest("Run build_v33b_up_ik.py first, or set V33B_TEST_CACHE.")
        n = 20
        ids = torch.arange(n)
        cfg = base.settings(v3=V33BSettings(), entry_match_enabled=False, group_fractions=(.4, .3, .3))
        cfg.transition.ref_xy_noise = cfg.transition.ref_joint_noise = 0.
        cfg.v3.reference.ik_path = str(self.path)
        if not use_ik:
            cfg.v3.reference.up_mode = "support_linear"
        view = NS(shared_metatype=NS(dof_names=self.joints), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = self.module.V33BBuffer(self.module.V33BBufferCfg(group_fractions=cfg.group_fractions),
                                     view, base.LINKS, None, torch.device("cpu"))
        buf.cache = self.cache
        buf.set_env_ids_assignments(slice(0, n))
        origins = torch.arange(n*3).reshape(n, 3).float() * .15
        data = NS(heading_w=torch.zeros(n), root_link_pos_w=origins.clone(),
                  root_com_vel_w=torch.zeros(n, 6), joint_pos=torch.zeros(n, 29))
        t = V33BState(buf, cfg, .02, base.Trial([base.UP]).task.limits, origins[:, 2], data,
                      base.environment_options(cfg))
        h = t.heights.height
        h[t.up] = torch.tensor([self.h0, .47, .65, .623, .66, .60])
        h[t.down] = torch.tensor([self.h0, .45, .70, .59, .51, .66])
        flags = torch.ones(n, dtype=torch.bool)
        with patch.object(t.heights, "sample", return_value=h):
            buf.reset(ids, flags)
        self.assertFalse(flags.any())
        self.assertTrue((buf.start_index[t.up] == 37).all())
        self.assertTrue((buf.start_index[t.down] == 0).all())
        torch.testing.assert_close(buf.terrain.top, h)
        return t, buf, ids, origins

    @torch.inference_mode()
    def test_reference_command_and_tracking_share_fk(self):
        t, buf, ids, origins = self.scene()
        ref = t.reference
        ik = ref.ik
        up = ik.ids
        k = ref.start + 20
        self.assertEqual(ref.frames[0, k[up[0]]], 114)
        self.assertAlmostEqual(ik.weight[up[3]].item(), .3, places=5)
        self.assertTrue((ik.weight[up[[0, 1, 2, 4, 5]]] == 0.).all())
        for name, values in self.cache.data.items():
            torch.testing.assert_close(ik.data[name][ik.nominal], values[0], rtol=0., atol=1.e-6)
        # Query the same frame via the full motion buffer, including the scene translation.
        state = self.data.MotionReferenceData.make_empty(len(ids), 1, 29, len(base.LINKS))
        buf.fill_motion_data(ids, (k - buf.start_index)[:, None] / 50, origins, state)
        edge = origins + buf.edge_origin
        basis = buf.edge_basis
        pos = (state.link_pos_w[:, 0] - edge[:, None]) @ basis
        w, x, y, z = state.base_quat_w[:, 0].unbind(-1)
        world = NS(root=((state.base_pos_w - edge[:, None]) @ basis)[:, 0],
                   velocity=(state.base_lin_vel_w @ basis)[:, 0], feet=pos[:, 2:4], wrists=pos[:, 4:6],
                   knees=pos[:, 6:8], foot_velocity=state.link_lin_vel_w[:, 0, 2:4] @ basis,
                   gravity=torch.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), 1))
        q, dh = state.joint_pos[:, 0], buf.terrain.delta_h
        valid = ~t.loco
        trusted, distance, rmse = ref.bc_diagnostics(k, world.root, q, dh)
        self.assertTrue(trusted[valid].all())
        self.assertLess(distance[valid].max(), 2.e-6)
        self.assertLess(rmse[valid].max(), 1.e-6)
        score = ref.evaluate(k, world, q, dh)
        torch.testing.assert_close(score.score[valid], torch.ones_like(score.score[valid]))
        self.assertLess(score.edge_errors[valid].max(), 2.e-6)
        # Exact H0 and every DOWN target must agree with the historical route.
        old = V31Reference(self.cache, base.LINKS, ref.cfg, t.down)
        same = t.down | (t.up & (dh == 0.))
        self.assertTrue(torch.equal(trusted[same], old.trusted(k, world.root, q, dh)[same]))
        torch.testing.assert_close(score.score[same], old.evaluate(k, world, q, dh).score[same])
        self.assertGreater((q[up[2]] - self.cache.data["joint_pos"][0, 95]).abs().max(), 1.e-3)
        self.assertFalse(ref.evaluate(ref.end+1, world, q, dh).score.any())
        # The k decision and k+1 outcome must advance along the same trajectory.
        t.root.copy_(world.root)
        t.robot_data.joint_pos.copy_(q)
        t.started[valid] = True
        t.core_ticks.fill_(20)
        t.begin_action(torch.zeros(len(ids), 3))
        self.assertTrue(t.keep[valid, 1].all())
        self.assertLess(t.joint_rmse[valid].max(), 1.e-6)
        self.assertGreater(ref.bc_diagnostics(k+1, world.root, q, dh)[2][up[2]], 1.e-3)
        trial = base.Trial(buf.sample_group.tolist())
        t.walk = lambda z, first, valid, **kw: base.rates(z, first, valid)
        trial.s.knees = trial.s.wrists = trial.s.feet
        cmd = torch.zeros(len(ids), 3)
        with patch.object(ref, "evaluate", wraps=ref.evaluate) as track:
            t.advance(trial.s, buf.terrain.top, trial.yaw, cmd, cmd, (trial.z,) * 3)
        torch.testing.assert_close(track.call_args.args[0][valid], (k + 1)[valid])

    @torch.inference_mode()
    def test_linear_and_ik_reset_geometry_support_and_partial_resets(self):
        for use_ik in (False, True):
            with self.subTest(ik=use_ik):
                t, buf, ids, origins = self.scene(use_ik)
                ref = self.data.MotionReferenceState.make_empty(len(ids), 29)
                def init(rows):
                    buf.fill_init_reference_state(rows, origins, ref)
                    return ref[rows]

                class Scene(dict):
                    env_origins = origins

                data = t.robot_data
                data.default_root_state = torch.zeros(len(ids), 13)
                data.default_root_state[:, 2:4] = torch.tensor([.7585, 1.])
                data.default_joint_vel = data.default_joint_pos = torch.zeros_like(data.joint_pos)
                robot = Mock(data=data)
                scene = Scene(platforms=Mock(), robot=robot, motion_reference=NS(
                    motion_buffers={"mirror": buf}, get_init_reference_state=init))
                starts = t.draw(ids)
                starts.source.fill_(NATURAL)
                starts.source[t.up.nonzero()[1]] = starts.source[t.down.nonzero()[1]] = REF
                starts.loco_type[t.loco] = PLATFORM
                starts.loco_type[t.loco.nonzero()[0]] = GROUND
                with patch.object(t, "draw", return_value=starts):
                    self.old.reset_transition(NS(scene=scene, transition=t), ids)
                flat = t.loco & (starts.loco_type == GROUND)
                height = buf.terrain.top
                self.assertEqual(buf.terrain.thickness, .75)
                poses = scene["platforms"].write_object_pose_to_sim.call_args.args[0]
                self.assertEqual(poses.shape, (len(ids), 1, 7))
                z = poses[:, 0, 2] - origins[:, 2]
                torch.testing.assert_close(z[~flat]+.375, height[~flat])
                torch.testing.assert_close(z[flat], torch.full_like(z[flat], -2.))
                self.assertFalse(buf.terrain.shift[:, 2].any())
                torch.testing.assert_close(buf.edge_origin[:, 2], height)
                torch.testing.assert_close(t.support_z, origins[:, 2] + (t.down | (t.loco & ~flat)) * height)
                initial = robot.write_root_link_state_to_sim.call_args.args[0]
                rsi = starts.source == REF
                torch.testing.assert_close(initial[~rsi, 2], t.support_z[~rsi] + .7585)
                torch.testing.assert_close(initial[rsi, :3], ref.base_pos_w[rsi])
                torch.testing.assert_close(initial[rsi, 7:10], ref.base_lin_vel_w[rsi])
                q, qd = robot.write_joint_state_to_sim.call_args.args
                torch.testing.assert_close(q[rsi], ref.joint_pos[rsi])
                torch.testing.assert_close(qd[rsi], ref.joint_vel[rsi])
                changed = t.up.nonzero(as_tuple=True)[0][:2]
                keep = ~torch.isin(ids, changed)
                before = height.clone()
                buf.reset(changed, torch.ones_like(t.loco))
                torch.testing.assert_close(buf.terrain.top[keep], before[keep])
