"""Joint manager, pre-reset gates, reward accounting and reconstructions without Kit."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts.tests.test_transition_env import ROOT, BODIES, G1_JOINT_ORDER, LINKS, _load_buffer, transition_module
from scripts.tests.test_transition_stage3 import Trial
from instinct_rl.composable_parkour.erem import EremCfg
from instinct_rl.composable_parkour.joint_config import configure_joint, environment_options
from instinct_rl.composable_parkour.joint_gait import GaitCfg, GaitMonitor
from instinct_rl.composable_parkour.joint_stage3 import JointTransitionState
from instinct_rl.composable_parkour.transition_match import EntryMatchCfg
from instinct_rl.composable_parkour.transition_sampling import (
    DOWN, EDGE, GROUND, LOCO, NATURAL, PLATFORM, REF, UP, TransitionSettings, fixed_groups,
)


def settings(**overrides):
    cfg = NS(transition=TransitionSettings(), erem=EremCfg(), gait=GaitCfg(),
             entry_match=EntryMatchCfg(), entry_match_enabled=True, fusion_loco_rewards_enabled=True,
             group_fractions=(.35, .30, .35),
             scene=NS(motion_reference=NS(motion_buffers={"mirror": NS()})))
    vars(cfg).update(overrides)
    return cfg


def rates(z, first, progress):
    one = torch.ones_like(z)
    return one * 2., dict(slide=one*.1, spin=one*.2, loaded=one.bool(), clearance=one*.05,
                          tilt=one*8, low_speed=one.bool(), low_flight=one*0.)


def joint_trial(fusion=True):
    a = Trial([LOCO, LOCO, LOCO, UP, UP, DOWN], source=[NATURAL]*4 + [REF, NATURAL])
    a.s.unloaded.fill_(True)
    cfg = settings(fusion_loco_rewards_enabled=fusion, erem=EremCfg(enabled=False))
    buf = NS(sample_group=a.task.group, terrain=NS(top=a.top))
    a.start = a.start._replace(loco_type=torch.tensor([GROUND, PLATFORM, EDGE, 0, 0, 0]))
    stage = JointTransitionState(buf, cfg, .02, a.task.limits, a.z + 2., None, environment_options(cfg))
    stage.walk = rates
    a.task = stage
    stage.reset(a.ids, a.start, a.s.root, a.yaw)
    a.s.top_load[[1, 2, 5]] = 120.
    a.s.ground_load[[0, 3, 4]] = 120.
    return a


def descent_trial(joint=True):
    a = Trial([DOWN])
    if joint:
        cfg = settings(erem=EremCfg(enabled=False))
        buf = NS(sample_group=a.task.group, terrain=NS(top=a.top))
        a.task = JointTransitionState(buf, cfg, .02, a.task.limits, a.z, None, environment_options(cfg))
        a.task.walk = rates
        a.task.reset(a.ids, a.start, a.s.root, a.yaw)
    a.s.root[:, 0] = -.45
    a.s.top_load[:, 1] = 200.
    a.s.feet[:, 0, 0] = .1
    a.s.velocity[:, 0] = 1.65
    a.step()  # establish real upper support before any exit
    a.task.metrics()
    return a


def descent_rewards(trial):
    trial.step()
    stats = trial.task.metrics()
    return tuple(float(stats["Transition/reward/" + key]) for key in ("exit", "land"))


class JointStageTests(unittest.TestCase):
    @torch.inference_mode()
    def test_loco_nonwalking_keeps_penalties_without_tracking_or_amp(self):
        a = joint_trial()
        t, s = a.task, a.s

        def walk(z, first, progress):
            # Positive velocity tracking plus an independent physical cost.
            return 2. * progress - .5, rates(z, first, progress)[1]

        t.walk = walk
        s.unloaded[0] = False  # flat ground has no hand_top or knee_top
        s.hand_top[1, 0] = True
        s.knee_top[2, 1] = True
        a.step()
        torch.testing.assert_close(t.reward[:3], torch.full((3,), -.5 * .7 * .02))
        self.assertFalse(t.amp_gate[:3].any() or t.keep[:3].any())
        s.unloaded.fill_(True)
        s.hand_top.zero_()
        s.knee_top.zero_()
        s.ground_load[0, 0] = s.top_load[1, 0] = 0.  # ordinary single support
        cmd = t.skill_command()
        cmd[:3] = torch.tensor([[0., .4, 0.], [0., 0., 1.], [-.4, 0., 0.]])
        t.advance(s, a.top, a.yaw, cmd, cmd, a.z, ~t.loco, (a.z, a.z, a.z))
        torch.testing.assert_close(t.reward[:3], torch.full((3,), 1.5 * .7 * .02))
        self.assertEqual(t.amp_gate[:3].tolist(), [1., 1., 1.])
        self.assertEqual(t.keep[:3, 0].tolist(), [1., 1., 0.])
        off = joint_trial(False)
        off.s.unloaded[0] = False
        off.step()
        self.assertEqual(off.task.reward[0], 0.)

    @torch.inference_mode()
    def test_controlled_descent_pays_once_in_either_order(self):
        for order in ("cross", "land", "both"):
            with self.subTest(order=order):
                a = descent_trial()
                if order == "cross":
                    a.s.root[:, 0] = .1
                    self.assertEqual(descent_rewards(a), (.25, 0.))
                    a.s.ground_load[:, 0] = 150.
                    self.assertEqual(descent_rewards(a), (0., .75))
                else:
                    a.s.ground_load[:, 0] = 150.
                    if order == "land":
                        self.assertEqual(descent_rewards(a), (0., 0.))
                        self.assertTrue(a.task.reached.item())
                        a.s.ground_load.zero_()  # the first landing remains latched
                    a.s.root[:, 0] = .1
                    self.assertEqual(descent_rewards(a), (.25, .75))
                a.s.ground_load[:, 0] = 150.
                self.assertEqual(descent_rewards(a), (0., 0.))

    @torch.inference_mode()
    def test_uncontrolled_descent_and_v1_control(self):
        for case in ("overspeed", "unsupported", "long_flight", "v1"):
            with self.subTest(case=case):
                a = descent_trial(joint=case != "v1")
                if case == "unsupported":
                    a.s.top_load.zero_()
                elif case == "long_flight":
                    a.s.toe_x[:, 0] = .1
                    a.step()  # valid swing while the other foot is still supporting
                    a.s.top_load.zero_()
                    for _ in range(18):
                        a.step()
                    self.assertTrue(a.task.jumped.item())
                    a.task.metrics()
                else:
                    a.s.velocity[:, 0] = 1.66
                a.s.root[:, 0] = .1
                self.assertEqual(descent_rewards(a), (.25 if case == "v1" else 0., 0.))
                a.s.velocity.zero_()
                a.s.ground_load[:, 0] = 150.
                self.assertEqual(descent_rewards(a), (0., .75 if case == "v1" else 0.))
                self.assertTrue(a.task.crossed.item() and a.task.reached.item())

    @torch.inference_mode()
    def test_gates_mixing_support_and_release(self):
        a = joint_trial()
        s, t = a.s, a.task
        a.step()
        torch.testing.assert_close(t.reward, a.z + .7 * .02 * 2.)
        self.assertEqual(t.keep[:, 0].tolist(), [1, 1, 0, 1, 0, 1])
        self.assertEqual(t.keep[:, 1].tolist(), [0, 0, 0, 0, 1, 0])
        torch.testing.assert_close(t.support_z, 2. + a.top * torch.tensor([0., 1., 1., 0., 0., 1.]))
        self.assertEqual(t.amp_progress.tolist(), [1, 1, 1, 0, 0, 0])
        s.root[3:, 0] = torch.tensor([-.55, -.55, -.425])
        a.step(.4)
        torch.testing.assert_close(t.g[3:], torch.full((3,), .5))
        self.assertFalse(t.keep[3:].any())
        s.root[3:, 0] = -.74
        a.step(.4)
        torch.testing.assert_close(t.g[3:], torch.full((3,), .5))
        s.hand_top[3:5, 0] = True
        s.unloaded[3:5] = False
        s.toe_x[5, 0], s.top_load[5, 0] = .1, 0.
        a.step()
        self.assertFalse(t.g[3:].any())
        self.assertAlmostEqual(float(t.reward[3]), .5 - .003, places=5)
        self.assertTrue(t.keep[4, 1])
        s.top_load[3:5, 0] = 200.
        a.step()
        self.assertTrue(t.mixed[3:5].all())
        self.assertFalse(t.keep[3:].any())
        s.root[3:5, 0], s.root[3:5, 2] = .5, .76
        s.ground_load[3:5] = 0.
        s.top_load[3:5] = 120.
        s.hand_top.zero_()
        s.unloaded.fill_(True)
        for _ in range(3):
            a.step()
        self.assertTrue(t.recovered[3:5].all())
        self.assertAlmostEqual(float(t.support_z[3]), 2.585843, places=5)
        self.assertFalse(t.g[3:5].any())
        a.step()
        self.assertGreater(t.g[3], 0.)
        self.assertEqual(t.amp_gate[3], 0.)
        for _ in range(19):
            a.step()
        self.assertEqual(t.g[3], 1.)
        self.assertEqual(t.amp_gate[3], 1.)
        self.assertEqual(t.keep[3].tolist(), [0., 0.])  # 0.50 m from the entry edge
        s.root[3:5, 0] = .60
        a.step()
        self.assertEqual(t.keep[3].tolist(), [1., 0.])
        self.assertFalse((t.keep.sum(1) > 1).any())

    @torch.inference_mode()
    def test_disabled_control_matches_v1_and_unexpected_exit(self):
        a = joint_trial(False)
        b = Trial(a.task.group.tolist())
        b.task.reset(a.ids, a.start, a.s.root, a.yaw)
        b.s = a.s
        a.s.root[2, 0] = .01
        a.s.root[3:, 0] = -.5
        for trial in (a, b):
            trial.step(.6)
        self.assertTrue(a.task.done[2])
        torch.testing.assert_close(a.task.reward, b.task.reward)
        torch.testing.assert_close(a.task.phase, b.task.phase)
        torch.testing.assert_close(a.task.skill_command(), b.task.skill_command())

    def test_gait_baseline_and_paired_windows(self):
        gait = GaitMonitor(GaitCfg(), "cpu")
        cmd = torch.tensor([[.4, 0., 0.], [-.5, 0., 0.], [0., -.4, 0.], [0., 0., 1.]])
        z = torch.zeros(4)
        _, signals = rates(z, z, z)

        def record(slide):
            signals["slide"].fill_(slide)
            gait.record(~z.bool(), cmd, z, z, signals, z.bool(), z.bool())

        record(.8)
        gait.finish(True, 51, False)
        record(.1)
        metrics = gait.finish(True, 1, False)
        self.assertAlmostEqual(float(metrics["Transition/balance/baseline_slide"]), .1)
        self.assertAlmostEqual(metrics["Transition/gait/pivot/spin_rad_s"], .2)
        self.assertEqual(metrics["Transition/gait/backward/samples"], 1)
        self.assertNotIn("Transition/gait/side/fall_rate", metrics)
        record(.12)
        gait.finish(False, 0, True)
        self.assertTrue(gait.passed)
        record(.16)
        gait.finish(False, 0, False)
        restored = GaitMonitor(GaitCfg(), "cpu")
        restored.load_state_dict(gait.state_dict())
        restored.finish(False, 0, True)
        self.assertFalse(restored.passed)

    def test_config_restored_before_scene_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pt"
            contract = {"rewards": {"feet_slide": {"weight": -.30}}}
            torch.save({"fusion_contract": contract}, path)
            cfg = settings(group_fractions=(.2, .35, .45), erem=EremCfg(enabled=False, history_steps=1))
            agent = NS(algorithm=NS(fusion_checkpoint=str(path), walk_teacher="stage2",
                                    group_adv_norm=False, loco_amp_enabled=True))
            configure_joint(cfg, agent)
            opts = dict(env=environment_options(cfg), algorithm=dict(walk_teacher="stage2", group_adv_norm=False,
                                                                   loco_amp_enabled=True))
            saved = Path(tmp) / "joint.pt"
            torch.save(dict(stage3_joint_version=1, joint_config=opts, fusion_contract=contract), saved)
            fresh = settings()
            agent.algorithm = NS(fusion_checkpoint="absent.pt", walk_teacher="fusion",
                                 group_adv_norm=True, loco_amp_enabled=False)
            configure_joint(fresh, agent, saved)
            self.assertEqual(environment_options(fresh), opts["env"])
            self.assertEqual(fresh.fusion_rewards, contract["rewards"])
            self.assertEqual(fresh.scene.motion_reference.motion_buffers["mirror"].group_fractions, (.2, .35, .45))
            self.assertIsNone(agent.algorithm.fusion_checkpoint)
            self.assertEqual(agent.algorithm.walk_teacher, "stage2")
            self.assertFalse(agent.algorithm.group_adv_norm)
            self.assertTrue(agent.algorithm.loco_amp_enabled)
            self.assertEqual(fixed_groups(torch.arange(20), settings().group_fractions).bincount().tolist(), [7, 6, 7])

    def test_joint_adapter_event_and_clock(self):
        # Exercise the real v1 reset, outgoing state, and auxiliary group through the
        # joint environment. Only the external manager classes and physics are stubs.
        _, buffer = _load_buffer()
        v1 = transition_module(buffer)
        path = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/composable_joint_cfg.py"
        spec = spec_from_file_location("stage3.composable_joint_cfg", path)
        joint = module_from_spec(spec)
        with patch.dict(sys.modules, {
            "isaaclab.managers": NS(ObservationTermCfg=NS), "isaaclab.utils": NS(configclass=lambda cls: cls),
            "stage3.composable_transition_cfg": v1, "stage3.composable_height_cfg": NS(ScalarGroupCfg=NS),
            "stage3.joint_walk": NS(JointWalk=lambda *args: rates),
        }):
            spec.loader.exec_module(joint)
        n, ids = 20, torch.arange(20)
        view = NS(shared_metatype=NS(dof_names=G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = v1.TransitionBuffer(v1.TransitionBufferCfg(group_fractions=settings().group_fractions),
                                  view, LINKS, None, torch.device("cpu"))
        buf.enable_trajectories()
        buf.set_env_ids_assignments(slice(0, n))
        buf.reset(ids, torch.zeros(n, dtype=torch.bool))
        names = (*BODIES, "pelvis", "torso_link")
        data = NS(joint_pos=torch.zeros(n, 29), root_link_pos_w=torch.zeros(n, 3),
                  root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).expand(n, -1),
                  body_link_pos_w=torch.zeros(n, len(names), 3))

        class Scene(dict):
            env_origins = torch.zeros(n, 3)
            sensors = dict(contact_forces=NS(body_names=names), height_scanner=NS(data=NS(pos_w=torch.zeros(n, 3))))

        env = joint.ComposableJointEnv()
        env.num_envs, env.device, env.step_dt = n, "cpu", .02
        env.scene = Scene(robot=NS(body_names=names, data=data), motion_reference=NS(motion_buffers={"mirror": buf}))
        env.cfg = settings(fusion_rewards={})
        with patch.object(v1.ComposableHeightEnv, "load_managers"):
            env.load_managers()
        t = env.transition
        trial = Trial(buf.sample_group.tolist(), source=[REF if g else NATURAL for g in buf.sample_group])
        s = trial.s
        s.knees, s.wrists = s.feet, s.feet
        t.reset(ids, trial.start, s.root, trial.yaw)
        env.scene.sensors["height_scanner"].data.pos_w[:, 2] = t.support_z + .97
        obs = joint.joint_state(env)
        self.assertEqual(obs.shape, (n, 39))
        torch.testing.assert_close(obs[:, 35], torch.full((n,), .97))
        trial.task = t
        with torch.inference_mode():
            trial.step()
        torch.testing.assert_close(t.erem.index[~t.loco], buf.start_index[~t.loco]+1)
        self.assertFalse(t.erem.locked[t.loco].any())
        self.assertFalse(t.erem.weight.any())
        self.assertIn("Transition/erem/up/ref/steps", t.metrics())
        t.reset(ids[:2], type(trial.start)(*(x[:2] for x in trial.start)), s.root[:2], trial.yaw[:2])
        self.assertEqual(t.generation.tolist(), [2]*2 + [1]*(n-2))


if __name__ == "__main__":
    unittest.main()
