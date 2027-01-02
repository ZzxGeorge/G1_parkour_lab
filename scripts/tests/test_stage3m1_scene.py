"""Stage 3M.1 CPU integration. Real motion banks/command manager, synthetic physics."""
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.tests import test_stage2m1_scene as mixed, test_v33a1_commands as yaw
from scripts.tests.test_depth_timing import load
from instinct_rl.composable_parkour.contacts import BODIES
from instinct_rl.composable_parkour.height_stage2 import STUDENT_SCHEMA
from instinct_rl.composable_parkour.stage3m1_config import FRACTIONS, configure_play, configure_stage3m1, layout
from instinct_rl.composable_parkour.stage3m1_rewards import AlignRates, step_reward
from instinct_rl.composable_parkour.stage3m1_step import StepPPOSettings
from instinct_rl.composable_parkour.step35_motion import reference_config


base = mixed.c2.base
BALANCED = (.30, .175, .175, .175, .175)


def modules():
    old = mixed.adapter()
    yaw.GroundStartsTests.setUpClass()
    velocity = yaw.GroundStartsTests.module.V32CommandsCfg.base_velocity
    transition = base.transition_module(base._load_buffer()[1])
    with patch.dict(sys.modules, {
        "isaaclab.managers": NS(ObservationTermCfg=NS, EventTermCfg=NS, TerminationTermCfg=NS),
        "isaaclab.utils": NS(configclass=lambda c: c),
        "mix.composable_height_cfg": NS(ScalarGroupCfg=NS),
        "mix.composable_stage2m1_cfg": old,
        "mix.composable_v3_cfg": NS(V3ObservationsCfg=object),
        "mix.composable_transition_cfg": transition,
        "mix.composable_v33a1_velocity": NS(V33A1Velocity=velocity.class_type),
        "mix.composable_v33c2_cfg": old, "mix.mirror_teacher_cfg": old, "mix.step35_buffer": old,
    }):
        module = load("mix.composable_stage3m1_cfg", Path(old.__file__).with_name("composable_stage3m1_cfg.py"))
    return module, velocity


def config(module, fractions=FRACTIONS):
    cfg = mixed.config(module)
    cfg.task_fractions = fractions
    cfg.step = StepPPOSettings()
    cfg.scene.num_envs = 2048
    cfg.transition.fixed_levels = cfg.v3.height.fixed_levels = cfg.v3.size.fixed_levels = (2, 2)
    return cfg


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.velocity = modules()

    def test_checkpoint_layout_and_policy_contract(self):
        for fractions in (FRACTIONS, BALANCED, (0., 0., 0., .5, .5)):
            result = layout(2048, fractions)
            self.assertEqual(sum(result["counts"]), 2048)
            self.assertTrue(all(abs(2048*f-n) <= 1 for f, n in zip(fractions, result["counts"])))
        for fractions in ((1., 0.), (.1,)*5, (1., -.5, 0, .5, 0)):
            with self.assertRaises(ValueError):
                layout(2048, fractions)
        cfg = config(self.m)
        env = base.environment_options(cfg)
        common = dict(student_obs_dim=995, student_obs_schema=STUDENT_SCHEMA)
        old = dict(step35_config=reference_config(cfg.step35_teacher), step=asdict(mixed.StepSettings()),
                   c2={k:env[k] for k in ("v3", "transition")}, task_fractions=(.4,.15,.15,.15,.15),
                   coordinate_frame="edge", legacy_link_velocity=False)
        with tempfile.TemporaryDirectory() as temp:
            init, c2, latest, ik = (Path(temp)/f for f in ("2m.pt", "c2.pt", "3m.pt", "ik.npz"))
            ik.touch()
            source = dict(stage2m1_version=1, stage2m1_teachers=dict(c2=str(c2)), stage2m1_config=old, **common)
            torch.save(source, init)
            opts = dict(replay_capacity=512, learning_rate=2.e-5)
            contract = {"rewards": {"track_lin_vel_xy_exp": {"weight": 1.5}}}
            torch.save(dict(stage3_v33c2_version=1, joint_config=dict(env=env, algorithm=opts),
                            fusion_contract=contract), c2)
            for i, expected in enumerate((FRACTIONS, BALANCED, BALANCED, FRACTIONS)):
                cfg = config(self.m, BALANCED if i == 1 else FRACTIONS)
                algo = NS(learning_rate=1.e-5, critic_warmup_iterations=1, replay_capacity=8)
                agent = NS(algorithm=algo, init_checkpoint=str(init))
                cfg.v3.reference.ik_path = str(ik)
                overrides = ["env.v3.reference.ik_path=x"] if not i else []
                if i in (1, 3):
                    overrides.append("env.task_fractions=" + str(list(expected)))
                configure_stage3m1(cfg, agent, resume=latest if i else None, overrides=overrides)
                self.assertEqual(cfg.task_fractions, expected)
                self.assertEqual(cfg.step.source_fractions, (.15, .15, .70))
                self.assertEqual(algo.learning_rate, 1.e-5)
                self.assertEqual(algo.replay_capacity, 512)
                self.assertEqual(cfg.v3.reference.ik_path, str(ik.resolve()))
                if i == 0:
                    init.unlink()
                    c2.unlink()
                state = dict(stage3m1_version=1, stage3m1_settings=algo.training_settings,
                             stage3m1_sources=dict(init=str(init), c2=str(c2)), fusion_contract=contract,
                             critic_warmup_state=dict(completed=1), joint_config=dict(env=base.environment_options(cfg),
                             algorithm=dict(opts, learning_rate=algo.learning_rate)), **common)
                torch.save(state, latest)
        for state in (state, source):
            cfg = config(self.m)
            configure_play(cfg, state)
            self.assertTrue(cfg.step.evaluation)
            self.assertEqual(cfg.step.source_fractions, (.15, .15, .70))

    def build(self, fractions=FRACTIONS, cases=(), n=40):
        torch.manual_seed(13)
        m = self.m
        ids = torch.arange(n)
        view = NS(shared_metatype=NS(dof_names=base.G1_JOINT_ORDER), get_dof_limits=lambda: torch.zeros(1, 29, 2))
        buf = m.Stage3M1Buffer(m.Stage2M1BufferCfg(task_fractions=fractions, eval_cases=cases), view,
                               base.LINKS, None, torch.device("cpu"))
        buf.cache = mixed.c2.TrainingTests.cache
        buf.set_env_ids_assignments(slice(0, n))
        cfg = config(m, fractions)
        cfg.evaluation = cfg.step.evaluation = bool(cases)
        if cases or not Path(cfg.v3.reference.ik_path).is_file():
            cfg.v3.reference.up_mode = "support_linear"
        origins = torch.rand(n, 3)
        q = torch.zeros(n, 29)
        root = torch.zeros(n, 13)
        root[:, 2:4] = torch.tensor([.775, 1.])
        data = NS(heading_w=torch.zeros(n), root_link_pos_w=origins.clone(), root_com_vel_w=torch.zeros(n, 6),
                  joint_pos=q.clone(), default_root_state=root, default_joint_pos=q, default_joint_vel=q.clone(),
                  root_lin_vel_b=origins*0., body_link_pos_w=origins[:, None].expand(-1,len(BODIES),-1),
                  body_link_quat_w=root[:, None, 3:7].expand(-1,len(BODIES),-1),
                  body_link_lin_vel_w=torch.zeros(n, len(BODIES), 3), root_link_quat_w=root[:, 3:7],
                  root_link_lin_vel_w=origins*0.)
        robot = Mock(body_names=list(BODIES) + list(m.ENDPOINT_BODIES), data=data)
        state = mixed.c2.TrainingTests.data.MotionReferenceState.make_empty(n, 29)

        def initial(rows):
            buf.fill_init_reference_state(rows, origins, state)
            return state[rows]

        class Scene(dict):
            env_origins = origins
            sensors = {"contact_forces": NS(data=NS(net_forces_w=torch.zeros(n, len(BODIES), 3)))}

        env = NS(cfg=cfg, step_dt=.02, device="cpu", num_envs=n, extras={}, common_step_counter=0)
        env.scene = Scene(robot=robot, platforms=Mock(),
                          motion_reference=NS(motion_buffers={"mirror":buf}, get_init_reference_state=initial))
        members = torch.arange(len(BODIES))
        env.geometry = NS(limits=base.Trial([1]).task.limits, bodies=members, sensors=members)
        stage = env.transition = m.ComposableStage3M1Env._make_transition(env, buf)
        buf.reset(ids, torch.zeros(n, dtype=torch.bool))
        m.reset_stage3m1(env, ids)
        vel = base.velocity.ComposableVelocityCfg()
        vars(vel).update(vars(self.velocity))
        term = m.Stage3M1Velocity(vel, env)
        term.reset()
        stage.walk = lambda z, first, progress, **kw: base.rates(z, first, progress)
        return env, term

    def tick(self, env, term):
        stage = env.transition
        trial = base.Trial(stage.group.clamp_max(2).tolist())
        trial.s.unloaded.fill_(True)
        trial.s.knees = trial.s.wrists = trial.s.feet
        trial.s.gravity[:, 2] = -1
        cmd = term.vel_command_b
        with patch.object(self.m, "transition_measurement", return_value=(
                trial.s, stage.buffer.terrain.top, trial.yaw, cmd, cmd, (trial.z,)*3)):
            self.m.outcome(env)
        term._env.common_step_counter += 1
        term.compute(.02)

    @torch.inference_mode()
    def test_mixed_and_empty_groups(self):
        for fractions in (FRACTIONS, (1.,0.,0.,0.,0.), (0.,0.,0.,.5,.5)):
            env, term = self.build(fractions)
            s = env.transition
            k = s.offset
            self.assertEqual(s.group.bincount(minlength=5).tolist(), list(layout(40, fractions)["counts"]))
            self.assertEqual(len(s.c2.group), k)
            self.assertEqual(self.m.privileged(env).shape, (40, 16))
            self.assertEqual(self.m.decision(env).shape, (40, 5))
            self.assertEqual(len(s.buffer.terrain.slots), 23)
            term._publish(slice(None))
            self.tick(env, term)
            if s.step is not None:
                self.assertFalse(s.keep[k:, 1].any())
                self.assertTrue((s.step.tick == 1).all())
                torch.testing.assert_close(s.support_z[k:], s.step.support_z)
            torch.testing.assert_close(s.reward[:k], s.c2.reward)
            self.assertTrue(torch.isfinite(s.reward).all())
            log = s.metrics()
            if k:
                self.assertEqual(log["V32/commands/sent_count"], s.loco.sum())
            if s.step is not None:
                self.assertEqual(sum(x for key, x in log.items()
                                     if key.startswith("Stage3M1/Step35/") and key.endswith("/starts")), 40-k)

    @torch.inference_mode()
    def test_unchanged_c2_prefix_and_step_statistics(self):
        # With the same plan and physical input, compare against a standalone
        # C.2 advance, including its drift rate, tracking and completion events.
        env, term = self.build()
        stage = env.transition
        c, n = stage.c2, stage.offset
        ids = torch.arange(n)
        old = self.m.V33C2State(c.buffer, env.cfg, c.dt, c.limits, c.origin_z, c.robot_data, c.joint_config)
        old.walk = stage.walk
        starts = c.draw(ids)
        trial = base.Trial(stage.group.tolist()[:n])
        trial.s.unloaded.fill_(True)
        trial.s.knees = trial.s.wrists = trial.s.feet
        trial.s.gravity[:, 2] = -1
        cmd = term.vel_command_b[:n]
        for state in (old, c):
            torch.manual_seed(2)
            state.reset(ids, starts, trial.s.root, trial.yaw)
            state.begin_action(cmd)
        old.advance(trial.s, stage.buffer.terrain.top[:n], trial.yaw, cmd, cmd, (trial.z,)*3)
        self.tick(env, term)
        torch.testing.assert_close(stage.reward[:n], old.reward)
        torch.testing.assert_close(c.done, old.done)
        torch.testing.assert_close(c.recovered, old.recovered)
        # Start a separate, known terminal cohort for the denominator test.
        stage.monitor = type(stage.monitor)()
        row = stage.outgoing
        row["start_source"].fill_(2)
        row["attempt"].fill_(True)
        row["attempt"][0] = False
        row["recovered"].zero_()
        row["recovered"][1] = True
        stage.monitor.record(stage.step.down, torch.ones_like(stage.step.down), row)
        log = stage.monitor.finish()
        p = "Stage3M1/Step35/up/Natural/"
        self.assertEqual(log[p+"attempts"], 7)
        self.assertEqual(log[p+"cancel_plans"], 1)
        self.assertAlmostEqual(log[p+"last500_recovery"], 1/7)

    @torch.inference_mode()
    def test_rsi_restore_local_reset_and_play(self):
        env, term = self.build()
        self.tick(env, term)
        s = env.transition
        s.step.rsi.visits.fill_(12.)
        s.monitor.windows[0] = torch.ones(4)
        saved = s.state_dict()
        ids = torch.tensor([2, 25])
        s.buffer.reset(ids, torch.zeros(40, dtype=torch.bool))
        self.m.reset_stage3m1(env, ids)
        term.reset(ids)
        self.assertEqual(s.generation.sum(), 42)
        self.assertEqual(s.step.tick.sum(), 15)
        for fractions in (FRACTIONS, BALANCED):
            env, _ = self.build(fractions)
            fresh = env.transition
            fresh.load_state_dict(saved)
            self.assertTrue((fresh.step.rsi.visits == 12.).all())
            self.assertEqual(len(fresh.monitor.windows[0]), 4 if fractions == FRACTIONS else 0)
            self.assertFalse(fresh.step.tick.any())
        for cases in (("loco_forward","climb58_up","climb58_down","step35_up_original","step35_down_turn"),
                      ("step35_down_natural",), ("climb58_up",)):
            env, term = self.build(cases=cases)
            self.tick(env, term)
            self.assertEqual(env.extras["stage3m1"]["completed"].shape, (40,))

    def test_align_weighting_and_event_units(self):
        heading = torch.tensor([0.,0.,0.,torch.pi/2])
        v = torch.tensor([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]])
        adjust = AlignRates(1, torch.ones(4), heading, v, torch.zeros_like(v), aux_contacts=torch.ones(4))
        params = dict(narrow_std=.35, broad_std=.5)
        rate = adjust("track_lin_vel_xy_exp", params, torch.ones(5))
        self.assertEqual(rate[0], 1.)
        torch.testing.assert_close(rate[1], rate[4])
        torch.testing.assert_close(rate[2], rate[3])
        self.assertGreater(rate[1], rate[2])
        self.assertEqual(adjust("feet_slide", {}, torch.ones(5)).sum(), 5)
        torch.testing.assert_close(adjust("undesired_contacts", {}, torch.full((5,), 2.)),
                                   torch.tensor([2.,1.,1.,1.,1.]))
        self.assertEqual(adjust("moving_swing_clearance", {}, torch.ones(5)).sum(), 1)
        row = dict(walking=torch.tensor([True,False,False,False]), tracking=torch.tensor([0.,1.,1.,0.]),
                   recover=torch.tensor([False,True,True,False]), failed=torch.tensor([False,False,True,False]))
        cfg = config(self.m)
        result = step_reward(row, torch.ones(4), (torch.zeros(4),)*3, cfg.transition.rewards, cfg.v3, .02)
        torch.testing.assert_close(result, torch.tensor([.014,1.03,-.97,0.]))
