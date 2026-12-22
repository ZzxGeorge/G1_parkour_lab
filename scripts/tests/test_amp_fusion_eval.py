"""CPU tests for the shared AMP/Fusion comparison. No Isaac Sim or external weights."""

import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from scripts.instinct_rl import amp_fusion_eval as m
from scripts.instinct_rl import eval_amp_fusion as ev


def ideal(commands):
    """Perfect kinematics in a fixed world frame for straight-line tests."""
    shape = commands.shape[:2]
    return {
        "velocity": commands.copy(), "pose": np.cumsum(commands.astype(float) * m.DT, axis=0),
        "force_z": np.full((*shape, 2), 100.), "foot_speed": np.zeros((*shape, 2)),
        "foot_xy": np.zeros((*shape, 2, 2)), "torso_omega": np.zeros((*shape, 3)),
        "action_delta": np.zeros((*shape, 29)), "wrist_dq": np.zeros((*shape, 6)),
        **{key: np.zeros(shape, dtype=bool) for key in ("invalid", "mismatch", "done", "timeout")},
    }


def fixture(case, n=2):
    cmd, lengths = m.protocol(n)
    g = m.case_slice(case, n)
    return ideal(cmd[:lengths[g.start], g]), np.zeros((n, 3))


class FusionEvalTests(unittest.TestCase):
    def test_view_is_fixed_to_initial_heading_and_nominal_path(self):
        commands = np.zeros((400, 3))
        commands[100:, 0] = -.5
        initial = (2., 3., np.pi / 2)
        front, target = ev.camera(initial, commands, "front")
        side, other = ev.camera(initial, commands, "side")
        np.testing.assert_allclose(target, [2., 1.5, .8])
        np.testing.assert_allclose(target, other)
        self.assertGreater(front[1], target[1])
        self.assertAlmostEqual(front[0], target[0])
        self.assertAlmostEqual(side[1], target[1])
        self.assertLess(side[0], target[0])

    def test_all_cases_and_matched_comparison(self):
        cmds, lengths = m.protocol(2)
        self.assertEqual(cmds.shape, (650, 56, 3))
        self.assertFalse(cmds[:100].any())
        np.testing.assert_array_equal(cmds[:, ::2], cmds[:, 1::2])
        initial = np.zeros((cmds.shape[1], 3))
        frames = ideal(cmds)
        cases, valid = ev.summarize_cases(frames, initial, 2, lengths)
        self.assertEqual(valid.sum(), lengths.sum())
        for name in (*m.PRIMARY, *m.FORWARD_CHECKS, "brake_left", "brake_right", "forward_to_backward"):
            self.assertEqual(cases[name]["successes"], 2)
        self.assertEqual(cases["forward_1.5"]["segments"][1]["naturalness"]["command_mode"], "run")
        self.assertFalse(valid[-1, m.case_slice("stand", 2)].any())
        base = {"protocol": ev.PROTOCOL, "task": ev.AMP, "cases": cases, "checkpoint": "base.pt",
                "seed": 42, "replicas": 2, "initial_state_sha256": "a", "dynamics_sha256": "c", "commands_sha256": "b",
                "debounce_samples": 2, "contact_threshold_n": m.CONTACT_N, "screen": asdict(m.Screen())}
        other = json.loads(json.dumps(dict(base, task=ev.FUSION), allow_nan=False))
        other["cases"]["forward_0.5"]["fall_rate"] = .5
        diff = ev.comparison(other, base)["fusion_minus_amp"]["forward_0.5"]
        self.assertEqual(diff["fall_rate"], .5)
        self.assertEqual(diff["vxy_rmse"], 0)
        self.assertIsNone(diff["synchronous_landing_fraction"])
        for field in ("seed", "replicas", "initial_state_sha256", "dynamics_sha256", "screen", "commands_sha256"):
            with self.assertRaisesRegex(ValueError, field):
                ev.comparison(other, {**base, field: "different"})
        frames["mismatch"][100, 0] = True
        with self.assertRaisesRegex(ValueError, "command|Command"):
            ev.summarize_cases(frames, initial, 2, lengths)

    def test_output_npz_excludes_autoreset_and_refuses_overwrite(self):
        cmds, lengths = m.protocol(1)
        trace = ideal(cmds)
        trace["done"][101:, 0] = True
        trace["pose"][101:, 0] = 1000.
        initial = np.zeros((cmds.shape[1], 3))
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO) as console:
            root = Path(directory)
            args = argparse.Namespace(output=root / "report.json", trace=root / "trace.npz", checkpoint="model_20.pt",
                                      task=ev.AMP, seed=42, replicas=1, baseline_report=None, screen=m.Screen())
            params = (args, {}, [], "dynamics", "digest", cmds, lengths, initial, trace)
            ev.write_results(*params)
            self.assertIn("forward_0.5", console.getvalue())
            report = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertIsNone(report["style"])
            self.assertEqual(report["weak_direction_min_success_rate"], 1.)
            with np.load(args.trace, allow_pickle=False) as data:
                self.assertEqual(data["done"][:, 0].sum(), 1)
                self.assertEqual(data["valid"][:, 0].sum(), 101)
                self.assertFalse(data["pose"][101:, 0].any())
                self.assertEqual(data["case_names"][0], next(iter(m.CASES)))
            with self.assertRaises(FileExistsError):
                ev.write_results(*params)

    def test_timeout_invalid_and_post_reset_truncation(self):
        name = "backward_0.5"
        trace, initial = fixture(name, 4)
        trace["done"][77, 0] = True
        trace["timeout"][100, 1] = True  # Censor even if the wrapper omits done.
        trace["wrist_dq"][104, 2] = np.nan
        trace["velocity"][78:, 0] = np.nan
        trace["done"][114:, :3] = True
        report, valid = m.summarize(name, trace, initial)
        self.assertEqual(report["valid_steps_per_replica"], [77, 100, 104, 400])
        self.assertFalse(valid[104:, :3].any())
        self.assertEqual(report["warmup_failures"], 1)
        self.assertEqual(report["invalid_replicas"], 1)
        self.assertEqual(report["fall_rate"], .25)
        self.assertEqual(report["timeout_rate"], .25)
        self.assertEqual(report["success_rate"], .25)
        self.assertEqual(report["segments"][1]["start_failures"], 3)
        self.assertEqual(report["segments"][1]["steady"]["vxy_rmse"], 0)
        trace["done"][0, :] = True
        report, valid = m.summarize(name, trace, initial)
        self.assertFalse(valid.any())
        self.assertIsNone(report["segments"][1]["steady_signed_mps"])
        json.dumps(report, allow_nan=False)

    def test_heading_projection_latency_and_screen(self):
        case = "backward_0.5"
        trace, initial = fixture(case, 4)
        trace["velocity"][100:110, 0, 0] = 0.
        trace["velocity"][100:, 1, 0] = .5
        trace["velocity"][100:, 2, 1] = .11
        trace["velocity"][100:, 3] = [-.35, .1, 0.]
        # Face +Y and displace in world -Y. In the body frame this is backward.
        initial[:, 2] = np.pi / 2
        trace["pose"][:, :, 2] = np.pi / 2
        trace["pose"][:, :, 1] = trace["pose"][:, :, 0]
        trace["pose"][:, :, 0] = 0.
        segment = m.summarize(case, trace, initial)[0]["segments"][1]
        self.assertEqual(segment["successes"], 2)  # Include the float32 boundary values.
        self.assertEqual(segment["start_failures"], 1)
        self.assertAlmostEqual(segment["first_s_along_m"], (.4 - .5 + .5 + .35) / 4)
        self.assertAlmostEqual(segment["world_along_m"], 3.)
        # Replica 0 crosses at sample 18, replicas 2 and 3 at sample 15.
        self.assertAlmostEqual(segment["start_latency_s"]["mean"], (18 + 15 + 15) * .02 / 3)
        strict = m.Screen(max_abs_cross_mps=.05)
        self.assertEqual(m.summarize(case, trace, initial, strict)[0]["successes"], 1)
        with self.assertRaises(ValueError):
            m.Screen(min_success_rate=1.5)

    def test_reversal_uses_previous_support_and_empty_group(self):
        name = "left_to_right"
        trace, initial = fixture(name, 4)
        trace["force_z"][200:300] = [[15, 0], [0, 25], [14, 25], [0, 0]]
        trace["force_z"][299, 0] = [0, 25]  # Causal debounce ignores this transient.
        trace["velocity"][300:, 1] = [0, .4, 0]
        groups = m.summarize(name, trace, initial)[0]["segments"][2]["pre_switch_support"]
        self.assertEqual([groups[k]["n"] for k in m.SUPPORT], [1, 1, 1, 1])
        self.assertEqual(groups["right"]["success_rate"], 0.)
        trace["done"][299, 3] = True
        groups = m.summarize(name, trace, initial)[0]["segments"][2]["pre_switch_support"]
        self.assertEqual(groups["air"]["n"], 0)
        self.assertIsNone(groups["air"]["success_rate"])

    def test_brake_entire_interval_drift_and_prior_speed(self):
        case = "brake_left"
        trace, initial = fixture(case, 3)
        trace["velocity"][300:305, 0, 0] = .75
        trace["velocity"][390:400, 0, 0] = .5  # Drift AFTER detection still counts for overshoot.
        trace["velocity"][100:300, 1, 0] = 0.  # Cannot brake if never moving.
        trace["velocity"][300:400, 2, 2] = np.tile([.3, -.3], 50)
        trace["pose"] = np.cumsum(trace["velocity"] * m.DT, axis=0, dtype=float)
        results = m.summarize(case, trace, initial)[0]["segments"]
        brake = results[2]["brake"]
        self.assertEqual(brake["moving_at_entry"], 2)
        self.assertEqual(brake["failures"], 2)
        self.assertAlmostEqual(brake["overshoot_m"]["mean"], .175 / 3)
        self.assertAlmostEqual(brake["post_stop_drift_m"], .1)
        self.assertAlmostEqual(brake["distance_until_settled_m"], .075)
        self.assertAlmostEqual(brake["settle_time_s"]["mean"], .38)
        self.assertEqual(results[-1]["brake"]["settled"], 3)

    def test_wrap_debounce_synchronous_landing_and_alternation(self):
        name = "back_turn90_left"
        trace, initial = fixture(name, 1)
        initial[:, 2] = 3.
        trace["pose"][..., 2] = (trace["pose"][..., 2] + 3. + np.pi) % (2 * np.pi) - np.pi
        contact = trace["force_z"]
        contact[110:120] = 0
        contact[130] = 0
        contact[140:150, :, 0] = 0
        contact[165:175, :, 1] = 0
        trace["foot_xy"][176, 0, 1, 0] = .3
        trace["torso_omega"][100:, 0] = [3., 4., 0.]
        trace["wrist_dq"][100:] = 2.
        stages = m.summarize(name, trace, initial)[0]["segments"]
        self.assertLess(stages[2]["heading_mae_rad"], 1e-5)
        nat = stages[1]["naturalness"]
        self.assertEqual(nat["synchronous_landings"], 1)
        self.assertEqual(nat["synchronous_landing_fraction"], 1/3)
        self.assertEqual(nat["cadence_hz"]["median"], 2.)
        self.assertEqual(nat["opposite_foot_touchdown_distance_m"]["mean"], .3)
        self.assertAlmostEqual(nat["step_length_m"]["mean"], -.3 * np.cos(3.))
        self.assertEqual(nat["air_fraction"], 10/150)
        self.assertEqual(nat["raw_air_fraction"], 11/150)
        self.assertEqual(nat["torso_angular_speed_rms_rad_s"], 5.)
        self.assertEqual(nat["wrist_joint_speed_rms_rad_s"], 2.)

    def test_exact_play_checkpoint_uses_inference_tensors_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_20.pt"
            agent = ckpt.parent / "params" / "agent.yaml"
            agent.parent.mkdir()
            actor, normalizer = torch.nn.Linear(368, 29), torch.nn.Linear(368, 368)
            args = argparse.Namespace(checkpoint=ckpt, task=ev.FUSION)
            runner = SimpleNamespace(alg=SimpleNamespace(actor_critic=actor),
                                     normalizers={"policy": normalizer}, get_inference_policy=lambda: actor)
            state = {"model_state_dict": actor.state_dict(), "policy_normalizer_state_dict": normalizer.state_dict(),
                     "fusion_method": "g1_amp_fusion_v1", "fusion_optimizer": {"unused": True}}
            torch.save(state, ckpt)
            fusion_cfg = {"experiment_name": ev.TASKS[ev.FUSION], "algorithm": {"class_name": "OmniLocoAmpFusionPPO"}}
            amp_cfg = {"experiment_name": ev.TASKS[ev.AMP], "algorithm": {"class_name": "OmniLocoAmpPPO"}}
            agent.write_text(yaml.safe_dump(fusion_cfg), encoding="utf-8")
            self.assertIs(ev.load_policy(runner, args), actor)
            args.task = ev.AMP
            with self.assertRaisesRegex(ValueError, "Expected"):
                ev.load_policy(runner, args)
            agent.write_text(yaml.safe_dump(amp_cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "method"):
                ev.load_policy(runner, args)
            state.pop("fusion_method")
            torch.save(state, ckpt)
            self.assertIs(ev.load_policy(runner, args), actor)
            args.task = ev.FUSION
            agent.write_text(yaml.safe_dump(fusion_cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "method"):
                ev.load_policy(runner, args)

    def test_manager_actor_and_reward_use_the_same_command(self):
        n = 2
        term = SimpleNamespace(vel_command_b=torch.zeros(n, 3), time_left=torch.zeros(n),
                               is_standing_env=torch.ones(n, dtype=torch.bool), is_heading_env=torch.ones(n, dtype=torch.bool))
        cmd = SimpleNamespace(get_command=lambda name: term.vel_command_b, get_term=lambda name: term)
        original = SimpleNamespace(params={"command_name": "base_velocity"}, weight=1.,
                                   func=lambda env, command_name: cmd.get_command(command_name)[:, :1])
        reward = SimpleNamespace(active=original)
        reward.get_term_cfg = lambda name: reward.active
        reward.set_term_cfg = lambda name, value: setattr(reward, "active", value)
        robot = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.zeros(n, 3), heading_w=torch.zeros(n),
                                 root_state_w=torch.zeros(n, 13), root_lin_vel_w=torch.zeros(n, 3),
                                 joint_pos=torch.zeros(n, 29), joint_vel=torch.zeros(n, 29),
                                 body_link_pos_w=torch.zeros(n, 3, 3), body_lin_vel_w=torch.zeros(n, 3, 3),
                                 root_ang_vel_w=torch.zeros(n, 3), body_ang_vel_w=torch.zeros(n, 3, 3)),
            joint_names=[f"left_wrist_{i}" for i in range(6)],
            find_bodies=lambda names, **kw: ([2] if names == "torso_link" else [0, 1], names),
        )
        sensor = SimpleNamespace(find_bodies=robot.find_bodies, data=SimpleNamespace(net_forces_w=torch.zeros(n, 2, 3)))
        env = SimpleNamespace(device="cpu", seed=lambda seed: None, reset=lambda: None)
        env.unwrapped = SimpleNamespace(scene={"robot": robot, "contact_forces": sensor},
                                        command_manager=cmd, reward_manager=reward)
        def observe():
            obs = torch.zeros(n, 368)
            obs[:, 272:275] = term.vel_command_b
            return obs, {}
        def step(action):
            r = reward.active.func(env.unwrapped, **reward.active.params)
            return observe()[0], r, torch.zeros(n), {"time_outs": torch.zeros(n, dtype=torch.bool)}
        env.get_observations, env.step = observe, step
        commands = m.protocol(1)[0][95:105, :n]
        def policy(obs):
            return torch.cat((obs[:, 272:275], torch.zeros(n, 26)), dim=1)
        _, _, frames = ev.rollout(env, policy, 42, commands)
        self.assertFalse(frames["mismatch"].any())
        np.testing.assert_array_equal(frames["action"][:, :, :3], commands)
        self.assertIs(reward.active, original)
        def inconsistent(action):
            term.vel_command_b[0, 0] += .1
            return step(action)
        env.step = inconsistent
        _, _, frames = ev.rollout(env, policy, 42, commands)
        self.assertTrue(frames["mismatch"][0, 0])
        self.assertIs(reward.active, original)


if __name__ == "__main__":
    unittest.main()
