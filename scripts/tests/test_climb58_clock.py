"""Stage 1B.1 local clocks with real clip_02 geometry and scripted force readings."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.clock import ClimbClock, ClockState, SupportGate, SupportLimits, audit_clocks
from instinct_rl.composable_parkour.reference import build_scenes, load_motion, quat_mul, rpy_quat


class ClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motion = load_motion()
        cls.scenes = build_scenes(cls.motion)

    @staticmethod
    def candidate(clock, f=255):
        return ClockState(clock.down.root_pos[f], clock.down.root_quat[f], clock.down.root_vel[f],
                          clock.foot_pos[f], clock.foot_vel[f], (140., 145.), 0.)

    def approach(self, clock, frame=70):
        s = self.candidate(clock)
        return replace(s, root_pos=clock.up.root_pos[frame], root_vel=np.zeros(3), foot_fz_top=(0., 0.))

    def test_support_is_simultaneous_and_resets_on_each_violation(self):
        gate = SupportGate()
        good = ((30., 130.), 15., .68, -.35)
        for bad, reason in [(((29., 145.), *good[1:]), "feet_not_loaded"),
                            (((79., 80.), *good[1:]), "feet_not_loaded"),
                            ((good[0], 16., .75, 0.), "knees_or_wrists_loaded"),
                            ((good[0], 0., .466, 0.), "pelvis_not_recovered"),
                            ((good[0], 0., .75, -.36), "pelvis_not_recovered")]:
            self.assertFalse(gate.update(*good))
            self.assertFalse(gate.update(*good))
            self.assertFalse(gate.update(*bad))
            self.assertEqual(gate.streak, 0)
            self.assertEqual(gate.reason, reason)
        self.assertEqual([gate.update(*good) for _ in range(3)], [False, False, True])
        self.assertTrue(SupportGate(SupportLimits(steps=1)).update(*good))

    def test_entry_intent_lane_distance_matching_and_fractional_sample(self):
        scene = self.scenes["straight"]
        inward = scene.entry.forward[:2]
        clock = ClimbClock(self.motion, scene)
        state = self.approach(clock, 84)
        for cmd in ((0., 0.), -inward, scene.entry.basis[:2, 1]):
            self.assertIsNone(clock.step(state, cmd))
            self.assertEqual(clock.reason, "no_inward_intent")
        self.assertIsNone(clock.step(self.approach(clock, 0), inward))
        self.assertEqual(clock.reason, "outside_entry")
        self.assertIsNone(clock.step(replace(state, root_pos=state.root_pos + scene.entry.basis[:, 1]), inward))
        self.assertEqual(clock.reason, "outside_entry_lane")
        pose = clock.step(state, inward)
        self.assertEqual(clock.starts[0]["source_frame"], 84)
        np.testing.assert_allclose(pose["root_pos"], clock.up.root_pos[84])
        pose = clock.step(state, (0., 0.))
        self.assertAlmostEqual(clock.source_s, 85.2 / 60)
        for field in ("root_pos", "joint_pos", "root_vel"):
            frames = getattr(clock.up, field)
            np.testing.assert_allclose(pose[field], .8 * frames[85] + .2 * frames[86])
        self.assertAlmostEqual(np.linalg.norm(pose["root_quat"]), 1.)

    def test_release_and_rebind_on_free_platform(self):
        clock = ClimbClock(self.motion, self.scenes["straight"])
        inward = clock.scene.entry.forward[:2]
        approach = self.approach(clock)
        clock.step(approach, inward)
        while clock.source_s < 4.2:
            clock.step(approach, inward)
        on_top = replace(self.candidate(clock), root_pos=clock.up.root_pos[255])
        for _ in range(3):
            self.assertIsNotNone(clock.step(replace(on_top, max_aux_force=40.), inward))
        for _ in range(2):
            self.assertIsNotNone(clock.step(on_top, inward))
        self.assertIsNone(clock.step(on_top, inward))
        self.assertEqual(clock.phase, "free")
        self.assertIsNone(clock.source_s)
        self.assertIsNone(clock.step(on_top, inward))
        self.assertEqual(clock.reason, "outside_exit")
        pos = clock.scene.box_pos.copy()
        clock.select_exit("left", offset=.35)
        np.testing.assert_array_equal(pos, clock.scene.box_pos)
        # The next fixture starts at the other edge, not a commanded trajectory between them.
        exit_state = self.candidate(clock, 261)
        self.assertIsNone(clock.step(exit_state, inward))
        clock.step(exit_state, clock.scene.exit.forward[:2])
        self.assertEqual(clock.phase, "down")
        self.assertEqual([s["source_frame"] for s in clock.starts], [70, 261])
        with self.assertRaises(ValueError):
            clock.select_exit("right")

    def test_up_window_never_forces_release(self):
        clock = ClimbClock(self.motion, self.scenes["left"])
        s = self.approach(clock)
        for _ in range(180):
            clock.step(s, clock.scene.entry.forward[:2])
        self.assertEqual(clock.phase, "recover")
        self.assertIsNone(clock.source_s)
        self.assertEqual(clock.reason, "feet_not_loaded")

    def test_waits_and_negative_cases(self):
        result = audit_clocks(self.motion, self.scenes)
        json.dumps(result, allow_nan=False)
        for a, b in result["descent_after_wait"].values():
            self.assertEqual((a["control_step"], b["control_step"]), (25, 150))
            self.assertEqual(a["first_root_m"], b["first_root_m"])
            self.assertEqual(a["source_frame"], b["source_frame"])
            self.assertAlmostEqual(a["offset_s"] - b["offset_s"], 2.5)
        self.assertEqual(set(result["rejected_on_right_exit"]), {"stop", "along", "retreat", "posture", "support"})

    def test_descent_match_pose_velocity_support_and_verified_candidates(self):
        clock = ClimbClock(self.motion, self.scenes["down_only"], prepare_frames=[248, 254, 261, 293])
        state = self.candidate(clock, 261)
        out = clock.scene.exit.forward[:2]
        self.assertEqual(clock.phase, "free")
        self.assertIsNone(clock.exit_frame(state, out, True, [248, 255, 293]))
        self.assertEqual(clock.reason, "no_preparation_frames")
        self.assertEqual(clock.exit_frame(state, out, True), 261)
        self.assertEqual(clock.exit_frame(replace(state, root_quat=-state.root_quat), out, True), 261)
        rotated = quat_mul(rpy_quat([0., 0., np.pi / 2]), state.root_quat)
        for wrong in (replace(state, root_quat=rotated), replace(state, root_vel=state.root_vel + 1.),
                      replace(state, foot_vel=state.foot_vel + 1.), replace(state, foot_pos=state.foot_pos + .25)):
            self.assertIsNone(clock.exit_frame(wrong, out, True))
            self.assertTrue(clock.reason.startswith("incompatible_"))
        for _ in range(2):
            self.assertIsNone(clock.step(state, out))
        self.assertIsNone(clock.step(replace(state, foot_fz_top=(285., 0.)), out))
        self.assertEqual(clock.reason, "feet_not_loaded")
        self.assertIsNone(clock.step(state, out))

    def test_mirrored_descent_includes_last_sample_once(self):
        clock = ClimbClock(self.motion, self.scenes["right"], start_on_top=True, mirror=True)
        state = self.candidate(clock, 255)
        poses, times = [], []
        for _ in range(100):
            pose = clock.step(state, clock.scene.exit.forward[:2])
            if pose is not None:
                poses.append(pose)
                times.append(clock.source_s)
        self.assertEqual(clock.phase, "done")
        self.assertEqual(clock.starts[0]["control_step"], 2)
        self.assertAlmostEqual(times[0], 255 / 60)
        np.testing.assert_allclose(np.diff(times[:-1]), .02)
        self.assertAlmostEqual(times[-1], 362 / 60)
        self.assertTrue(0 < times[-1] - times[-2] < .02)
        np.testing.assert_allclose(poses[-1]["joint_pos"], clock.down.joint_pos[-1])
        np.testing.assert_allclose(poses[-1]["root_pos"], clock.down.root_pos[-1])


if __name__ == "__main__":
    unittest.main()
