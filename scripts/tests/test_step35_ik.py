"""Offline checks on the actual PHP Step35 source and five corrected height nodes."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
from instinct_rl.composable_parkour.step35_ik import (
    CACHE_PATH, JOINTS, NODES, WINDOWS, Step35IK, load_step35_reference, raw_path,
)


class Step35IKTests(unittest.TestCase):
    def test_source_windows_and_support_labels(self):
        for part, bounds in WINDOWS.items():
            with np.load(raw_path(part)) as raw:
                self.assertEqual(raw["framerate"], 60)
                np.testing.assert_array_equal(raw["source_range"], bounds)
                np.testing.assert_array_equal(raw["source_frame"], np.arange(*bounds))
                self.assertEqual(raw["source_database"], "database_g1_step.bin")
                self.assertEqual(raw["source_terrain"], "terrain/step/box_mirror.json")
                self.assertFalse(raw["mirrored"])
        ik = Step35IK()
        self.assertAlmostEqual(ik.length, .7470588, places=6)
        self.assertAlmostEqual(ik.h0, .3523473, places=6)
        for first, last, foot, top in [(670, 682, 1, 0.), (733, 754, 0, 1.),
                                       (765, 778, 1, 1.), (798, 801, 0, 0.), (810, 835, 1, 0.)]:
            span = (ik.frames >= first) & (ik.frames <= last)
            np.testing.assert_array_equal(ik.contacts[span, foot], True)
            np.testing.assert_array_equal(ik.foot_alpha[span, foot], top)

    def test_real_rev10_sole_clearance(self):
        ik = Step35IK()
        raw = ik.gaps(ik.source, 0., "original")[1].min(2)
        np.testing.assert_array_equal(ik.frames[raw.argmin(0)], [734, 769])
        np.testing.assert_allclose(raw.min(0), [-.02757, -.02806], atol=1.e-5)
        with np.load(CACHE_PATH) as data:
            np.testing.assert_array_equal(data["height_delta"], NODES)
            q, base = data["joint_pos"], data["base_pos_w"]
        low, high = ik.skeleton.limits
        self.assertTrue(((q >= low - 1.e-6) & (q <= high + 1.e-6)).all())
        self.assertLess(np.abs(np.diff(q - ik.q, axis=1)).max(), .03)
        for i, dh in enumerate(NODES):
            feet = ik.feet(base[i], q[i])
            for scene, (first, stop) in {"original": (670, 841), **WINDOWS}.items():
                keep = (ik.frames >= first) & (ik.frames < stop)
                _, gap, wall = ik.gaps(feet, dh, scene)
                self.assertGreaterEqual(np.minimum(gap, wall)[keep].min(), 0.)
                self.assertLess(gap.min(2)[keep & ik.contacts.any(1)].min(1).max(), .005)

    def test_mirror_and_overlap_velocity(self):
        links = ("right_ankle_roll_link", "left_ankle_roll_link")
        for part in WINDOWS:
            frame, data, edge, flags = load_step35_reference(part, False, JOINTS, links)
            _, mirrored, _, mirrored_flags = load_step35_reference(part, True, JOINTS, links)
            np.testing.assert_array_equal(mirrored_flags, flags[:, ::-1])
            np.testing.assert_allclose(edge.local(mirrored["link_pos_w"]),
                                       edge.local(data["link_pos_w"][:, :, ::-1]) * [1, -1, 1], atol=1.e-6)
            if part == "up":
                up = {k: v[:, frame >= 765] for k, v in data.items()}
            else:
                for key in ("joint_pos", "joint_vel", "base_lin_vel_w", "link_pos_w", "link_ang_vel_w"):
                    np.testing.assert_array_equal(up[key], data[key][:, (765 <= frame) & (frame <= 776)])


if __name__ == "__main__":
    unittest.main()
