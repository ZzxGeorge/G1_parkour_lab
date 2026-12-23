"""Test terrain-dependent targets against real 1B.1 contact labels, including mirror and side exit."""

import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/instinct_rl"))

from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.composable_parkour.mirror_motion import build_cache
from instinct_rl.composable_parkour.reference import opposite, quat_rotate


LINKS = ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link",
         "left_knee_link", "right_knee_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
         "left_elbow_link", "right_elbow_link")


class HeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = build_cache(G1_JOINT_ORDER, LINKS, exit_side="left")
        with (ROOT / "docs/composable_parkour/G1_Stage1B/clip_02_events.csv").open() as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_support_locks_and_mirror(self):
        offsets = self.cache.height_delta
        alpha = offsets["link_pos_w"].numpy()[..., 2]
        self.assertTrue(np.all((0 <= alpha) & (alpha <= 1)))
        for i, link in enumerate(LINKS):
            np.testing.assert_array_equal(alpha[::2, :, i], alpha[1::2, :, LINKS.index(opposite(link))])
        np.testing.assert_array_equal(alpha[:, :, 0], offsets["base_pos_w"].numpy()[..., 2])
        np.testing.assert_array_equal(alpha[:, :, 1], alpha[:, :, 0])
        for g in (0, 2):
            frames = self.cache.source_frame[g].numpy()
            for i, frame in enumerate(frames):
                # Check all contact intervals, including fractional control samples.
                a, b = self.rows[int(frame)], self.rows[int(np.ceil(frame))]
                for j, link in enumerate(LINKS[2:8], 2):
                    side, part = link.split("_")[:2]
                    part = "foot" if part == "ankle" else part
                    for surface, expected in (("ground", 0.), ("top", 1.)):
                        key = f"{side}_{part}_{surface}"
                        if a[key] == b[key] == "1":
                            self.assertEqual(alpha[g, i, j], expected, (frame, link))
            np.testing.assert_array_equal(alpha[g, (frames >= 205) & (frames <= 313)], 1.)
            np.testing.assert_array_equal(alpha[g, frames >= 343], 0.)
            mixed = self.cache.mixed[g].numpy()
            np.testing.assert_allclose(mixed, np.ptp(alpha[g], axis=1), atol=1e-7)
            self.assertEqual(mixed[0], 0.)
            self.assertEqual(mixed[-1], 0.)
            self.assertEqual(mixed.max(), 1.)

    def test_local_frame_and_velocity_consistency(self):
        for g in range(4):
            n = int(self.cache.end[g]) + 1
            seconds = self.cache.source_frame[g, :n].numpy().astype(float) / self.cache.source_fps
            for dh in (-.05, .05):
                data = {k: v[g, :n].numpy().astype(float) for k, v in self.cache.data.items()}
                for name, offset in self.cache.height_delta.items():
                    data[name] += dh * offset[g, :n].numpy()
                predicted = data["base_pos_w"][:, None] + quat_rotate(
                    data["base_quat_w"][:, None], data["link_pos_b"])
                np.testing.assert_allclose(data["link_pos_w"], predicted, atol=1.e-6)
                for key in ("base_pos_w", "link_pos_w", "link_pos_b"):
                    expected = np.gradient(data[key], seconds, axis=0)
                    np.testing.assert_allclose(data[key.replace("pos", "lin_vel")], expected, atol=3e-4)


if __name__ == "__main__":
    unittest.main()
