"""Rev10 contact geometry tests using the actual clip, URDF and binary STLs."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))

from instinct_rl.composable_parkour import geometry as geo
from instinct_rl.composable_parkour.reference import build_scenes, load_motion, opposite, quat_rotate, relocate


class ClimbGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motion = load_motion()
        cls.scenes = build_scenes(cls.motion)
        cls.short = cls.scenes["short"]
        cls.rows = geo.event_rows(cls.motion, cls.short)

    def test_reference_edges_and_recovery(self):
        rows = self.rows
        self.assertEqual([r["frame"] for r in rows], list(range(363)))
        self.assertAlmostEqual(rows[-1]["time_s"], 362 / 60)
        for key, expected in (("left_foot_top", range(205, 315)), ("right_foot_top", range(184, 314))):
            self.assertEqual([r["frame"] for r in rows if r[key]], list(expected))
        self.assertAlmostEqual(rows[205]["height_above_top_m"], .46624, places=5)
        self.assertAlmostEqual(rows[255]["exit_distance_m"], .32047, places=5)
        self.assertAlmostEqual(rows[255]["height_above_top_m"], .74315, places=5)
        for i, v in ((254, .077), (255, .087), (261, .225)):
            self.assertAlmostEqual(rows[i]["speed_xy_mps"], v, places=3)
        landed = [r["frame"] for r in rows[315:] if r["left_foot_ground"] and r["right_foot_ground"]]
        self.assertEqual(landed, list(range(322, 363)))
        self.assertAlmostEqual(rows[322]["vz_mps"], -2.393, places=3)
        self.assertAlmostEqual(rows[329]["z_m"], .510, places=3)
        self.assertAlmostEqual(rows[350]["z_m"], .750, places=3)

    def test_source_event_table_distinguishes_geometry_from_touchdown(self):
        from scripts.composable_parkour.inspect_climb58 import annotate

        rows = annotate(self.motion, self.short)
        for flag, span in (("up", [0, 270]), ("down", [250, 362]), ("overlap", [250, 270]),
                           ("top_candidate", [236, 270]), ("recovery_candidate", [343, 362])):
            self.assertEqual(geo.frame_intervals([r[flag] for r in rows]), [span])
        self.assertFalse(rows[205]["top_candidate"])
        self.assertFalse(rows[322]["recovery_candidate"])

    def test_actual_hand_and_knee_meshes(self):
        links = [shape.link for shape in geo._shapes()]
        self.assertEqual(len(links), 36)
        self.assertFalse(any("rubber_hand" in name for name in links))
        self.assertEqual(links.count("left_ankle_roll_link"), 4)
        self.assertTrue(self.rows[130]["left_wrist_top"])
        self.assertTrue(self.rows[130]["right_knee_top"])
        self.assertTrue(self.rows[190]["left_knee_top"])
        self.assertTrue(self.rows[315]["right_foot_wall"])
        self.assertFalse(self.rows[315]["right_foot_top"])
        names = [f"right_wrist_{axis}_link" for axis in ("pitch", "roll", "yaw")]
        gaps = geo.surface_gaps({name: self.motion.body_pos[name] for name in names},
                                self.motion.body_quat, self.short)
        self.assertEqual(np.flatnonzero(gaps[names[-1]]["top"] <= .02).tolist(), [325, 326])
        self.assertEqual([r["frame"] for r in self.rows if r["right_wrist_top"]], [325, 326])

    def test_foot_sphere_projection_and_face_selection(self):
        # Ankle origins all lie beyond the lateral edge. Only the heel spheres
        # of the first footfall overlap the top, the last pose touches a wall.
        box = self.short
        w, _, h = box.box_size
        offsets = np.array([[.03, 0, .035], [.10, 0, .035], [.10, 0, .035 - box.top],
                            [.055, 0, .03 - box.top/2]])
        ankle = box.box_pos + quat_rotate(box.box_quat, offsets + [w/2, 0, h/2])
        link = "left_ankle_roll_link"
        gaps = geo.surface_gaps({link: ankle}, {link: np.tile(box.box_quat, (4, 1))}, box)[link]
        for surface, i in (("top", 0), ("ground", 2), ("wall", 3)):
            self.assertAlmostEqual(gaps[surface][i], 0.)
            self.assertEqual(np.flatnonzero(gaps[surface] <= .02).tolist(), [i])

    def test_all_scenes_and_mirrored_contact_labels(self):
        mirrored = geo.event_rows(relocate(self.motion, self.short, "full", mirror=True), self.short)
        for original, reflected in zip(self.rows, mirrored, strict=True):
            for key in original:
                if key.startswith(("left_", "right_")):
                    self.assertEqual(original[key], reflected[opposite(key)], (original["frame"], key))
        for mirror in (False, True):
            audit = geo.audit_geometry(self.motion, self.scenes, mirror=mirror)
            self.assertEqual(audit["collision_shapes"], 36)
            for name, scene in self.scenes.items():
                for part in scene.parts:
                    check = audit["scenes"][name][part]
                    self.assertTrue(check["foot_top_matches"], (name, part, mirror))
                    self.assertEqual(check["extra_overlap_frames"], [])
                    self.assertEqual(check["extra_overlap_links"], [])

    def test_extension_detects_injected_overlap_in_each_edge_frame(self):
        scene = self.scenes["left"]
        for part, edge, depth in (("up", scene.entry, .8), ("down", scene.exit, -.8)):
            clip = relocate(self.motion, scene, part)
            # At 80 cm the ankle is inside the added volume but outside the original 71 cm.
            link = "left_ankle_roll_link"
            clip.body_pos[link][266] = edge.origin + depth * edge.forward - [0., 0., .05]
            hits = geo._added_region(clip, scene, part, self.motion.box_size)
            self.assertEqual(hits, ([266], [link]))

    def test_cylinder_axis_and_radius_are_both_projected(self):
        shape = next(s for s in geo._shapes() if s.link == "left_shoulder_pitch_link")
        center, axes = geo._pose(shape, {shape.link: np.zeros((1, 3))},
                                 {shape.link: np.array([[1., 0., 0., 0.]])}, np.zeros(3), np.eye(3))
        low, high = geo._bounds(shape, center, axes)
        # The collision RPY rotates the cylinder's local z axis onto the x axis.
        np.testing.assert_allclose(high - low, [[.05, .06, .06]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
