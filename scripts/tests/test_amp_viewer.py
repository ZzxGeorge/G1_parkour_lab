"""Offline checks of the exported G1 motion page and its JavaScript kinematics."""

import base64
import json
import shutil
import subprocess
import unittest

import numpy as np

from scripts.tools import visualize_amp_motions as viewer


BUNDLE = viewer.ROOT / viewer.MOTION_BUNDLE_PATH
PHP = BUNDLE / "php/cfg0003_motion.npz"
WALK = BUNDLE / "WalkandRun/walk_arc_cw_loop_002__A046.npz"
NODE = shutil.which("node")


def poses(clip):
    return np.frombuffer(base64.b64decode(clip["poses"]), dtype="<f4").reshape(clip["frames"], 36)


class AmpViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page, cls.count, cls.frames = viewer.build_page(f"{PHP};{WALK}", paused=True)
        cls.data = json.loads(cls.page.split('id="motionData">', 1)[1].split("</script>", 1)[0])
        cls.php, cls.walk = cls.data["clips"]

    def test_standalone_page(self):
        self.assertEqual((self.count, self.frames), (2, 568 + 291))
        self.assertTrue(self.data["paused"])
        self.assertEqual(self.data["clips"][self.data["first"]]["file"], WALK.name)
        self.assertNotRegex(self.page, r"<(?:script|link)\b[^>]*\b(?:src|href)=")
        for script in ("scene.js", "player.js"):
            self.assertIn((viewer.TEMPLATE / script).read_text(encoding="utf-8"), self.page)
        self.assertEqual(len(self.data["meshes"]), 35)
        for mesh in self.data["meshes"]:
            vertices = np.frombuffer(base64.b64decode(mesh["points"]), "<f4").reshape(-1, 3)
            triangles = np.frombuffer(base64.b64decode(mesh["indices"]), "<u2").reshape(-1, 3)
            self.assertTrue(np.isfinite(vertices).all())
            self.assertLess(triangles.max(), len(vertices))

    def test_php_reorders_by_joint_name(self):
        self.assertEqual(self.php["kind"], "PHP")
        with np.load(PHP) as source:
            names = source["joint_names"].tolist()
            columns = [7 + names.index(name) for name in viewer.G1_JOINT_ORDER]
            np.testing.assert_array_equal(poses(self.php)[:, 7:], source["joint_pos"][:, columns].astype("<f4"))

    def test_walkandrun_recorded_timeline_and_pelvis(self):
        self.assertEqual((self.walk["kind"], self.walk["fps"], self.walk["frames"]), ("WalkandRun", 50, 291))
        q = poses(self.walk)
        with np.load(WALK) as source:
            np.testing.assert_array_equal(q[:, :3], source["body_pos_w"][:, 0])
            dot = (q[:, 3:7] * source["body_quat_w"][:, 0]).sum(axis=1)
            np.testing.assert_allclose(np.abs(dot), 1, atol=2e-6)

    @unittest.skipUnless(NODE, "Node.js is optional for viewer FK checks")
    def test_player_fk_matches_recorded_bodies(self):
        frames = [0, 145, 290]
        links = self.data["links"]
        script = (viewer.TEMPLATE / "player.js").read_text(encoding="utf-8")
        script += "\nconst [chain, rows] = " + json.dumps([links, poses(self.walk)[frames].tolist()]) + ";"
        script += """
        const xyz = rows.map(row => forwardKinematics(chain, row)
          .filter((_, i) => i === 0 || chain[i].axis).map(m => [m[12], m[13], m[14]]));
        console.log(JSON.stringify(xyz));
        """
        result = subprocess.run([NODE, "-"], input=script, capture_output=True, encoding="utf-8", timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        with np.load(WALK) as source:
            np.testing.assert_allclose(json.loads(result.stdout), source["body_pos_w"][frames], atol=5e-6, rtol=0)
