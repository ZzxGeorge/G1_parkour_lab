"""CPU scorecard checks. Reference poses are real, contact forces are synthetic."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))

from instinct_rl.composable_parkour.clock import SupportGate
from instinct_rl.composable_parkour.contacts import BODIES, infer_surface
from instinct_rl.composable_parkour.geometry import surface_gaps
from instinct_rl.composable_parkour.mirror_metrics import MirrorMetrics
from instinct_rl.composable_parkour.mirror_motion import build_cache
from instinct_rl.composable_parkour.reference import build_scenes, load_motion


def standing(groups):
    """At rest on the top, edge origin at zero. All positions in the edge frame."""
    n = len(groups)
    x = torch.where(torch.tensor(groups) < 2, .4, -.4)
    root = torch.zeros(n, 3)
    root[:, 0], root[:, 2] = x, .75
    ankles = torch.zeros(n, 2, 3)
    ankles[:, :, 0] = x[:, None]
    ankles[:, :, 1] = torch.tensor([.12, -.12])
    ankles[:, :, 2] = .035
    forces = torch.zeros(n, len(BODIES), 3)
    forces[:, :2, 2] = 140.
    return dict(group=torch.tensor(groups), root_pos=root, root_vel=torch.zeros_like(root),
                target_pos=root.clone(), foot_pos=ankles, foot_quat=torch.tensor([1., 0., 0., 0.]).expand(n, 2, 4),
                forces=forces, edge_origin=torch.zeros_like(root), edge_basis=torch.eye(3).expand(n, 3, 3),
                reason=torch.zeros(n, dtype=torch.long))


def land(state):
    state["root_pos"][:, 0] = .35
    state["root_pos"][:, 2] = .75 - .585843
    state["foot_pos"][:, :, 0] = .46
    state["foot_pos"][:, :, 2] = .035 - .585843


class MirrorMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motion = load_motion()
        cls.scenes = build_scenes(cls.motion)

    def test_reference_lead_and_surface_agree_with_1b1_for_each_exit(self):
        # Compare against CPU mesh/sphere inference on the actual 50 Hz cache,
        # then assign synthetic vertical impulses only to geometrically close feet.
        for side in ("straight", "left", "right"):
            scene = self.scenes[side]
            cache = build_cache(self.motion.joint_names, BODIES, side)
            metrics = MirrorMetrics(4, "cpu")
            d = cache.data
            fz = torch.zeros((4, cache.source_frame.shape[1], len(BODIES), 3))
            for i in range(4):
                pos = d["link_pos_w"][i, :, :2]
                quat = d["link_quat_w"][i, :, :2]
                gaps = surface_gaps({k: pos[:, j].numpy() for j, k in enumerate(BODIES[:2])},
                                    {k: quat[:, j].numpy() for j, k in enumerate(BODIES[:2])}, scene)
                basis = cache.edge_basis[i].expand(len(pos), 3, 3)
                ankle_edge = (pos - cache.edge_origin[i]) @ cache.edge_basis[i]
                probe = torch.zeros_like(pos)
                probe[:, :, 2] = 140.
                top, ground = metrics._foot_loads(torch.full((len(pos),), i >= 2), ankle_edge, quat, probe, basis)
                for j, k in enumerate(BODIES[:2]):
                    faces = np.array([infer_surface(140., {f: values[t] for f, values in gaps[k].items()},
                                                   metrics.limits) for t in range(len(pos))])
                    np.testing.assert_array_equal(top[:, j] > 0, faces == "top")
                    np.testing.assert_array_equal(ground[:, j] > 0, faces == "ground")
                    near = np.minimum(gaps[k]["top"], gaps[k]["ground"]) <= .02
                    fz[i, :, j, 2] = torch.tensor(near) * 140.

            initial = (d["link_pos_w"][:, 0, :2] - cache.edge_origin[:, None]) @ cache.edge_basis
            metrics.reset(torch.arange(4), initial)
            offset = torch.arange(12).view(4, 3) * 5.
            for t in range(1, int(cache.end.max()) + 1):
                p = d["base_pos_w"][:, t] + offset
                result = metrics.update(torch.arange(4), p, d["base_lin_vel_w"][:, t], p,
                                        d["link_pos_w"][:, t, :2] + offset[:, None],
                                        d["link_quat_w"][:, t, :2], fz[:, t], cache.edge_origin + offset,
                                        cache.edge_basis, torch.where(cache.end == t, 0, -1))
                for group in torch.where(cache.end == t)[0]:
                    self.assertTrue(result["completed"][group], (side, int(group)))
                    self.assertTrue(result["correct_side"][group])
                    self.assertEqual(result["lead"][group], [1, 0, 0, 1][group])
                    self.assertEqual(result["pelvis_error"][group], 0.)
                if t == 30:
                    self.assertEqual(result["lead"][2:].tolist(), [0, 1])  # before leaving the top

    def test_support_matches_scalar_gate_with_thresholds_and_interruptions(self):
        m = MirrorMetrics(1, "cpu")
        gate = SupportGate()
        good = (30., 130., 15., .68, -.35)
        for bad in ((29., 200., 0., .8, 0.), (79., 80., 0., .8, 0.), (100., 100., 15.1, .8, 0.),
                    (100., 100., 0., .679, 0.), (100., 100., 0., .8, .351)):
            for l, r, aux, h, vz in (good, good, good, bad):
                actual, _ = m._support(m.top_streak, torch.tensor([[l, r]]), torch.tensor([aux <= m.limits.max_aux_n]),
                                       torch.tensor([h]), torch.tensor([vz]))
                self.assertEqual(actual.item(), gate.update((l, r), aux, h, vz))

    def test_tail_weight_transfer_requires_prior_double_support_and_live_load(self):
        m, state = MirrorMetrics(3, "cpu"), standing([0] * 3)
        state["forces"][0, :2, 2] = torch.tensor([0., 280.])
        for _ in range(3):
            m.update(**state)
        state["forces"][1, :2, 2] = torch.tensor([0., 280.])
        state["forces"][2, :2, 2] = torch.tensor([0., 159.])
        result = m.update(**state)
        self.assertEqual(result["recovered"].tolist(), [False, True, False])
        self.assertEqual(result["completed"].tolist(), [False, True, False])

    def test_ascent_ties_impulses_wrong_side_and_terminal_failures(self):
        m, state = MirrorMetrics(5, "cpu"), standing([0] * 5)
        state["reason"][:] = torch.tensor([0, 0, 0, 1, 2])
        # Slot 0: both loaded. Slot 1: one tick apart. Slot 2: left first.
        # Slots 3,4: right first but fell/lost tracking on the last tick.
        state["forces"][1, 0, 2] = 0.
        state["forces"][3:, 0, 2] = 0.
        m.update(**state)
        state["forces"][1, 0, 2] = 140.
        state["forces"][2, 1, 2] = 0.  # previous single impulse must be ignored
        for _ in range(3):
            m.update(**state)
        state["forces"][:, :2, 2] = 140.
        for _ in range(3):
            row = m.update(**state)
        self.assertEqual(row["lead"].tolist(), [-1, -1, 0, 1, 1])
        self.assertEqual(row["completed"].tolist(), [True, True, True, False, False])
        self.assertEqual(row["correct_side"].tolist(), [False, False, False, True, True])
        state["forces"][0, 2, 0] = 16.  # knee
        state["forces"][1, -1, 1] = 16.  # wrist
        self.assertEqual(m.update(**state)["recovered"].tolist()[:2], [False, False])

    def test_descent_requires_ordered_support_crossing_and_recovery(self):
        m, state = MirrorMetrics(4, "cpu"), standing([2] * 4)
        state["forces"][1] = 0.
        for _ in range(3):
            m.update(**state)
        state["forces"][1, :2, 2] = 140.
        state["foot_pos"][0, 0, 0] += .08
        state["foot_pos"][3, :, 0] += .12
        m.update(**state)
        land(state)
        state["root_pos"][2, 1] = 1.8  # fell off a different edge
        for _ in range(3):
            row = m.update(**state)
        self.assertEqual(row["lead"].tolist(), [0, -1, -1, -1])
        self.assertEqual(row["completed"].tolist(), [True, False, False, True])
        self.assertEqual(row["recovered"].tolist(), [True] * 4)
        self.assertEqual(row["crossed"].tolist(), [True, False, False, True])
        state["root_pos"][2, 1] = 0.
        self.assertFalse(m.update(**state)["crossed"][2])  # walking back on the ground
        # A reset during the landing tail can recover but cannot earn a full descent.
        m.reset(torch.tensor([0]), state["foot_pos"][:1])
        self.assertTrue(row["landed"][0])
        for _ in range(3):
            late = m.update(**state)
        self.assertTrue(late["recovered"][0])
        self.assertFalse(late["completed"][0])
        self.assertEqual(late["lead"][0], -1)
        self.assertTrue(late["completed"][3])

    def test_descent_weight_transfer_window_and_live_support(self):
        m, state = MirrorMetrics(10, "cpu"), standing([2, 3] * 5)
        state["reason"].fill_(-1)
        for _ in range(3):
            m.update(**state)
        land(state)
        state["forces"][9, :2, 2] = torch.tensor([20., 260.])  # no sustained double support
        for _ in range(3):
            m.update(**state)
        state["forces"][:, :2, 2] = torch.tensor([20., 260.])
        for _ in range(15):
            m.update(**state)
        state["reason"].zero_()
        state["forces"][2, :2, 2] = 140.  # one tick cannot reestablish strict support
        state["forces"][3, :2, 2] = 0.
        state["forces"][4, 2, 2] = 16.
        state["root_vel"][5, 2] = .36
        state["root_pos"][6, 2] = .67 - .585843
        state["root_pos"][7, 0] = -.01
        state["reason"][8] = 1
        row = m.update(**state)
        self.assertEqual(row["completed"].tolist(), [True] * 3 + [False] * 7)
        self.assertFalse(row["strict_completed"].any())
        self.assertTrue(row["recent_stable"][:2].all())  # 16 ticks == 0.32 s
        m.reset(torch.tensor([0]))
        self.assertEqual(row["last_stable_step"][:2].tolist(), [6, 6])
        self.assertEqual(m.last_stable_step[:2].tolist(), [0, 6])
        late = m.update(**state)
        self.assertFalse(late["recent_stable"][:2].any())
        self.assertFalse(late["completed"][:2].any())

    def test_mean_pelvis_error_and_selective_reset(self):
        m, state = MirrorMetrics(2, "cpu"), standing([0, 1])
        state["target_pos"][:, 1] += .2
        with torch.inference_mode():
            m.update(**state)
        m.reset(torch.tensor([1]))
        state["target_pos"][:, 1] += .2
        row = m.update(**state)
        torch.testing.assert_close(row["pelvis_error"], torch.tensor([.3, .4]))

    def test_mixed_terrain_footprints_and_rotated_side_exits(self):
        # First two use the original short box. The next four descend at
        # opposite side exits of a 1.0 x 1.2 m rectangle, including shifted anchors.
        n = 6
        metrics = MirrorMetrics(n, "cpu")
        state = standing([0, 1, 2, 3, 2, 3])
        width, length, _ = self.motion.box_size
        depth = torch.tensor([float(length)] * 2 + [1.2] * 4)
        span = torch.tensor([float(width)] * 2 + [1.] * 4)
        top = .585843 + torch.tensor([0., 0., .05, -.05, .05, -.05])
        shift = torch.tensor([0., 0., .1, -.1, .1, -.1])
        yaw = torch.deg2rad(torch.tensor([14., 14., 125., -130., 125., -130.]))
        basis = torch.eye(3).repeat(n, 1, 1)
        basis[:, 0, 0] = basis[:, 1, 1] = yaw.cos()
        basis[:, 0, 1], basis[:, 1, 0] = -yaw.sin(), yaw.sin()
        origin = torch.arange(n * 3).view(n, 3).float()
        origin[:, 2] = top
        quat = torch.zeros(n, 2, 4)
        quat[:, :, 0], quat[:, :, 3] = (yaw / 2).cos()[:, None], (yaw / 2).sin()[:, None]

        def sample():
            root = origin + torch.bmm(basis, state["root_pos"][..., None]).squeeze(-1)
            feet = origin[:, None] + torch.bmm(state["foot_pos"], basis.transpose(1, 2))
            return metrics.update(state["group"], root, state["root_vel"], root, feet, quat, state["forces"],
                                  origin, basis, state["reason"], depth=depth, span=span, top=top, offset=shift)

        state["foot_pos"][1, :, 0] = .88  # past the short box, inside a 3 m square
        state["foot_pos"][4, :, 1] = .47  # +10 cm shift puts both soles outside the lateral wall
        for _ in range(3):
            row = sample()
        self.assertEqual(row["top_supported"].tolist(), [True, False, True, True, False, True])
        state["root_pos"][0, 0] = .8  # supported feet, pelvis beyond the rear edge
        state["root_pos"][2:, 0] = .35
        state["root_pos"][2:, 2] = .70 - top[2:]
        state["foot_pos"][2:, :, 0] = .46
        state["foot_pos"][2:, :, 2] = (.035 - top[2:])[:, None]
        state["root_pos"][5, 1] = -.45  # negative offset puts crossing beyond the right corner
        for _ in range(3):
            row = sample()
        self.assertEqual(row["completed"].tolist(), [False, False, True, True, False, False])
        self.assertEqual(row["recovered"][2:].tolist(), [True] * 4)
        self.assertFalse(row["crossed"][5])


if __name__ == "__main__":
    unittest.main()
