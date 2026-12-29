"""Exercise collision readings on MuJoCo and replay deterministic contact traces at 50 Hz."""

import importlib.util
import json
from types import SimpleNamespace as NS
import unittest

import numpy as np

from scripts.sim2sim.generalization_plan import NORMALS

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_MUJOCO:
    from scripts.sim2sim.generalization_contacts import GeneralizationContacts
    from scripts.sim2sim.height_robot import HeightG1, build_height_model


class Trace:
    """Use the real body's identifiers and collision model, with known contact samples."""

    def __init__(self, model, edge="+X", down_only=False):
        self.robot = r = NS(model=model, box=model.geom("platform").id, root_v=0,
                            top_z=.7, exit_z=.25, rotation=np.eye(3), yaw_rotation=lambda: np.eye(2))
        r.data = NS(time=0., qvel=np.zeros(6), xpos=np.zeros((model.nbody, 3)),
                    geom_xpos=model.geom_pos.copy())
        self.t = GeneralizationContacts(r, exit_edge=edge, down_only=down_only)
        self.t._forces = lambda robot: self.sample
        self.entry = self.t.center - [self.t.half[0], 0.]
        self.goal = self.t.edge

    def step(self, xy, *, top=(0., 0.), ground=(0., 0.), z=1.45, command=(.8, 0.), velocity=(0., 0.),
             hand=False, knee=False, fall=False, lead=None):
        t, r = self.t, self.robot
        r.data.time += .02
        r.position = np.r_[xy, z]
        r.data.xpos[t.feet, :2] = xy
        r.data.geom_xpos[t.toes, :2] = xy
        if lead is not None:
            r.data.xpos[t.feet[0], :2] = lead
            r.data.geom_xpos[t.toes[0], :2] = lead
        r.data.qvel[:2] = velocity
        forces = np.zeros(r.model.nbody)
        forces[t.feet] = top
        forces[t.hands[0]] = 90. * hand
        forces[t.right_knee] = 90. * knee
        t.forces[:, 2] = forces
        t.exit_load[:] = ground
        self.sample = forces, np.add(top, ground), None, fall
        t.measure(r, np.r_[command, 0.])

    def ascend(self):
        self.step(self.entry - [.3, 0.])
        for _ in range(3):
            self.step(self.entry + [.3, 0.], top=(100., 100.))

    def approach_exit(self):
        e = self.goal
        for distance in (.35, .15):
            self.step(e.origin - distance * e.normal, top=(100., 100.), command=e.normal)


@unittest.skipUnless(HAS_MUJOCO, "Requires MuJoCo")
class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_height_model(length=5., width=2., center=(2., -3.), height=.70, exit_height=.45)

    def test_real_loads_separate_three_floor_ids(self):
        robot = HeightG1(self.model)
        for x in (-2., 2., 6.):
            robot.reset("platform" if x == 2. else "ground", start_xy=(x, -3.))
            tracker = GeneralizationContacts(robot)
            for _ in range(5):
                robot.step(np.zeros(29))
            forces, load, _, fallen = tracker._forces(robot)
            self.assertFalse(fallen)
            self.assertGreater(load.sum(), 160.)
            self.assertEqual(bool(forces[tracker.feet].sum()), x == 2.)
            self.assertEqual(bool(tracker.exit_load.sum()), x == 6.)

    def test_continuous_ascent_and_all_four_local_exits(self):
        for edge, vector in NORMALS.items():
            with self.subTest(edge=edge):
                trace = Trace(self.model, edge)
                t, e = trace.t, trace.goal
                trace.ascend()  # No hand or knee needed.
                self.assertTrue(t.up_started and t.up_recovered and t.foot_on_platform and t.bearing)
                self.assertFalse(t.hand or t.knee or t.reached_exit or t.loaded.any())
                n = np.array(vector)
                trace.step(e.origin - .3*n, top=(100., 100.), command=-n)
                self.assertFalse(t.reached_exit)
                trace.approach_exit()
                self.assertLess(t.reached_exit_s, t.down_started_s)
                trace.step(e.origin - .1*n, command=n, top=(0., 220.), lead=e.origin + .1*n)
                trace.step(e.origin - .02*n, command=n, ground=(210., 0.), lead=e.origin + .2*n)
                self.assertTrue(t.swing and t.landed and not t.crossed)
                for _ in range(3):
                    trace.step(e.origin + .2*n, ground=(110., 100.), velocity=n*1.65, z=1.)
                self.assertTrue(t.off_platform and t.controlled and not t.jumped)
                self.assertTrue(t.down_recovered and t.bearing and not t.wrong_edge)
                self.assertAlmostEqual(t.exit_speed_mps, 1.65)
                self.assertLess(t.up_recovered_s, t.landed_s)
                self.assertLess(t.landed_s, t.crossed_s)
                self.assertLess(t.crossed_s, t.down_recovered_s)
                trace.step(e.origin + .5*n + e.width*e.tangent, ground=(100., 100.), z=1.)
                self.assertTrue(t.bearing and not t.wrong_edge)
                # Falling later cannot erase either physical recovery.
                trace.step(e.origin + .3*n, ground=(100., 100.), z=1., fall=True)
                self.assertTrue(t.fallen and t.down_recovered and t.up_recovered and not t.bearing)
                json.dumps(t.events(), allow_nan=False)

    def test_no_false_success_for_speed_flight_wrong_edge_or_missing_intent(self):
        for kind in ("speed", "flight", "wrong", "no_intent", "low", "no_support"):
            with self.subTest(kind=kind):
                trace = Trace(self.model, "-Y", down_only=True)
                t, e = trace.t, trace.goal
                n = e.normal
                if kind == "no_intent":
                    trace.step(e.origin - .1*n, top=(100., 100.), command=-n)
                else:
                    trace.approach_exit()
                if kind == "wrong":
                    trace.step(e.origin + 3.*e.tangent - .1*n)
                if kind == "flight":
                    trace.step(e.origin - .1*n, top=(0., 220.), lead=e.origin + .1*n)
                    for _ in range(18):
                        trace.step(e.origin - .01*n)
                    self.assertTrue(t.jumped)
                top = (0., 0.) if kind in ("no_support", "flight") else (0., 190.)
                trace.step(e.origin + .01*n, top=top, velocity=n*(1.66 if kind == "speed" else .8))
                for _ in range(9):
                    # A 0.85 m world pelvis height is only 0.60 m above the exit.
                    trace.step(e.origin + .3*n, ground=(130., 120.), z=.85 if kind == "low" else 1.)
                self.assertFalse(t.down_recovered)
                self.assertEqual(t.wrong_edge, kind == "wrong")
                self.assertEqual(t.down_started, kind != "no_intent")

    def test_auxiliary_contact_order_and_oblique_approach(self):
        trace = Trace(self.model)
        t = trace.t
        trace.step(trace.entry - [2., 2.])
        self.assertFalse(t.wrong_edge)
        trace.step(trace.entry - [.2, 0.], knee=True)
        trace.step(trace.entry - [.1, 0.], hand=True)
        self.assertTrue(t.knee and t.hand and not t.hand_to_knee)
        trace.robot.rotation[2, 2] = .25
        for _ in range(4):
            trace.step(trace.entry + [.1, 0.], top=(120., 120.), knee=True)
        self.assertTrue(t.hand_to_knee and not t.fallen and not t.up_recovered)
        trace.robot.rotation[2, 2] = 1.
        for _ in range(3):
            trace.step(trace.entry + [.2, 0.], top=(100., 100.))
        self.assertTrue(t.up_recovered)
        trace.step(trace.entry + [.3, 0.], top=(100., 100.), hand=True)
        self.assertFalse(t.bearing)


if __name__ == "__main__":
    unittest.main()
