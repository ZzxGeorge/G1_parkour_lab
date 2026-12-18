"""CPU checks for on-demand renders and delayed depth delivery."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
timing = load("timing", "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/depth_timing.py")
step_module = load("scheduled", "source/instinctlab/instinctlab/envs/scheduled_camera_step.py")


class TimingTests(unittest.TestCase):
    def test_30hz_without_drift_and_random_phase(self):
        for phase in (0, .012, .032):
            clock = timing.CaptureClock(1/30, phase)
            for _ in range(20000):
                if clock.tick(.005):
                    error = clock.now-(clock.frames/30-phase)
                    self.assertGreaterEqual(error, -1e-8)
                    self.assertLess(error, .005+1e-8)
            self.assertEqual(clock.frames, 3000)

    def test_delay_hold_drop_and_partial_reset(self):
        initial = torch.zeros(2,2,2)
        queue = timing.DepthDelivery(initial,0,1/30,(.02,.02),0,0)
        queue.push(queue.ids, torch.ones_like(initial), .035)
        self.assertTrue((queue.read(.04)==0).all())
        self.assertTrue((queue.read(.06)==1).all())
        queue.push(queue.ids, torch.full_like(initial,2), .07)
        queue.reset(torch.tensor([1]), torch.full((1,2,2),9.), .08)
        self.assertTrue((queue.read(.10)[0]==2).all())
        self.assertTrue((queue.read(.10)[1]==9).all())
        queue.drop_prob = 1
        queue.push(queue.ids, torch.full_like(initial,3), .105)
        self.assertTrue((queue.read(.2)[0]==2).all())

    def test_newest_arrived_not_newest_captured(self):
        queue = timing.DepthDelivery(torch.zeros(1,1,1),0,1/30,(0,.04),0,0)
        queue.base_delay[:] = .04
        queue.push(queue.ids, torch.ones(1,1,1), .035)
        queue.base_delay[:] = 0
        queue.push(queue.ids, torch.full((1,1,1),2.), .07)
        self.assertEqual(queue.read(.07).item(),2)
        self.assertEqual(queue.read(.08).item(),2)  # Late old packet must not regress.

    def test_real_step_schedule_and_reset_render_order(self):
        events = []
        noop = lambda *a, **k: None
        env = NS(device="cpu", cfg=NS(decimation=4,num_rerenders_on_reset=1), physics_dt=.005,step_dt=.02,
                 _sim_step_counter=0,common_step_counter=0,episode_length_buf=torch.zeros(1),extras={},
                 _depth_capture_clock=timing.CaptureClock(1/30))
        env.action_manager = NS(process_action=noop,apply_action=noop)
        env.recorder_manager = NS(active_terms=[],record_pre_step=noop,record_post_physics_decimation_step=noop,
                                  record_pre_reset=noop,record_post_reset=noop)
        class Scene:
            def __getitem__(self, name): return NS(capture=lambda: events.append("capture"))
            def write_data_to_sim(self): pass
            def update(self, dt): events.append("scene")
        env.scene = Scene()
        env.sim = NS(step=lambda **k: events.append("physics"),render=lambda: events.append("render"),has_rtx_sensors=lambda: True)
        env._capture_depth_frame = lambda: events.append("enqueue")
        env.termination_manager = NS(compute=lambda: torch.tensor([False]),terminated=torch.tensor([False]),time_outs=torch.tensor([False]))
        env.reward_manager = NS(compute=lambda **k: torch.zeros(1))
        env.command_manager = NS(compute=noop)
        env.event_manager = NS(available_modes=[])
        env.observation_manager = NS(compute=lambda **k: events.append("observe"))
        env._reset_idx = lambda ids: events.append("reset")
        for _ in range(50): step_module.scheduled_camera_step(env,torch.zeros(1))
        self.assertEqual(events.count("physics"),200)
        self.assertEqual(events.count("render"),30)
        self.assertEqual(events.count("capture"),30)
        self.assertEqual(events.count("observe"),50)
        for i, event in enumerate(events):
            if event == "capture": self.assertEqual(events[i-2:i+2],["render","scene","capture","enqueue"])
        env.termination_manager.compute = lambda: torch.tensor([True])
        events.clear()
        step_module.scheduled_camera_step(env,torch.zeros(1))
        self.assertEqual(events[-3:],["reset","render","observe"])


if __name__ == "__main__": unittest.main()
