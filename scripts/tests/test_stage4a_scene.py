"""Stage 4A control history and C.2 phase handling without Isaac Sim."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import torch

from scripts.tests import test_v33c2_training as c2
from scripts.tests.test_depth_timing import load, timing


def load_scene():
    folder = Path("source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1")
    with patch.dict(sys.modules, {
        "isaaclab.managers": NS(ObservationTermCfg=NS),
        "isaaclab.utils": NS(configclass=lambda c: dataclass(c) if c.__name__ == "D435iDepthCfg" else c),
        "isaaclab.sensors": NS(TiledCamera=object, TiledCameraCfg=object),
        "instinctlab.managers": NS(DummyRewardCfg=object),
        "stage4a.composable_height_cfg": NS(HeightPolicyCfg=object),
        "stage4a.composable_v33c2_cfg": NS(ComposableV33C2Env=object, ComposableV33C2EnvCfg=object),
        "stage4a.depth_timing": timing,
        "stage4a.unified_depth_dagger_cfg": NS(
            capture_depth_frame=None, configure_depth_camera=None,
            depth_image=lambda env: env._depth_delivery.read(env.common_step_counter * .02),
        ),
    }):
        sys.modules["stage4a.depth_distillation_utils"] = load("depth_math", folder / "depth_distillation_utils.py")
        sys.modules["stage4a.d435i_camera"] = load("camera", folder / "d435i_camera.py")
        return load("stage4a.composable_depth_stage4a_cfg", folder / "composable_depth_stage4a_cfg.py")


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = load_scene()
        c2.TrainingTests.setUpClass()

    def test_queue_history_and_local_reset(self):
        image = torch.zeros(2, 32, 48)
        queue = timing.DepthDelivery(image, 0, 1/30, (.02, .02), 0, 0)
        env = NS(cfg=self.scene.ComposableDepthStage4AEnvCfg(), _depth_history=None,
                 _depth_delivery=queue, _depth_reset_ids=None, common_step_counter=0)
        observe = self.scene.tapped_depth
        self.assertEqual(observe(env).shape, (2, 4, 32, 48))
        clock = timing.CaptureClock(1/30)
        for tick in range(1, 14):
            for _ in range(4):
                if clock.tick(.005):
                    queue.push(queue.ids, torch.full_like(image, clock.frames), clock.now)
            env.common_step_counter = tick
            obs = observe(env)
            self.assertIs(obs, observe(env))
        # Ticks 1,7,11,13 read the latest captures at least 20 ms old.
        self.assertEqual(obs[0, :, 0, 0].tolist(), [0, 3, 6, 7])
        reset = env._depth_reset_ids = torch.tensor([1])
        queue.reset(reset, image[reset] + 99, clock.now)
        torch.testing.assert_close(observe(env)[0], obs[0])
        self.assertTrue((observe(env)[1] == 99).all())
        env.common_step_counter += 1
        self.assertTrue((observe(env)[1] == 99).all())
        times = env._depth_history.read()[1]
        self.assertEqual(times[1].unique().numel(), 1)
        self.assertEqual(times[0].unique().numel(), 4)

    def test_old_taps_and_metadata(self):
        cfg = self.scene.ComposableDepthStage4AEnvCfg()
        cfg.depth_taps = (3, 2, 1, 0)
        meta = self.scene.camera_metadata(cfg)
        self.assertEqual(meta["depth_taps"], [3, 2, 1, 0])
        self.assertGreater(meta["depth_camera"]["fx"], 0)
        self.assertNotIn("calibration_file", meta["depth_camera"])
        image = torch.zeros(1, 32, 48)
        history = timing.TappedDepthHistory(image, torch.zeros(1), meta["depth_taps"])
        for i in range(8):
            history.append(image + i, torch.tensor([i]))
        self.assertEqual(history.read()[0][0, :, 0, 0].tolist(), [4, 5, 6, 7])

    @torch.inference_mode()
    def test_final_geometry_and_outgoing_events_without_ppo(self):
        with patch.object(c2, "V33C2State", self.scene.DepthStage4AState):
            s, buf, ids, _ = c2.TrainingTests().scene(200)
        starts = s.draw(ids)
        self.assertEqual(s.group.bincount().tolist(), [80, 60, 60])
        self.assertTrue((starts.level == 2).all())
        self.assertEqual(buf.sizes.levels, [2, 2])
        self.assertEqual(buf.heights.levels, [2, 2])
        cmd = torch.zeros_like(s.entry_command)
        cmd[:, 0] = .8
        root = torch.zeros_like(cmd)
        root[:, 0] = -s.trigger_distance
        s.reset(ids, starts, root, torch.zeros_like(starts.yaw))
        s.commands.requires_cross[s.up] = True
        s.commands.at_hand[s.up] = True
        s.commands.switch_step[s.up] = 11
        s.begin_action(cmd)
        a = c2.base.Trial(s.group.tolist())
        a.s.hand_top[s.up, 0] = True
        s.advance(a.s, buf.terrain.top, a.yaw, cmd, cmd, None)
        self.assertTrue((s.step_info["phase"][s.up] == 2).all())
        self.assertTrue((s.commands.switch_step[s.up] == 1).all())
        a.s.hand_top.zero_()
        a.s.root[s.up] = torch.tensor([.38, 0., .76])
        a.s.top_load[s.up] = 150.
        s.double[s.up] = s.limits.steps - 1
        s.advance(a.s, buf.terrain.top, a.yaw, cmd, cmd, None)
        self.assertTrue(s.step_info["recovered"][s.up].all())
        self.assertTrue((s.step_info["phase"][s.up] == 2).all())
        self.assertTrue((s.tick == 2).all())
        s.post_ticks[s.up] = s.post_length[s.up] - 1
        s.valid_tail[s.up] = s.response_ticks[s.up] = s.tail
        s.advance(a.s, buf.terrain.top, a.yaw, cmd, cmd, None)
        s.reset(ids, starts, root, starts.yaw)
        self.assertTrue((s.step_info["phase"][s.up] == 3).all())
        self.assertTrue(s.step_info["recovered"][s.up].all())
        self.assertTrue(s.step_info["success"][s.up].all())
        self.assertFalse(s.stats._steps)


if __name__ == "__main__":
    unittest.main()
