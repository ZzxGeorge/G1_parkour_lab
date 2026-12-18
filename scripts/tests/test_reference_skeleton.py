"""Reference overlay must agree with reward targets, including resets and box yaw."""

import sys
import types
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from test_masked_transition import CONFIG, BODIES, fake_env, load, task


package = types.ModuleType("skeleton_test_package")
package.__path__ = [str(CONFIG)]
package.masked_transition_utils = task
sys.modules[package.__name__] = package
overlay = load(package.__name__ + ".reference_skeleton", CONFIG / "reference_skeleton.py")


class ReferenceSkeletonTests(unittest.TestCase):
    def test_matches_reward_at_start_climb_end_and_after_reset(self):
        env = fake_env()
        positions = torch.tensor(np.stack([env._motion.body_pos[n] for n in overlay.BODY_NAMES], 1),
                                 dtype=torch.float32)
        ids = torch.tensor([2, 3])
        box = env.scene["vault_box"].data
        box.root_quat_w = task.quat_mul(task.yaw_quaternion(torch.full((4,), .37)), box.root_quat_w)
        box.root_pos_w += torch.tensor([.25, -.41, .12])
        common = [overlay.BODY_NAMES.index(n) for n in BODIES]
        for phase, steps in [(task.APPROACH, 17), (task.CLIMB, 37),
                             (task.EXIT, 220), (task.CLIMB, 0)]:
            env._phase[:] = phase
            env.episode_length_buf[:] = steps
            # Freeze the synthetic mask while checking the real reference clock.
            env._task_state_stamp = env.common_step_counter
            expected = task.transform_reference(env, task.interpolate_motion(env, task.reference_time(env)))
            actual = overlay.sample_skeleton(env, positions, ids)
            torch.testing.assert_close(actual[:, common], expected["body_pos"][ids])

    def test_draws_only_transition_and_clears_old_frame(self):
        env = fake_env()
        env.cfg.reference_skeleton_max_envs = 1
        renderer = object.__new__(overlay.ReferenceSkeleton)
        renderer.positions = torch.tensor(np.stack([env._motion.body_pos[n] for n in overlay.BODY_NAMES], 1),
                                          dtype=torch.float32)
        renderer.draw = Mock()
        renderer.update(env)
        renderer.draw.clear_lines.assert_called_once()
        renderer.draw.clear_points.assert_called_once()
        args = renderer.draw.draw_lines.call_args.args
        self.assertEqual(len(args[0]), len(overlay.EDGES))
        expected = overlay.sample_skeleton(env, renderer.positions, torch.tensor([2]))[0]
        torch.testing.assert_close(torch.tensor(args[0][0]), expected[overlay.EDGES[0][0]])
        env.cfg.reference_skeleton_max_envs = 0
        renderer.update(env)
        self.assertEqual(renderer.draw.draw_lines.call_count, 1)
        self.assertEqual(renderer.draw.clear_lines.call_count, 2)


if __name__ == "__main__":
    unittest.main()
