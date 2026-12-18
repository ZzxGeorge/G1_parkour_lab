"""Print the two spatial boundaries directly from the reference NPZ (no Isaac Sim needed)."""

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--npz", type=Path, default=ROOT / "source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions/parkour/climb_58/climb_58_clip_02_retargeted.npz")
parser.add_argument("--urdf", type=Path, default=ROOT / "source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf")
parser.add_argument("--start_fraction", type=float, default=.12)
parser.add_argument("--goal_extra_distance", type=float, default=2.)


def main():
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("masked_motion_inspection", CONFIG / "masked_transition_motion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    motion = module.TransitionMotion(args.npz, args.urdf, args.start_fraction)
    print(f"NPZ: {motion.path}")
    print(f"Frames={motion.num_frames}, fps={motion.fps:g}, start={motion.start_time:.4f} s, final={motion.end_time:.4f} s")
    print("Signed distance: s=0 at the front face; positive points through the box.")
    print(f"climb entry: s={motion.entry_s:.6f} m; position={motion.start_pos.tolist()}")
    print(f"climb exit:  s={motion.exit_s:.6f} m; position={motion.end_pos.tolist()}")
    print(f"goal: s={motion.exit_s + args.goal_extra_distance:.6f} m; "
          f"position={(motion.end_pos + motion.normal * args.goal_extra_distance).tolist()}")


if __name__ == "__main__":
    main()
