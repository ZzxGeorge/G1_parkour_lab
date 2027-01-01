"""Inspect raw or IK-corrected Step35 at the actual 50 Hz teacher decision times."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "source/instinct_rl")]
from scripts.composable_parkour.replay_parkour import Clip, Playback, SPEEDS, launch
from instinct_rl.composable_parkour.reference import Alignment, mirror_joints, original_box
from instinct_rl.composable_parkour.step35_ik import CACHE_PATH, JOINTS, LINKS, load_raw
from instinct_rl.composable_parkour.step35_motion import CONTROL_HZ, GROUPS, WINDOWS, Step35Cache, _slerp, source_clock
from instinct_rl.composable_parkour.step35_terrain import PLATFORM_THICKNESS, Step35TerrainSettings


class Step35Clip(Clip):
    def __init__(self, group, terrain, alpha, delta, raw):
        g = GROUPS.index(group)
        part = group.split("_")[0]
        first, _, start, _, end = WINDOWS[g // 2]
        motion = load_raw(part)
        scene = original_box(motion)
        edge = scene.entry if g < 2 else scene.exit
        self.name = f"Step35 / {group} / {'raw' if raw else 'support IK'} / {terrain}"
        self.path = motion.path if raw else CACHE_PATH
        self.fps, self.alpha = CONTROL_HZ, alpha
        time = torch.arange(end - start + 2) / CONTROL_HZ
        frames, valid, _ = source_clock(torch.tensor(start), torch.tensor(end), torch.tensor(alpha), time)
        frames = frames[valid]
        self.frames = frames.numpy()
        if raw:
            self.joint_names = motion.joint_names
            local = frames - first
            a, b = local.long(), local.ceil().long()

            def interpolate(values, interp=torch.lerp):
                x = torch.as_tensor(values)
                return interp(x[a], x[b], (local - a)[:, None].to(x)).numpy()

            self.root_pos = interpolate(motion.root_pos)
            self.root_quat = interpolate(motion.root_quat, _slerp)
            self.joint_pos = interpolate(motion.joint_pos)
            if g % 2:
                align = Alignment(edge, edge, True)
                self.root_pos = align.points(self.root_pos)
                self.root_quat = align.orientations(self.root_quat)
                self.joint_pos = mirror_joints(self.joint_pos, self.joint_names)
        else:
            cache = Step35Cache(JOINTS, LINKS)
            data = cache.sample(torch.full_like(frames, g, dtype=torch.long), frames,
                                torch.full_like(frames, delta), torch.full_like(frames, alpha))
            self.joint_names = list(JOINTS)
            self.root_pos, self.root_quat, self.joint_pos = (
                data[k].numpy() for k in ("base_pos_w", "base_quat_w", "joint_pos"))

        if terrain == "original":
            center, size = scene.box_pos.copy(), scene.box_size.copy()
            center[2] += delta / 2
            size[2] += delta
        else:
            length, width = Step35TerrainSettings().sizes[0 if terrain == "square" else -1]
            center = edge.origin + edge.forward * (.5 * length if g < 2 else -.5 * length)
            center[2] += delta - .5 * PLATFORM_THICKNESS
            size = np.array([width, length, PLATFORM_THICKNESS])
        self._build_scene([(center, scene.box_quat, size)])


class ReferencePlayback(Playback):
    def hud(self):
        clip = self.clip
        status = "Paused" if self.paused else "Playing"
        return (f"{clip.name}\nBIN {clip.frames[self.frame]:.2f} / {clip.frames[-1]:.0f}    "
                f"alpha {clip.alpha:g}    step {self.frame}/{clip.end}\n"
                f"{clip.data.time:.3f} s    {status} {self.speed:g}x    {'Loop' if self.loop else 'Once'}",
                "Left / Right: step    Up / Down: display speed    Space pause    R restart\n"
                "L loop    F follow    V side    K points    Esc quit")

    def save(self):
        pass  # A generated teacher trajectory is not a PHP playlist entry.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default=GROUPS[0])
    parser.add_argument("--terrain", choices=("original", "square", "short"), default="square")
    parser.add_argument("--raw", action="store_true", help="Uncorrected BIN motion on the nominal terrain")
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--height-delta", type=float, default=0.)
    parser.add_argument("--speed", type=float, choices=SPEEDS, default=1.)
    parser.add_argument("--keypoints", action="store_true")
    parser.add_argument("--headless", action="store_true", help="Exercise all MuJoCo poses without a viewer")
    args = parser.parse_args()
    if not .85 <= args.alpha <= 1. or not -.04 <= args.height_delta <= .04:
        parser.error("Use alpha in [0.85, 1] and height-delta in [-0.04, 0.04] m")
    if args.raw and args.height_delta:
        parser.error("The original motion was recorded at height-delta=0")
    clip = Step35Clip(args.group, args.terrain, args.alpha, args.height_delta, args.raw)
    print(f"{clip.name}  BIN {clip.frames[0]:g}..{clip.frames[-1]:g}  {clip.end} steps  "
          f"{clip.end / CONTROL_HZ:.3f} s  alpha={clip.alpha:g}  H={clip.tops[0]:.6f} m")
    if args.headless:
        for frame in range(clip.num_frames):
            clip.show(frame)
            if not np.isfinite(clip.data.xpos).all():
                raise ValueError(f"Non-finite FK at step {frame}")
    else:
        launch(parser, args, clip.path, ReferencePlayback(clip, args.speed, args.keypoints))


if __name__ == "__main__":
    main()
