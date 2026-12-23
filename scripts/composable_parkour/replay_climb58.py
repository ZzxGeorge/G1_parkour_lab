"""Kinematic replay of one Climb58 segment. No policy, dynamics or contact force labels."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import sys
import time

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.sim2sim.robot import load_rev10_spec
from instinct_rl.composable_parkour.reference import WINDOWS, build_scenes, load_motion, relocate


def build_model(scene):
    spec = load_rev10_spec()
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.rgba[3] = 0.
    world = spec.worldbody
    world.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1], rgba=[.25, .3, .36, 1])
    world.add_geom(name="platform", type=mj.mjtGeom.mjGEOM_BOX, size=scene.box_size / 2,
                   pos=scene.box_pos, quat=scene.box_quat, rgba=[.23, .53, .62, 1])
    world.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, -2, 4], dir=[.3, .5, -1],
                    diffuse=[.65, .65, .65], castshadow=True)
    return spec.compile()


def source_poses(model, motion):
    # Keep the original frame numbers. MuJoCo's tree order can differ from NPZ order.
    poses = np.empty((motion.num_frames, model.nq))
    root = model.joint("floating_base_joint").qposadr[0]
    poses[:, root:root+3] = motion.root_pos
    poses[:, root+3:root+7] = motion.root_quat
    poses[:, [model.joint(j).qposadr[0] for j in motion.joint_names]] = motion.joint_pos
    return poses


def verify_fk(model, motion, poses, start, end):
    links = [f"{side}_{part}_link" for part in ("ankle_roll", "knee", "wrist_yaw") for side in ("left", "right")]
    indices = [model.body(link).id for link in links]
    data = mj.MjData(model)
    reference = np.stack([motion.body_pos[link][start:end+1] for link in links], axis=1)
    actual = np.empty_like(reference)
    for i, frame in enumerate(range(start, end + 1)):
        data.qpos[:] = poses[frame]
        mj.mj_kinematics(model, data)
        actual[i] = data.xpos[indices]
    error = np.linalg.norm(actual - reference, axis=-1).reshape(-1, 3, 2)
    maxima = error.max(axis=(0, 2))
    print("Max FK error (m) " + " ".join(f"{k}={v:.3g}" for k, v in zip(("ankle", "knee", "wrist"), maxima)))
    if not np.all(maxima < 1e-6):
        raise RuntimeError("MuJoCo FK disagrees with the relocated reference")
    return maxima


def replay(model, motion, poses, edge, start, end, speed):
    from mujoco import viewer

    data = mj.MjData(model)
    keys = SimpleQueue()
    data.qpos[:] = poses[start]
    mj.mj_forward(model, data)
    print("Space: pause/resume   [ / ]: step   R: replay   Close the window to quit")
    with viewer.launch_passive(model, data, key_callback=keys.put) as window:
        with window.lock():
            window.cam.lookat[:] = motion.root_pos[start:end+1].mean(axis=0)
            window.cam.distance = 4.
            window.cam.elevation = -18.
            window.cam.azimuth = np.degrees(np.arctan2(edge.forward[1], edge.forward[0])) - 70.
        frame, paused = start, False
        previous = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            if not paused:
                frame = min(end, frame + (now - previous) * speed * motion.fps)
            previous = now
            while not keys.empty():
                key = keys.get()
                if key == ord(" "):
                    paused = not paused
                elif key in (ord("["), ord("]")):
                    paused = True
                    frame = min(end, max(start, int(frame) + (1 if key == ord("]") else -1)))
                elif key == ord("R"):
                    frame, paused = start, False
            # Hold the final pose. A 3 m platform has no recorded connection between edges.
            data.qpos[:] = poses[int(frame)]
            data.time = int(frame) / motion.fps
            mj.mj_forward(model, data)
            window.sync()
            time.sleep(1 / 120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("short", "up_only", "down_only", "straight", "left", "right"),
                        default="short")
    parser.add_argument("--part", choices=WINDOWS, help="Defaults to full for short, up for up_only, otherwise down.")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--offset", type=float, default=0., help="Move the descent anchor along the edge (m, left positive)")
    parser.add_argument("--start-frame", type=int, help="Absolute 0-based source frame within the segment")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--headless", action="store_true", help="Check all selected poses without opening a viewer")
    args = parser.parse_args()
    source = load_motion()
    scene = build_scenes(source)[args.scene]
    part = args.part or scene.parts[-1]
    if part not in scene.parts:
        parser.error(f"{scene.name} supports {', '.join(scene.parts)}")
    if args.offset:
        if part != "down":
            parser.error("--offset selects an exit for descent")
        scene = scene.with_exit(args.scene if args.scene in ("left", "right") else "straight", args.offset)
    first, end = WINDOWS[part]
    start = args.start_frame if args.start_frame is not None else first
    if not first <= start <= end:
        parser.error(f"--start-frame must be in [{first}, {end}]")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    motion = relocate(source, scene, part, mirror=args.mirror)
    model = build_model(scene)
    poses = source_poses(model, motion)
    print(f"{scene.name}/{part} mirror={args.mirror} frames={start}..{end} fps={motion.fps:g}")
    if args.headless:
        verify_fk(model, motion, poses, start, end)
    else:
        edge = scene.exit if part == "down" else scene.entry
        replay(model, motion, poses, edge, start, end, args.speed)


if __name__ == "__main__":
    main()
