"""Check whether the Climb58 box collider survives repeated episode resets.

Run with Isaac Lab on the training machine. Drop either a small sphere or the
G1 robot onto the blue box after each reset; no policy checkpoint is needed.
Compare play and training scenes with ``--mode play`` and ``--mode train``.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("play", "train"), default="play")
parser.add_argument("--probe", choices=("sphere", "sphere_side", "robot"), default="sphere")
parser.add_argument("--radius", type=float, default=0.05, help="Sphere radius in meters; G1 foot collision spheres use 0.005.")
parser.add_argument("--cycles", type=int, default=6)
parser.add_argument("--steps", type=int, default=80, help="50 Hz policy steps per drop")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from instinctlab.envs import InstinctRlEnv
from instinctlab.tasks.shadowing.perceptive.config.g1.perceptive_parkour_cfg import (
    CLIMB_BOXES,
    CLIMB_FILE,
    G1ParkourClimb58EnvCfg,
    G1ParkourClimb58EnvCfg_PLAY,
)


def main():
    if args.cycles < 2 or args.steps < 20:
        parser.error("Use at least two cycles and 20 steps per cycle.")
    if args.radius <= 0:
        parser.error("--radius must be positive.")

    env_cfg = G1ParkourClimb58EnvCfg_PLAY() if args.mode == "play" else G1ParkourClimb58EnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args.device

    if args.probe in ("sphere", "sphere_side"):
        # Test the box independently of the G1 collision shapes and policy.
        radius = args.radius
        env_cfg.scene.collision_probe = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CollisionProbe",
            spawn=sim_utils.SphereCfg(
                radius=radius,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
        )
    # Keep the zero-action robot from causing an automatic reset mid-drop.
    for name in (
        "illegal_reset_contact",
        "base_pos_too_far",
        "base_pg_too_far",
        "link_pos_too_far",
        "dataset_exhausted",
        "out_of_border",
    ):
        if hasattr(env_cfg.terminations, name):
            setattr(env_cfg.terminations, name, None)
    env_cfg.events.bin_fail_counter_smoothing = None
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    env_cfg.curriculum.beyond_adaptive_sampling = None

    env = InstinctRlEnv(cfg=env_cfg)
    try:
        box_size = CLIMB_BOXES[CLIMB_FILE][2]
        expected_top = CLIMB_BOXES[CLIMB_FILE][0][2] + box_size[2] / 2
        env_ids = torch.tensor([0], device=env.device)
        zero_action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
        print(
            f"[probe] mode={args.mode}, probe={args.probe}, clip={CLIMB_FILE}, "
            f"expected box top={expected_top:.3f} m",
            flush=True,
        )
        for cycle in range(1, args.cycles + 1):
            env.reset()
            box = env.scene["vault_box"]
            robot = env.scene["robot"]
            box_pose = box.data.root_pose_w[0].clone()
            box_top = float(box_pose[2]) + box_size[2] / 2
            robot_pose = robot.data.root_pose_w[0].clone().unsqueeze(0)
            robot_start_pos = robot_pose[0, :3].clone()
            if args.probe in ("sphere", "sphere_side"):
                # Training may reset the robot on top of the box. Move it away.
                robot_pose[0, :2] = box_pose[:2] + 100.0
            else:
                # Feet start about 10 cm above the box. The robot's default
                # standing pose is used on every cycle, independent of motion.
                robot_pose[0, :2] = box_pose[:2]
                robot_pose[0, 2] = box_top + 0.86
                robot_pose[0, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
            robot.write_root_pose_to_sim(robot_pose, env_ids=env_ids)
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device), env_ids=env_ids)
            if args.probe in ("sphere", "sphere_side"):
                sphere = env.scene["collision_probe"]
                probe_pose = torch.zeros((1, 7), device=env.device, dtype=box_pose.dtype)
                probe_velocity = torch.zeros((1, 6), device=env.device)
                if args.probe == "sphere":
                    probe_pose[0, :2] = box_pose[:2]
                    probe_pose[0, 2] = box_top + 0.6
                else:
                    # Fire the sphere at the front (-local y) face, below the
                    # top. This checks the surface the leading foot approaches.
                    w, x, y, z = [float(v) for v in box_pose[3:7]]
                    sin_yaw = 2.0 * (w * z + x * y)
                    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
                    front_to_box = torch.tensor((-sin_yaw, cos_yaw), device=env.device)
                    probe_pose[0, :2] = box_pose[:2] - front_to_box * (box_size[1] / 2 + 0.35)
                    probe_pose[0, 2] = box_pose[2] + 0.15
                    probe_velocity[0, :2] = front_to_box * 2.0
                    first_side_penetration = None
                    max_local_y_in_height = float("-inf")
                probe_pose[0, 3] = 1.0
                sphere.write_root_pose_to_sim(probe_pose, env_ids=env_ids)
                sphere.write_root_velocity_to_sim(probe_velocity, env_ids=env_ids)
            else:
                robot.write_joint_state_to_sim(
                    robot.data.default_joint_pos[env_ids],
                    torch.zeros_like(robot.data.default_joint_pos[env_ids]),
                    env_ids=env_ids,
                )
                foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
                foot_ids = [robot.body_names.index(name) for name in foot_names]
                sensor = env.scene.sensors["contact_forces"]
                sensor_ids = [sensor.body_names.index(name) for name in foot_names]
                first_box_level_contact = None
                peak_box_level_force = 0.0
                samples = []
            for step in range(1, args.steps + 1):
                env.step(zero_action)
                if args.probe == "sphere_side" and step <= 20:
                    sphere_pos = sphere.data.root_pos_w[0]
                    displacement_xy = sphere_pos[:2] - box_pose[:2]
                    local_y = float((displacement_xy * front_to_box).sum())
                    within_box_height = abs(float(sphere_pos[2] - box_pose[2])) < box_size[2] / 2 - radius
                    if within_box_height:
                        max_local_y_in_height = max(max_local_y_in_height, local_y)
                        if local_y > -box_size[1] / 2 + radius and first_side_penetration is None:
                            first_side_penetration = step
                if args.probe == "robot":
                    feet = robot.data.body_pos_w[0, foot_ids]
                    forces = sensor.data.net_forces_w[0, sensor_ids].norm(dim=-1)
                    # Count only contacts while the ankle is near/above the
                    # box top; ground contacts after a fall do not count.
                    box_level_forces = torch.where(feet[:, 2] > box_top - 0.05, forces, 0.0)
                    peak = float(box_level_forces.max())
                    if peak > 10.0 and first_box_level_contact is None:
                        first_box_level_contact = step
                    peak_box_level_force = max(peak_box_level_force, peak)
                    if step in (1, 5, 10, 20, 40, args.steps):
                        samples.append(
                            (step, round(float(robot.data.root_pos_w[0, 2]), 3),
                             [round(float(v), 3) for v in feet[:, 2]],
                             [round(float(v), 1) for v in forces])
                        )
            final_box_pose = box.data.root_pose_w[0]
            if args.probe == "sphere":
                final_probe_pos = sphere.data.root_pos_w[0].clone()
                final_z = float(sphere.data.root_pos_w[0, 2])
                result = "BOX_LEVEL" if final_z > box_top - 0.1 else "BELOW_BOX_TOP"
                print(
                    f"[probe] cycle={cycle} reset_box_pos={box_pose[:3].tolist()} "
                    f"final_box_pos={final_box_pose[:3].tolist()} "
                    f"robot_start_pos={robot_start_pos.tolist()} "
                    f"box_top={box_top:.3f} probe_final_pos={final_probe_pos.tolist()} result={result}",
                    flush=True,
                )
            elif args.probe == "sphere_side":
                result = "SIDE_PENETRATED" if first_side_penetration is not None else "SIDE_BLOCKED"
                print(
                    f"[probe] cycle={cycle} box_top={box_top:.3f} "
                    f"first_side_penetration_step={first_side_penetration} "
                    f"max_local_y_in_height={max_local_y_in_height:.3f} "
                    f"face_local_y={-box_size[1] / 2:.3f} result={result}",
                    flush=True,
                )
            else:
                print(
                    f"[probe] cycle={cycle} box_top={box_top:.3f} "
                    f"first_box_level_contact_step={first_box_level_contact} "
                    f"peak_box_level_foot_force_N={peak_box_level_force:.1f} "
                    f"samples=(step, pelvis_z, [foot_z], [foot_force_N])={samples}",
                    flush=True,
                )
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
