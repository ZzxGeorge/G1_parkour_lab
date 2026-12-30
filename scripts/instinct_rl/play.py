"""Script to play a checkpoint if an RL agent from Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

# local imports
import cli_args  # isort: skip

STAGE4A_TASK = "Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-v0"
STAGE4A_PLAY_TASK = "Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-Play-v0"
STAGE4A1_TASK = "Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-v0"
STAGE4A1_PLAY_TASK = "Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-Play-v0"
STAGE5A_TASK = "Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-v0"
STAGE5A_PLAY_TASK = "Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-Play-v0"
STAGE5A1_TASK = "Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-v0"
STAGE5A1_PLAY_TASK = "Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-Play-v0"
DEPTH_PLAY = {STAGE4A1_TASK: STAGE4A1_PLAY_TASK, STAGE5A_TASK: STAGE5A_PLAY_TASK, STAGE5A1_TASK: STAGE5A1_PLAY_TASK}

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=3000, help="Length of the recorded video (in steps).")
parser.add_argument("--video_start_step", type=int, default=0, help="Start step for the simulation.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed environment startup randomization for playback.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--play_group", choices=("all", "loco", "up", "down"), default="all",
                    help="Natural-start playback group for the 6612D visual policies.")
parser.add_argument("--show_depth_camera", action="store_true", help="Preview the visual actor's four depth inputs.")
parser.add_argument(
    "--stage2_approach_box",
    action="store_true",
    help="For Stage II Play, start on the box face centerline, face it squarely, and use command [1, 0, 0].",
)
parser.add_argument(
    "--stage2_teacher_takeover_step",
    type=int,
    default=None,
    help="For Stage II Play, let the student act for this many steps, then switch the Climb environment to its teacher.",
)
parser.add_argument(
    "--stage2_teacher_checkpoint",
    type=str,
    default=None,
    help="Exact Climb58 teacher model_*.pt for takeover; defaults to STAGE2_CLIMB58_CHECKPOINT.",
)
parser.add_argument(
    "--stage2_takeover_start_fraction",
    type=float,
    default=0.70,
    help="Fixed Climb58 clip start fraction for teacher takeover diagnostics (default: 0.70).",
)
parser.add_argument(
    "--stage2_takeover_episodes",
    type=int,
    default=6,
    help="Number of Climb58 episodes to run for teacher takeover diagnostics (default: 6).",
)
parser.add_argument("--exportonnx", action="store_true", default=False, help="Export policy as ONNX model.")
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
parser.add_argument("--no_resume", default=None, action="store_true", help="Force play in no resume mode.")
# custom play arguments
parser.add_argument("--env_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--agent_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--sample", action="store_true", default=False, help="Sample actions instead of using the policy.")
parser.add_argument(
    "--disable_obs_noise",
    action="store_true",
    help="Disable policy observation corruption for deterministic playback diagnostics.",
)
parser.add_argument(
    "--freeze_box_raycast",
    action="store_true",
    help="Use the box's initial pose for ray casting during fixed-box playback diagnostics.",
)
parser.add_argument(
    "--forward_after_reset",
    action="store_true",
    help="Refresh physics transforms after episode resets before computing height-scan observations.",
)
parser.add_argument("--zero_act_until", type=int, default=0, help="Zero actions until this timestep.")
parser.add_argument("--max_episodes", type=int, default=None, help="Stop playback after this many completed episodes.")
parser.add_argument(
    "--nominal_physics",
    action="store_true",
    help="Disable startup actuator-gain and body-mass randomization for playback diagnostics.",
)
parser.add_argument(
    "--disable_reference_visualization",
    action="store_true",
    help="Remove the animated reference robot and obstacle from playback diagnostics.",
)
parser.add_argument(
    "--disable_reference_articulation",
    action="store_true",
    help="Keep reference markers and box but omit the physics reference robot during playback.",
)
parser.add_argument(
    "--disable_reference_box",
    action="store_true",
    help="Omit the reference box while keeping any other playback visualization.",
)
parser.add_argument(
    "--disable_reference_markers",
    action="store_true",
    help="Omit motion-reference markers while keeping any other playback visualization.",
)
parser.add_argument(
    "--trace_episodes",
    action="store_true",
    help="Print per-episode observation/action differences and robot/box positions during playback.",
)
parser.add_argument("--climb58-trace", help="Save pre-reset Stage 1B.1 contacts to a new NPZ during single-env trace.")
parser.add_argument(
    "--keyboard_control",
    action="store_true",
    help="Control one environment through its velocity_command observation, including command history.",
)
parser.add_argument("--keyboard_forward_speed", type=float, default=1.0, help="W/S forward speed in m/s.")
parser.add_argument("--keyboard_lateral_speed", type=float, default=0.3, help="A/D lateral speed in m/s.")
parser.add_argument("--keyboard_yaw_speed", type=float, default=0.5, help="Q/E yaw speed in rad/s.")
parser.add_argument(
    "--no_terminate", action="store_true", default=False, help="Do not remove termination conditions in simulation."
)
parser.add_argument(
    "--aux_reward",
    action="store_true",
    default=False,
    help="Whether to assign auxiliary rewards to each of the env's reward term.",
)
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)

# Visual checkpoints store the full deployment contract. Export it on
# CPU before importing Isaac Sim, without a scene, camera, teacher or PPO runner.
if "--exportonnx" in sys.argv:
    export_args, _ = parser.parse_known_args()
    export_task = DEPTH_PLAY.get(export_args.task, export_args.task)
    if export_task in (STAGE4A_PLAY_TASK, STAGE4A_TASK, *DEPTH_PLAY.values()):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/instinct_rl"))
        from instinct_rl.composable_parkour.depth_stage4a import export_student_onnx

        if export_task == STAGE5A1_PLAY_TASK:
            from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT_5A1 as EXPERIMENT
            stage = "Stage 5A.1"
        elif export_task == STAGE5A_PLAY_TASK:
            from instinct_rl.composable_parkour.stage5a_checkpoint import EXPERIMENT
            stage = "Stage 5A"
        elif export_task == STAGE4A1_PLAY_TASK:
            from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT_4A1 as EXPERIMENT
            stage = "Stage 4A.1"
        else:
            from instinct_rl.composable_parkour.depth_stage4a import EXPERIMENT
            stage = "Stage 4A"

        checkpoint = Path(export_args.checkpoint).expanduser() if export_args.checkpoint else None
        if export_args.load_run and (checkpoint is None or not checkpoint.is_file()):
            run = Path(export_args.load_run).expanduser()
            if not run.is_dir():
                run = Path("logs/instinct_rl") / EXPERIMENT / run
            if checkpoint is None:
                models = (p for p in run.glob("model_*.pt") if p.stem[6:].isdigit())
                checkpoint = max(models, key=lambda p: int(p.stem[6:]), default=None)
            else:
                checkpoint = run / checkpoint
        if checkpoint is None or not checkpoint.is_file():
            parser.error("ONNX export requires --checkpoint FILE or --load_run RUN [--checkpoint model_N.pt].")
        destination = checkpoint.resolve().parent / "exported" / checkpoint.with_suffix(".onnx").name
        error = export_student_onnx(checkpoint, destination)
        print(f"{stage} ONNX {destination}, metadata {destination.with_suffix('.json')}, max |Δaction|={error:.3g}")
        sys.exit(0)

# append AppLauncher cli args
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.task = DEPTH_PLAY.get(args_cli.task, args_cli.task)
stage2_play_tasks = {
    "Instinct-Unified-Height-Dagger-G1-Play-v0",
    "Instinct-Unified-Height-Dagger-Hist5-G1-Play-v0",
}
if args_cli.stage2_approach_box:
    if args_cli.task not in stage2_play_tasks:
        parser.error("--stage2_approach_box requires a Stage II Play task.")
    if args_cli.env_cfg:
        parser.error("--stage2_approach_box requires the task's Python config; omit --env_cfg.")
if args_cli.stage2_teacher_takeover_step is not None:
    if args_cli.task not in stage2_play_tasks:
        parser.error("--stage2_teacher_takeover_step requires a Stage II Play task.")
    if args_cli.env_cfg or args_cli.agent_cfg:
        parser.error("Teacher takeover requires the task's Python configs; omit --env_cfg and --agent_cfg.")
    if args_cli.stage2_approach_box or args_cli.keyboard_control or args_cli.sample or args_cli.exportonnx:
        parser.error("Teacher takeover cannot be combined with approach-box, keyboard, sampling, or ONNX export modes.")
    if args_cli.trace_episodes or args_cli.no_terminate or args_cli.zero_act_until:
        parser.error("Teacher takeover has its own diagnostics; omit trace, no_terminate, and zero_act_until.")
    if args_cli.stage2_teacher_takeover_step < 0:
        parser.error("--stage2_teacher_takeover_step must be nonnegative.")
    if not args_cli.load_run:
        parser.error("Teacher takeover requires --load_run with a trained Stage II student checkpoint.")
    if not 0.0 <= args_cli.stage2_takeover_start_fraction < 1.0:
        parser.error("--stage2_takeover_start_fraction must be in [0, 1).")
    if args_cli.stage2_takeover_episodes < 1:
        parser.error("--stage2_takeover_episodes must be positive.")
    if args_cli.num_envs not in (None, 2):
        parser.error("Teacher takeover requires --num_envs 2 (one Loco and one Climb58).")
    if not (args_cli.stage2_teacher_checkpoint or os.environ.get("STAGE2_CLIMB58_CHECKPOINT")):
        parser.error("Set --stage2_teacher_checkpoint or STAGE2_CLIMB58_CHECKPOINT for teacher takeover.")
    args_cli.num_envs = 2
if args_cli.max_episodes is not None and (args_cli.max_episodes < 1 or not args_cli.trace_episodes):
    parser.error("--max_episodes requires --trace_episodes and a positive episode count.")
if args_cli.climb58_trace and (
    not args_cli.trace_episodes or not args_cli.load_run or args_cli.task != "Instinct-Perceptive-Parkour-Climb58-G1-Play-v0"
):
    parser.error("--climb58-trace requires the original Climb58 Play task, --load_run and --trace_episodes.")
if args_cli.keyboard_control:
    if args_cli.headless:
        parser.error("--keyboard_control requires a visible Isaac Sim window (omit --headless).")
    if args_cli.num_envs not in (None, 1):
        parser.error("--keyboard_control requires --num_envs 1.")
    if min(args_cli.keyboard_forward_speed, args_cli.keyboard_lateral_speed, args_cli.keyboard_yaw_speed) <= 0:
        parser.error("Keyboard speeds must be positive.")
    args_cli.num_envs = 1
# always enable cameras to record video
if args_cli.video or args_cli.task in DEPTH_PLAY.values() or (args_cli.task or "").startswith((
    "Instinct-Unified-Depth-Dagger", "Instinct-Masked-Transition-Depth-PPO", "Instinct-Composable-Stage4A-Depth",
)):
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import hashlib
import math
import numpy as np
import time
import torch

from instinct_rl.runners import OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import load_yaml
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401
from instinctlab.managers.reward_manager import MultiRewardManager
from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

# wait for attach if in debug mode
if args_cli.debug:
    # import typing; typing.TYPE_CHECKING = True
    import debugpy

    ip_address = ("0.0.0.0", 6789)
    print("Process: " + " ".join(sys.argv[:]))
    print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
    debugpy.listen(ip_address)
    debugpy.wait_for_client()
    debugpy.breakpoint()


def stage2_takeover_snapshot(raw_env, obs_pack, vault_id, robot_ankle_ids, reference_ankle_ids, box_half_width):
    """Measure the student's state against the live clip and the downstream box edge."""
    scene = raw_env.scene
    robot = scene["robot"]
    motion_ref = scene["motion_reference"]
    reference = motion_ref.reference_frame
    box_state = scene["vault_box"].data.root_state_w[vault_id]
    root_state = robot.data.root_state_w[vault_id]
    ankle_pos = robot.data.body_pos_w[vault_id, robot_ankle_ids]
    ref_ankle_pos = reference.link_pos_w[vault_id, 0, reference_ankle_ids]
    box_forward = math_utils.quat_apply(
        box_state[3:7].unsqueeze(0), box_state.new_tensor([[0.0, 1.0, 0.0]])
    )[0]

    def edge_distance(positions):
        return box_half_width - ((positions[..., :2] - box_state[:2]) * box_forward[:2]).sum(dim=-1)

    root_error = (root_state[:3] - reference.base_pos_w[vault_id, 0]).norm()
    ankle_error = (ankle_pos - ref_ankle_pos).norm(dim=-1)
    contact_sensor = scene.sensors.get("contact_forces")
    contact_forces = None
    if contact_sensor is not None and all(
        name in contact_sensor.body_names for name in ("left_ankle_roll_link", "right_ankle_roll_link")
    ):
        contact_ids = [contact_sensor.body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        contact_forces = contact_sensor.data.net_forces_w[vault_id, contact_ids].norm(dim=-1)
    return {
        "valid": int(obs_pack["teacher_valid_mask"][vault_id].reshape(-1)[0].item()),
        "root_ref_m": float(root_error),
        "ankle_ref_m": [float(value) for value in ankle_error],
        "ankle_edge_m": [float(value) for value in edge_distance(ankle_pos)],
        "pelvis_edge_m": float(edge_distance(root_state[:3])),
        "pelvis_z_m": float(root_state[2]),
        "up_dot": float(1.0 - 2.0 * (root_state[4].square() + root_state[5].square())),
        "ankle_contact_N": [float(value) for value in contact_forces] if contact_forces is not None else None,
    }


def main():
    """Play with Instinct-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: InstinctRlOnPolicyRunnerCfg = cli_args.parse_instinct_rl_cfg(args_cli.task, args_cli)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    agent_cfg.load_run = args_cli.load_run
    standalone_depth = args_cli.task in (STAGE4A_PLAY_TASK, *DEPTH_PLAY.values())
    if standalone_depth and args_cli.checkpoint and os.path.isfile(args_cli.checkpoint):
        resume_path = os.path.abspath(args_cli.checkpoint)
        log_dir = os.path.dirname(resume_path)
    elif agent_cfg.load_run is not None:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(
                os.path.dirname(agent_cfg.load_run), os.path.basename(agent_cfg.load_run), agent_cfg.load_checkpoint
            )
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        log_dir = os.path.dirname(resume_path)
    elif not args_cli.no_resume:
        raise RuntimeError(
            f"\033[91m[ERROR] No checkpoint specified and play.py resumes from a checkpoint by default. Please specify"
            f" a checkpoint to resume from using --load_run or use --no_resume to disable this behavior.\033[0m"
        )
    else:
        print(f"[INFO] No experiment directory specified. Using default: {log_root_path}")
        log_dir = os.path.join(log_root_path, agent_cfg.run_name + "_play")
        resume_path = "model_scratch.pt"

    if args_cli.env_cfg:
        env_cfg = load_yaml(os.path.join(log_dir, "params", "env.yaml"))
    env_cfg = cli_args.update_env_cfg(env_cfg, args_cli)
    cli_args.configure_mirror_frame(env_cfg, args_cli, resume_path if agent_cfg.load_run is not None else None)
    if standalone_depth:
        from instinct_rl.composable_parkour.depth_stage4a import apply_camera_settings, load_student

        if args_cli.env_cfg or args_cli.agent_cfg or args_cli.aux_reward or args_cli.sample:
            raise ValueError("Use the deterministic depth Play config. For TorchScript use export_depth_6612.py.")
        policy, metadata = load_student(resume_path, env_cfg.sim.device)
        apply_camera_settings(env_cfg, metadata)
        if args_cli.task in DEPTH_PLAY.values():
            env_cfg.depth_camera.play_delay_s = .02
        env_cfg.play_group = args_cli.play_group
        env_cfg.show_depth_camera = args_cli.show_depth_camera
    # Playback can also use the training task ID or a saved training config.
    # Keep the overlay disabled in training, but enable it here for depth PPO/DAgger.
    if isinstance(env_cfg, dict):
        if ("show_reference_skeleton" in env_cfg
                or env_cfg.get("depth_training_label") == "Masked Depth PPO"
                or (args_cli.task or "").startswith("Instinct-Unified-Depth-Dagger")):
            env_cfg["show_reference_skeleton"] = not (
                args_cli.disable_reference_markers or args_cli.disable_reference_visualization)
            env_cfg.setdefault("reference_skeleton_max_envs", 1)
    elif hasattr(env_cfg, "show_reference_skeleton"):
        env_cfg.show_reference_skeleton = not (
            args_cli.disable_reference_markers or args_cli.disable_reference_visualization)
    if args_cli.stage2_teacher_takeover_step is not None:
        env_cfg.set_climb58_play_start_fraction(args_cli.stage2_takeover_start_fraction)
        env_cfg.observations.teacher_vault.enable_corruption = False
        print(
            f"[takeover] Climb58 start fraction={args_cli.stage2_takeover_start_fraction:.3f}, "
            f"student steps={args_cli.stage2_teacher_takeover_step}, "
            f"episodes={args_cli.stage2_takeover_episodes}.",
            flush=True,
        )
    if args_cli.stage2_approach_box:
        env_cfg.enable_approach_box_play()
        print(
            "[INFO] Stage II approach-box Play: standing on the box face centerline, "
            "0.5 m behind the clip's longitudinal start, facing the box normal, "
            f"box length={env_cfg.scene.vault_box.spawn.size[0]:g} m, command [1, 0, 0].",
            flush=True,
        )
    if args_cli.agent_cfg:
        agent_cfg_dict = load_yaml(os.path.join(log_dir, "params", "agent.yaml"))
    else:
        agent_cfg_dict = agent_cfg.to_dict()

    if args_cli.disable_obs_noise:
        if isinstance(env_cfg, dict):
            env_cfg["observations"]["policy"]["enable_corruption"] = False
        else:
            env_cfg.observations.policy.enable_corruption = False
        print("[INFO] Policy observation noise disabled for playback.", flush=True)
    if args_cli.nominal_physics:
        if isinstance(env_cfg, dict):
            raise ValueError("--nominal_physics requires the task's Python environment config (omit --env_cfg).")
        env_cfg.events.randomize_actuator_gains = None
        env_cfg.events.randomize_rigid_body_mass = None
        print("[INFO] Startup actuator-gain and body-mass randomization disabled for playback.", flush=True)
    if args_cli.disable_reference_visualization:
        if isinstance(env_cfg, dict):
            raise ValueError("--disable_reference_visualization requires the task's Python environment config.")
        env_cfg.scene.motion_reference.debug_vis = False
        env_cfg.scene.motion_reference.reference_prim_path = None
        env_cfg.scene.robot_reference = None
        if hasattr(env_cfg.scene, "reference_box"):
            env_cfg.scene.reference_box = None
        if hasattr(env_cfg.scene, "reference_box_secondary"):
            env_cfg.scene.reference_box_secondary = None
        print("[INFO] Reference visualization disabled for playback.", flush=True)
    elif args_cli.disable_reference_articulation:
        if isinstance(env_cfg, dict):
            raise ValueError("--disable_reference_articulation requires the task's Python environment config.")
        env_cfg.scene.motion_reference.reference_prim_path = None
        env_cfg.scene.robot_reference = None
        print("[INFO] Reference robot omitted; reference markers and box retained.", flush=True)
    if args_cli.disable_reference_box:
        if isinstance(env_cfg, dict):
            raise ValueError("--disable_reference_box requires the task's Python environment config.")
        if hasattr(env_cfg.scene, "reference_box"):
            env_cfg.scene.reference_box = None
        if hasattr(env_cfg.scene, "reference_box_secondary"):
            env_cfg.scene.reference_box_secondary = None
        print("[INFO] Reference box omitted for playback.", flush=True)
    if args_cli.disable_reference_markers:
        if isinstance(env_cfg, dict):
            if "show_reference_skeleton" not in env_cfg:
                raise ValueError("--disable_reference_markers requires the task's Python environment config.")
            env_cfg["show_reference_skeleton"] = False
        elif hasattr(env_cfg, "show_reference_skeleton"):
            env_cfg.show_reference_skeleton = False
        if not isinstance(env_cfg, dict) and getattr(env_cfg.scene, "motion_reference", None) is not None:
            env_cfg.scene.motion_reference.visualizing_marker_types = []
        print("[INFO] Reference markers omitted for playback.", flush=True)
    if args_cli.freeze_box_raycast:
        if "Climb58" not in (args_cli.task or ""):
            raise ValueError("--freeze_box_raycast is only valid for the fixed-box Climb58 task.")
        if isinstance(env_cfg, dict):
            raise ValueError("--freeze_box_raycast requires the task's Python environment config (omit --env_cfg).")
        targets = env_cfg.scene.height_scanner.mesh_prim_paths
        box_targets = [target for target in targets if getattr(target, "prim_expr", "").endswith("/VaultBox")]
        if not box_targets:
            raise ValueError("--freeze_box_raycast requires a VaultBox ray-cast target.")
        for target in box_targets:
            target.track_mesh_transforms = False
        print("[INFO] Box ray-cast pose frozen at spawn for playback diagnostics.", flush=True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.forward_after_reset:
        # Isaac Lab 2.3.2 forwards kinematics after an explicit reset(), but
        # auto-resets inside step() compute observations directly after
        # _reset_idx(). The ray caster can otherwise see the previous body's
        # pose in the first observation of the next episode.
        raw_env = env.unwrapped
        original_reset_idx = raw_env._reset_idx

        def _reset_idx_with_forward(env_ids):
            result = original_reset_idx(env_ids)
            raw_env.scene.write_data_to_sim()
            raw_env.sim.forward()
            return result

        raw_env._reset_idx = _reset_idx_with_forward
        print("[INFO] Physics transforms refreshed after every episode reset.", flush=True)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == args_cli.video_start_step,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "name_prefix": f"model_{resume_path.split('_')[-1].split('.')[0]}",
        }
        print("[INFO] Recording videos during playing.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # react to custom play arguments
    if args_cli.no_terminate:
        # NOTE: This is only applicable with shadowing task
        env.unwrapped.termination_manager._term_cfgs = [
            env.unwrapped.termination_manager._term_cfgs[
                env.unwrapped.termination_manager._term_names.index("dataset_exhausted")
            ]
        ]
        env.unwrapped.termination_manager._term_names = ["dataset_exhausted"]

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    keyboard_input = None
    keyboard = None
    keyboard_subscription = None
    keyboard_command = [0.0, 0.0, 0.0]
    reset_requested = False
    velocity_command_slice = None
    velocity_command_history_length = 0
    keyboard_command_history = None
    keyboard_velocity_term = None
    if args_cli.keyboard_control:
        import carb.input
        import omni.appwindow

        obs_format = env.get_obs_format()["policy"]
        command_width = math.prod(obs_format["velocity_command"]) if "velocity_command" in obs_format else 0
        if command_width < 3 or command_width % 3 != 0:
            raise ValueError(
                "Keyboard control requires a velocity_command observation with 3D command history; "
                f"this task has {list(obs_format)}."
            )
        velocity_command_history_length = command_width // 3
        keyboard_command_history = [[0.0, 0.0, 0.0] for _ in range(velocity_command_history_length)]
        if args_cli.task == "Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0":
            keyboard_velocity_term = env.unwrapped.command_manager.get_term("base_velocity")
        start = 0
        for name, shape in obs_format.items():
            width = math.prod(shape)
            if name == "velocity_command":
                velocity_command_slice = slice(start, start + width)
                break
            start += width

        def on_keyboard_input(event):
            nonlocal reset_requested
            if event.type != carb.input.KeyboardEventType.KEY_PRESS:
                return True
            key = event.input.name
            if key == "W":
                keyboard_command[0] = args_cli.keyboard_forward_speed
            elif key == "S":
                keyboard_command[0] = -args_cli.keyboard_forward_speed
            elif key == "A":
                keyboard_command[1] = args_cli.keyboard_lateral_speed
            elif key == "D":
                keyboard_command[1] = -args_cli.keyboard_lateral_speed
            elif key == "Q":
                keyboard_command[2] = args_cli.keyboard_yaw_speed
            elif key == "E":
                keyboard_command[2] = -args_cli.keyboard_yaw_speed
            elif key in ("X", "SPACE"):
                keyboard_command[:] = [0.0, 0.0, 0.0]
            elif key == "R":
                keyboard_command[:] = [0.0, 0.0, 0.0]
                reset_requested = True
            else:
                return True
            print(f"[keyboard] {key}: velocity_command={tuple(keyboard_command)}", flush=True)
            return True

        app_window = omni.appwindow.get_default_app_window()
        if app_window is None or app_window.get_keyboard() is None:
            raise RuntimeError("Isaac Sim window has no keyboard; run without --headless and focus the viewport.")
        keyboard = app_window.get_keyboard()
        keyboard_input = carb.input.acquire_input_interface()
        keyboard_subscription = keyboard_input.subscribe_to_keyboard_events(keyboard, on_keyboard_input)
        print(
            f"[keyboard] Focus the Isaac Sim viewport. W/S: forward/back "
            f"{args_cli.keyboard_forward_speed:g} m/s; A/D: lateral; Q/E: yaw; "
            "X/Space: stop; R: reset. Commands persist until another key is pressed.",
            flush=True,
        )

    if standalone_depth:
        # The same standalone module as MuJoCo, without an optimizer or teacher.
        env.reset()
    else:
        ppo_runner = OnPolicyRunner(env, agent_cfg_dict, log_dir=None, device=agent_cfg.device)
        if agent_cfg.load_run is not None:
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            ppo_runner.load(resume_path)
        if args_cli.sample:
            policy = ppo_runner.alg.actor_critic.act
        else:
            policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    takeover_teacher = None
    takeover_robot_ankle_ids = None
    takeover_reference_ankle_ids = None
    takeover_box_half_width = None
    if args_cli.stage2_teacher_takeover_step is not None:
        from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec
        from instinctlab.tasks.shadowing.perceptive.config.g1.perceptive_parkour_cfg import (
            CLIMB_BOXES, CLIMB_FILE, CLIMB_SELECTION_FILE,
        )

        teacher_path = Path(
            args_cli.stage2_teacher_checkpoint or os.environ["STAGE2_CLIMB58_CHECKPOINT"]
        ).expanduser()
        teacher_env_yaml = teacher_path.parent / "params" / "env.yaml"
        if not teacher_env_yaml.is_file() or CLIMB_SELECTION_FILE.lower() not in teacher_env_yaml.read_text(
            encoding="utf-8"
        ).lower():
            raise ValueError(
                f"Teacher takeover requires the clip-02 Climb58 teacher and its params/env.yaml: {teacher_env_yaml}"
            )
        takeover_teacher = TeacherAdapter(
            TeacherSpec(
                name="vault", route_id=1, checkpoint=str(teacher_path), obs_group="teacher_vault",
                expected_obs_dim=448, expected_action_dim=29,
            ),
            device=str(env.unwrapped.device),
        )
        action_term = env.unwrapped.action_manager.get_term("joint_pos")
        takeover_teacher.configure_action_order(list(action_term._joint_names))
        takeover_format = env.get_obs_format()
        if sum(math.prod(shape) for shape in takeover_format["teacher_vault"].values()) != 448:
            raise ValueError("Stage II takeover requires the original 448D Climb58 teacher observation.")
        ankle_names = ("left_ankle_roll_link", "right_ankle_roll_link")
        takeover_robot_ankle_ids = [env.unwrapped.scene["robot"].body_names.index(name) for name in ankle_names]
        takeover_reference_ankle_ids, _ = env.unwrapped.scene["motion_reference"].find_bodies(
            list(ankle_names), preserve_order=True
        )
        takeover_box_half_width = float(CLIMB_BOXES[CLIMB_FILE][2][1]) / 2.0
        print(f"[takeover] loaded Climb58 teacher: {teacher_path}", flush=True)

    # export policy to onnx/jit
    if agent_cfg.load_run is not None:
        export_model_dir = os.path.join(log_dir, "exported")
        if args_cli.exportonnx:
            if not os.path.exists(export_model_dir):
                os.makedirs(export_model_dir)
            obs, _ = env.get_observations()
            # Export with batch size one while preserving multi-group environments.
            ppo_runner.export_as_onnx(obs[:1], export_model_dir)
            env.close()
            simulation_app.close()
            return

    # reset environment
    obs, obs_info = env.get_observations()
    obs_pack = obs_info["observations"]
    if args_cli.trace_episodes and env.unwrapped.num_envs != 1:
        raise ValueError("--trace_episodes requires one environment; pass --num_envs 1.")
    trace_episode = 1
    trace_step = 0
    trace_first_obs = None
    trace_first_action = None
    trace_first_rollout = []
    trace_second_rollout = []
    trace_obs_format = env.get_obs_format()["policy"] if args_cli.trace_episodes else None
    trace_height_slice = None
    trace_body_ids = None
    trace_contact_ids = None
    contact_trace = None
    if args_cli.trace_episodes:
        offset = 0
        for name, shape in trace_obs_format.items():
            width = math.prod(shape)
            if name == "height_scan":
                trace_height_slice = slice(offset, offset + width)
            offset += width
        body_names = ("left_ankle_roll_link", "right_ankle_roll_link", "torso_link")
        robot = env.unwrapped.scene["robot"]
        physics_values = torch.cat(
            tuple(
                value.detach().cpu().reshape(-1)
                for value in (
                    robot.data.joint_stiffness[0],
                    robot.data.joint_damping[0],
                    robot.root_physx_view.get_masses()[0],
                )
            )
        )
        physics_hash = hashlib.sha256(physics_values.numpy().tobytes()).hexdigest()[:16]
        print(f"[trace] seed={env.unwrapped.cfg.seed} physics_hash={physics_hash}", flush=True)
        if args_cli.climb58_trace:
            from instinct_rl.composable_parkour.contacts import ContactTrace

            if obs.shape[1] != 448:
                raise ValueError("Expected the native 448D Climb58 teacher.")
            contact_trace = ContactTrace(env.unwrapped, resume_path, physics_hash)
            env.unwrapped.termination_manager.compute = contact_trace
        contact_sensor = env.unwrapped.scene.sensors.get("contact_forces")
        if contact_sensor is not None and all(
            name in robot.body_names and name in contact_sensor.body_names for name in body_names
        ):
            trace_body_ids = [robot.body_names.index(name) for name in body_names]
            trace_contact_ids = [contact_sensor.body_names.index(name) for name in body_names]
        else:
            print("[trace] Contact diagnostics unavailable for ankle/torso links.", flush=True)
    if velocity_command_slice is not None and obs.shape[1] != sum(math.prod(shape) for shape in obs_format.values()):
        raise ValueError(f"Policy observation shape {tuple(obs.shape)} does not match {obs_format}.")
    if velocity_command_slice is not None:
        print(f"[keyboard] Policy ready; velocity_command slice={velocity_command_slice}.", flush=True)
    takeover_episode = 1
    takeover_step_in_episode = 0
    takeover_activated = False
    takeover_valid_at_switch = None
    takeover_min_pelvis_z = None
    takeover_min_up_dot = None
    takeover_landing_proxy_count = 0
    approach_step_in_episode = 0
    timestep = 0
    # simulate environment
    try:
        while simulation_app.is_running():
            # run everything in inference mode
            with torch.inference_mode():
                if reset_requested:
                    obs, reset_infos = env.reset()
                    obs_pack = reset_infos["observations"]
                    keyboard_command_history = [[0.0, 0.0, 0.0] for _ in range(velocity_command_history_length)]
                    reset_requested = False
                # Other tasks retain their observation-only keyboard override.
                if velocity_command_slice is not None:
                    keyboard_command_history = keyboard_command_history[1:] + [keyboard_command.copy()]
                    obs[:, velocity_command_slice] = torch.tensor(
                        [value for frame in keyboard_command_history for value in frame],
                        device=obs.device, dtype=obs.dtype,
                    )
                    if keyboard_velocity_term is not None:
                        keyboard_velocity_term.set_keyboard_command(obs[:, velocity_command_slice])
                actions = policy(obs)
                if timestep < args_cli.zero_act_until:
                    actions[:] = 0.0
                if args_cli.stage2_approach_box and approach_step_in_episode % 25 == 0:
                    scene = env.unwrapped.scene
                    approach_vault_id = env.unwrapped.num_envs // 2
                    box_state = scene["vault_box"].data.root_state_w[approach_vault_id]
                    root_state = scene["robot"].data.root_state_w[approach_vault_id]
                    basis = box_state.new_tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                    box_axes = math_utils.quat_apply(
                        box_state[3:7].unsqueeze(0).expand(2, -1), basis
                    )[:, :2]
                    robot_forward = math_utils.quat_apply(
                        root_state[3:7].unsqueeze(0), root_state.new_tensor([[1.0, 0.0, 0.0]])
                    )[0, :2]
                    to_box = box_state[:2] - root_state[:2]
                    lateral = -(to_box * box_axes[0]).sum()
                    forward_distance = (to_box * box_axes[1]).sum()
                    yaw_error = torch.atan2(
                        box_axes[1, 0] * robot_forward[1] - box_axes[1, 1] * robot_forward[0],
                        (box_axes[1] * robot_forward).sum(),
                    )
                    print(
                        f"[approach] step={approach_step_in_episode} "
                        f"box_lateral_m={float(lateral):.3f} "
                        f"box_center_forward_m={float(forward_distance):.3f} "
                        f"yaw_error_deg={math.degrees(float(yaw_error)):.1f}",
                        flush=True,
                    )
                if takeover_teacher is not None:
                    vault_id = 1
                    takeover_state = stage2_takeover_snapshot(
                        env.unwrapped, obs_pack, vault_id, takeover_robot_ankle_ids,
                        takeover_reference_ankle_ids, takeover_box_half_width,
                    )
                    teacher_in_control = takeover_step_in_episode >= args_cli.stage2_teacher_takeover_step
                    if teacher_in_control:
                        teacher_action = takeover_teacher.act(obs_pack["teacher_vault"][vault_id : vault_id + 1])
                        if not takeover_activated:
                            action_gap = (actions[vault_id] - teacher_action[0]).abs()
                            takeover_valid_at_switch = takeover_state["valid"]
                            print(
                                f"[takeover] SWITCH episode={takeover_episode} step={takeover_step_in_episode} "
                                f"valid={takeover_valid_at_switch} student_teacher_action_l1={float(action_gap.mean()):.4f} "
                                f"action_max={float(action_gap.max()):.4f}",
                                flush=True,
                            )
                            takeover_activated = True
                        actions[vault_id : vault_id + 1] = teacher_action
                        pelvis_z = takeover_state["pelvis_z_m"]
                        up_dot = takeover_state["up_dot"]
                        takeover_min_pelvis_z = (
                            min(takeover_min_pelvis_z, pelvis_z) if takeover_min_pelvis_z is not None else pelvis_z
                        )
                        takeover_min_up_dot = (
                            min(takeover_min_up_dot, up_dot) if takeover_min_up_dot is not None else up_dot
                        )
                    if takeover_step_in_episode % 5 == 0 or takeover_step_in_episode == args_cli.stage2_teacher_takeover_step:
                        print(
                            f"[takeover] episode={takeover_episode} step={takeover_step_in_episode} "
                            f"control={'teacher' if teacher_in_control else 'student'} "
                            f"valid={takeover_state['valid']} root_ref_m={takeover_state['root_ref_m']:.3f} "
                            f"ankle_ref_m={takeover_state['ankle_ref_m']} "
                            f"ankle_edge_m={takeover_state['ankle_edge_m']} "
                            f"pelvis_edge_m={takeover_state['pelvis_edge_m']:.3f} "
                            f"pelvis_z_m={takeover_state['pelvis_z_m']:.3f} "
                            f"up_dot={takeover_state['up_dot']:.3f} "
                            f"ankle_contact_N={takeover_state['ankle_contact_N']}",
                            flush=True,
                        )
                if args_cli.trace_episodes:
                    scene = env.unwrapped.scene
                    robot_pos = scene["robot"].data.root_pos_w[0, :3]
                    box_pos = scene["vault_box"].data.root_pos_w[0, :3] if "vault_box" in scene.rigid_objects else None
                    if trace_episode in (1, 2):
                        robot_state = scene["robot"].data
                        step_state = {
                            "observation": obs[0].detach().clone(),
                            "action": actions[0].detach().clone(),
                            "root_state": robot_state.root_state_w[0].detach().clone(),
                            "joint_pos": robot_state.joint_pos[0].detach().clone(),
                            "joint_vel": robot_state.joint_vel[0].detach().clone(),
                            "joint_pos_target": robot_state.joint_pos_target[0].detach().clone(),
                        }
                        (trace_first_rollout if trace_episode == 1 else trace_second_rollout).append(step_state)
                    if trace_step == 0:
                        if trace_first_obs is None:
                            trace_first_obs = obs[0].detach().clone()
                            trace_first_action = actions[0].detach().clone()
                            obs_delta = "first episode"
                        else:
                            parts = []
                            offset = 0
                            for name, shape in trace_obs_format.items():
                                width = math.prod(shape)
                                diff = (obs[0, offset : offset + width] - trace_first_obs[offset : offset + width]).abs().max()
                                parts.append(f"{name}={float(diff):.5f}")
                                offset += width
                            obs_delta = ", ".join(parts)
                        action_delta = float((actions[0] - trace_first_action).abs().max())
                        scanner_info = ""
                        if "height_scanner" in scene.sensors:
                            scanner = scene.sensors["height_scanner"]
                            mesh_pos = getattr(scanner, "_mesh_positions_w", None)
                            if mesh_pos is not None:
                                scanner_info = f" raycast_box_mesh_pos={mesh_pos[0, -1, :3].tolist()}"
                        print(
                            f"[trace] episode={trace_episode} start robot={robot_pos.tolist()} "
                            f"box={box_pos.tolist() if box_pos is not None else None} "
                            f"first_action_max_diff={action_delta:.5f}{scanner_info} obs_max_diff: {obs_delta}",
                            flush=True,
                        )
                    if trace_step > 0 and (trace_step % 25 == 0 or 80 <= trace_step <= 130 and trace_step % 5 == 0):
                        scan_info = ""
                        if trace_height_slice is not None:
                            scan = obs[0, trace_height_slice]
                            scanner = scene.sensors["height_scanner"]
                            hit_z = scanner.data.ray_hits_w[0, :, 2]
                            scan_info = (
                                f" scan=[{float(scan.min()):.3f},{float(scan.max()):.3f}]"
                                f" scanner_z={float(scanner.data.pos_w[0, 2]):.3f}"
                                f" hit_z=[{float(hit_z.min()):.3f},{float(hit_z.max()):.3f}]"
                            )
                        contact_info = ""
                        if trace_body_ids is not None:
                            bodies = scene["robot"].data.body_pos_w[0, trace_body_ids]
                            forces = scene.sensors["contact_forces"].data.net_forces_w[0, trace_contact_ids].norm(dim=-1)
                            contact_info = (
                                f" link_xyz={bodies.tolist()}"
                                f" link_contact_N={forces.tolist()}"
                            )
                        print(
                            f"[trace] episode={trace_episode} step={trace_step} robot={robot_pos.tolist()} "
                            f"box={box_pos.tolist() if box_pos is not None else None}{scan_info}{contact_info}",
                            flush=True,
                        )
                # env stepping
                obs, rewards, dones, infos = env.step(actions)
                obs_pack = infos["observations"]
                if args_cli.stage2_approach_box:
                    approach_step_in_episode = (
                        0 if bool(dones[env.unwrapped.num_envs // 2]) else approach_step_in_episode + 1
                    )
                if args_cli.trace_episodes:
                    trace_step += 1
                    if bool(dones[0]):
                        print(f"[trace] episode={trace_episode} ended after {trace_step} steps", flush=True)
                        if trace_episode == 2:
                            length = min(len(trace_first_rollout), len(trace_second_rollout))
                            print(f"[trace_compare] comparing first {length} steps of episodes 1 and 2", flush=True)
                            for field in ("observation", "action", "root_state", "joint_pos", "joint_vel", "joint_pos_target"):
                                diffs = torch.stack([
                                    (trace_first_rollout[i][field] - trace_second_rollout[i][field]).abs().max()
                                    for i in range(length)
                                ])
                                first_exceed = {
                                    threshold: (int(torch.nonzero(diffs > threshold)[0])
                                                if bool((diffs > threshold).any()) else None)
                                    for threshold in (1e-5, 1e-3, 1e-2)
                                }
                                checkpoints = {
                                    step: round(float(diffs[step]), 6)
                                    for step in (0, 1, 5, 10, 20, 25, 50, 75, 80, 85, 90)
                                    if step < length
                                }
                                print(
                                    f"[trace_compare] {field} first_step_exceed={first_exceed} "
                                    f"max_diff_at_step={checkpoints}",
                                    flush=True,
                                )
                        trace_episode += 1
                        trace_step = 0
                        if args_cli.max_episodes is not None and trace_episode > args_cli.max_episodes:
                            break
                if takeover_teacher is not None:
                    takeover_step_in_episode += 1
                    if bool(dones[1]):
                        # This is a descriptive proxy, not a physical success detector.
                        landing_proxy = (
                            takeover_activated
                            and takeover_state["pelvis_edge_m"] < -0.1
                            and takeover_state["pelvis_z_m"] > 0.6
                            and takeover_state["up_dot"] > 0.7
                        )
                        takeover_landing_proxy_count += int(landing_proxy)
                        print(
                            f"[takeover] END episode={takeover_episode} steps={takeover_step_in_episode} "
                            f"switched={takeover_activated} valid_at_switch={takeover_valid_at_switch} "
                            f"landing_proxy={bool(landing_proxy)} final_state={takeover_state} "
                            f"min_pelvis_z_after_switch={takeover_min_pelvis_z} "
                            f"min_up_dot_after_switch={takeover_min_up_dot}",
                            flush=True,
                        )
                        if takeover_episode >= args_cli.stage2_takeover_episodes:
                            print(
                                f"[takeover] landing_proxy={takeover_landing_proxy_count}/"
                                f"{takeover_episode}; inspect contact and video before judging success.",
                                flush=True,
                            )
                            break
                        takeover_episode += 1
                        takeover_step_in_episode = 0
                        takeover_activated = False
                        takeover_valid_at_switch = None
                        takeover_min_pelvis_z = None
                        takeover_min_up_dot = None
            timestep += 1

            # override reward terms if auxiliary reward is enabled
            if args_cli.aux_reward:
                # NOTE: This is only applicable when reward_term has `.reward` to be overridden
                aux_rewards = ppo_runner.alg.compute_auxiliary_reward(infos["observations"])
                for aux_reward_name, aux_reward in aux_rewards.items():
                    aux_term_cfg = env.unwrapped.reward_manager.get_term_cfg(aux_reward_name)  # type: ignore
                    aux_term_cfg.func.reward[:] = aux_reward * getattr(ppo_runner.alg, aux_reward_name + "_coef", 1.0)

            # exit the loop if video_length is meet
            if args_cli.video:
                # Exit the play loop after recording one video
                if timestep == args_cli.video_length:
                    break
    finally:
        if contact_trace is not None:
            env.unwrapped.termination_manager.compute = contact_trace.compute
        if keyboard_subscription is not None:
            keyboard_input.unsubscribe_from_keyboard_events(keyboard, keyboard_subscription)
        env.close()

    if contact_trace is not None:
        contact_trace.save(args_cli.climb58_trace)
    if args_cli.video:
        subprocess.run(
            [
                "code",
                "-r",
                os.path.join(log_dir, "videos", "play", f"model_{resume_path.split('_')[-1].split('.')[0]}-step-0.mp4"),
            ]
        )


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
