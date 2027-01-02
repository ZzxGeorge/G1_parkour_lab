# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import multiprocessing as mp
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--logroot", type=str, default=None, help="Override default log root path, typically `log/instinct_rl/`."
)
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--stage2_loco_checkpoint", help="Override the 995D student's Fusion teacher.")
parser.add_argument("--stage2_climb58_checkpoint", help="Override the 995D student's Mirror teacher.")
parser.add_argument("--stage2_check", action="store_true", help="Probe the 995D student and teachers before training.")
for teacher in ("c2", "step35", "fusion"):
    parser.add_argument(f"--stage2m1_{teacher}_checkpoint", help=f"Stage 2M.1 frozen {teacher} checkpoint.")
parser.add_argument("--stage2m1_ik_path", help="Stage 2M.1 Climb58 UP IK bank.")
parser.add_argument("--stage3m1_c2_checkpoint", help="Stage 3M.1 auxiliary C.2 checkpoint on first initialization.")
parser.add_argument("--stage2m1_step35_level", type=int, choices=(0, 1, 2), help="Override saved Step35 level.")
parser.add_argument("--adaptive_rsi_enabled", type=str.lower, choices=("true", "false"),
                    help="Enable or disable adaptive skill resets for 995D DAgger, including on resume.")
parser.add_argument("--fusion_height_scan_mode", choices=("support_plane", "real"),
                    help="995D DAgger only. Fusion teacher sees a level support plane (default) or physical rays.")
parser.add_argument("--fusion_step_tune", action="store_true",
                    help="Enable turn and sidestep rewards for G1 Fusion training (repeat on resume).")
parser.add_argument("--fusion_spin_weight", type=float, choices=(-.12, -.08),
                    help="Optional single-variable spin penalty trial with --fusion_step_tune (default -0.12).")
parser.add_argument(
    "--amp_dataset", type=str.lower, choices=("mixed", "walkandrun"),
    help="G1 AMP expert and RSI clips: mixed (100 PHP + 17 WalkandRun, default) or walkandrun (17 only).",
)
parser.add_argument("--init_checkpoint", type=str, default=None,
                    help="Initialize the actor and normalizer from a distilled student PT (4A.1 and 5A use 4A).")
parser.add_argument("--amp_source_checkpoint", help="Stage 5A fresh run only. Full C.2 checkpoint for Fusion AMP.")
finetune = parser.add_mutually_exclusive_group()
finetune.add_argument("--finetune_from_v31", help="Start Stage 3 V3.2 from a complete post-warmup V3.1 checkpoint.")
finetune.add_argument("--finetune_from_v32", help="Start Stage 3 V3.2.1 from a complete V3.2 checkpoint.")
finetune.add_argument("--finetune_from_v321", help="Start Stage 3 V3.3-A.1 from a complete V3.2.1 checkpoint.")
finetune.add_argument("--finetune_from_v33a1", help="Start Stage 3 V3.3-B from a complete V3.3-A.1 checkpoint.")
finetune.add_argument("--finetune_from_v33b", help="Start Stage 3 V3.3-C.2 from a complete V3.3-B checkpoint.")
parser.add_argument(
    "--stage2_focus_weight_2x",
    action="store_true",
    help="Double the Climb58 imitation loss weight for valid samples at clip fraction 0.74-0.80.",
)
parser.add_argument(
    "--distributed",
    action="store_true",
    default=False,
    help="Enable distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument(
    "--local-rank",
    type=int,
    help="Local rank for distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
# train.py specific arguments
parser.add_argument("--cprofile", action="store_true", default=False, help="Enable cProfile.")
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
v32_task = "Instinct-Composable-Stage3-V32-PPO-995D-G1-v0"
v321_task = "Instinct-Composable-Stage3-V321-PPO-995D-G1-v0"
v33a1_task = "Instinct-Composable-Stage3-V33A1-PPO-995D-G1-v0"
v33b_task = "Instinct-Composable-Stage3-V33B-PPO-995D-G1-v0"
v33c2_task = "Instinct-Composable-Stage3-V33C2-PPO-995D-G1-v0"
stage2m1_task = "Instinct-Composable-Stage2M1-Height-DAgger-995D-G1-v0"
stage3m1_task = "Instinct-Composable-Stage3M1-PPO-995D-G1-v0"
if args_cli.stage3m1_c2_checkpoint and (args_cli.task != stage3m1_task or args_cli.resume):
    parser.error("--stage3m1_c2_checkpoint is only used when initializing a new Stage 3M.1 run.")
if args_cli.task == stage3m1_task and not (args_cli.resume or args_cli.init_checkpoint):
    parser.error("Pass --init_checkpoint with the 2M.1 student or --resume with a 3M.1 checkpoint.")
if args_cli.task != stage2m1_task and any(
    key.startswith("stage2m1_") and val is not None for key, val in vars(args_cli).items()
):
    parser.error("--stage2m1_* options require the Stage 2M.1 training task.")
if args_cli.task == stage2m1_task and args_cli.init_checkpoint:
    parser.error("Use --stage2m1_c2_checkpoint for a new student or --resume for the same version.")
stage4a_task = "Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-v0"
stage4a1_task = "Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-v0"
stage5a_tasks = ("Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-v0",
                 "Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-v0")
if args_cli.amp_source_checkpoint and (args_cli.task not in stage5a_tasks or args_cli.resume):
    parser.error("--amp_source_checkpoint is only for a new Stage 5A or 5A.1 run.")
if args_cli.task in stage5a_tasks and not args_cli.resume and not args_cli.init_checkpoint:
    parser.error("Pass --init_checkpoint with the Stage 4A student, or --resume with a same-version checkpoint.")
finetune_flags = {
    v32_task: "finetune_from_v31", v321_task: "finetune_from_v32",
    v33a1_task: "finetune_from_v321", v33b_task: "finetune_from_v33a1",
    v33c2_task: "finetune_from_v33b",
}
for target, flag in finetune_flags.items():
    if getattr(args_cli, flag):
        if args_cli.task != target or args_cli.resume or args_cli.init_checkpoint:
            parser.error(f"--{flag} requires {target} and cannot be combined with --resume or --init_checkpoint.")
    elif args_cli.task == target and (not args_cli.resume or args_cli.init_checkpoint):
        parser.error(f"{target} needs --{flag} MODEL or --resume with its own checkpoint.")
if args_cli.fusion_step_tune and args_cli.task != "Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0":
    parser.error("--fusion_step_tune requires Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0.")
if args_cli.fusion_spin_weight is not None and not args_cli.fusion_step_tune:
    parser.error("--fusion_spin_weight requires --fusion_step_tune.")
stage2_train_tasks = {
    "Instinct-Unified-Height-Dagger-G1-v0",
    "Instinct-Unified-Height-Dagger-Hist5-G1-v0",
}
if (args_cli.stage2_check or args_cli.stage2_loco_checkpoint or args_cli.stage2_climb58_checkpoint
        or args_cli.adaptive_rsi_enabled is not None or args_cli.fusion_height_scan_mode is not None) and (
    args_cli.task != "Instinct-Composable-Height-DAgger-995D-G1-v0"
):
    parser.error("The 995D teacher, sampling and smoke options require the Composable height DAgger task.")
if args_cli.stage2_focus_weight_2x and args_cli.task not in stage2_train_tasks:
    parser.error("--stage2_focus_weight_2x requires a Stage II DAgger training task.")
if args_cli.amp_dataset is not None and args_cli.task != "Instinct-Unified-OmniLoco-AMP-G1-v0":
    parser.error("--amp_dataset requires the Instinct-Unified-OmniLoco-AMP-G1-v0 training task.")
if "LOCAL_RANK" in os.environ:
    args_cli.distributed = True

# always enable cameras to record video
if args_cli.video or args_cli.task in (stage4a_task, stage4a1_task, *stage5a_tasks) or (args_cli.task or "").startswith((
    "Instinct-Unified-Depth-Dagger", "Instinct-Masked-Transition-Depth-PPO"
)):
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import torch.distributed as dist
from datetime import datetime

from instinct_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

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

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


# set affinity of in multiprocessing
def auto_affinity():
    rank = int(os.environ["RANK"])  # Get rank assigned by torch
    num_cores = mp.cpu_count() // torch.cuda.device_count()
    core_range = range(rank * num_cores, (rank + 1) * num_cores)
    core_mask = ",".join(map(str, core_range))
    os.system(f"taskset -cp {core_mask} {os.getpid()}")
    print("Affinity auto updated to:", core_mask, "for rank:", rank)


@hydra_task_config(args_cli.task, "instinct_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: InstinctRlOnPolicyRunnerCfg):
    """Train with Instinct-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_instinct_rl_cfg(agent_cfg, args_cli)
    env_cfg = cli_args.update_env_cfg(env_cfg, args_cli)
    if args_cli.task == "Instinct-Composable-Height-DAgger-995D-G1-v0":
        from instinct_rl.composable_parkour.mirror_frames import configure_frame

        sampling = env_cfg.scene.motion_reference.motion_buffers["mirror"]
        if args_cli.adaptive_rsi_enabled is not None:
            sampling.adaptive_rsi_enabled = args_cli.adaptive_rsi_enabled == "true"
        env_cfg.run_name += "_AdaptiveRSI" if sampling.adaptive_rsi_enabled else "_UniformRSI"
        if args_cli.fusion_height_scan_mode is not None:
            env_cfg.fusion_height_scan_mode = args_cli.fusion_height_scan_mode
        env_cfg.run_name += f"_{env_cfg.fusion_height_scan_mode}"
        teachers = {entry["name"]: entry for entry in agent_cfg.algorithm.teachers}
        for key, override in (("loco", args_cli.stage2_loco_checkpoint), ("mirror", args_cli.stage2_climb58_checkpoint)):
            path = os.path.abspath(os.path.expanduser(override or teachers[key]["checkpoint"]))
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Stage 2 {key} teacher not found: {path}")
            teachers[key]["checkpoint"] = path
        # Resolve the native pelvis convention before the very first observation.
        frame = configure_frame(env_cfg, state=torch.load(
            teachers["mirror"]["checkpoint"], weights_only=True, map_location="cpu", mmap=True,
        ))
        print(f"[Height DAgger] Mirror frame={frame}, legacy_link_velocity={env_cfg.legacy_link_velocity}")
    if args_cli.init_checkpoint:
        if not getattr(agent_cfg, "requires_student_init", False):
            raise ValueError("--init_checkpoint requires a task with student initialization.")
        if agent_cfg.resume:
            raise ValueError("Use either --init_checkpoint for a fresh run or --resume for an existing run.")
        agent_cfg.init_checkpoint = args_cli.init_checkpoint
    if getattr(agent_cfg, "requires_student_init", False) and not agent_cfg.resume:
        if not agent_cfg.init_checkpoint:
            raise ValueError("Set STAGE3_STUDENT_CHECKPOINT or pass --init_checkpoint to the distilled student PT.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.task in stage2_train_tasks:
        focus_weight = 2.0 if args_cli.stage2_focus_weight_2x else 1.0
        env_cfg.observations.teacher_loss_weight.weight.params["focus_loss_weight"] = focus_weight
        if args_cli.stage2_focus_weight_2x:
            env_cfg.run_name += "_focus2x"
        print(f"[Stage II] Climb58 clip fraction 0.74-0.80 imitation weight: {focus_weight:g}x")
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # prepare configs for distributed training
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(
            backend="nccl",
            rank=app_launcher.local_rank,
            world_size=int(os.getenv("WORLD_SIZE", 1)),
        )
        auto_affinity()
        local_rank, world_size = dist.get_rank(), dist.get_world_size()
        env_cfg.seed += local_rank
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        print(
            f"[INFO] Distributed training with rank: {local_rank}, world size: {world_size}, rank: {os.environ['RANK']}"
        )

    # specify directory for logging experiments
    if args_cli.logroot is None:
        log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
    else:
        log_root_path = args_cli.logroot

    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    joint_task = args_cli.task in ("Instinct-Composable-Transition-Joint-PPO-995D-G1-v0",
                                   "Instinct-Composable-Stage3-V3-PPO-995D-G1-v0",
                                   "Instinct-Composable-Stage3-V31-PPO-995D-G1-v0", *finetune_flags)
    if agent_cfg.resume:
        # A joint ablation's run name may contain literal Hydra lists, e.g.
        # [0.20,0.35,0.45]. Isaac's fallback treats both names as regexes.
        if (joint_task or args_cli.task in (stage2m1_task, stage3m1_task, stage4a_task, stage4a1_task, *stage5a_tasks)) and os.path.isfile(
                os.path.join(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)):
            resume_path = os.path.join(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        elif os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(
                os.path.dirname(agent_cfg.load_run), os.path.basename(agent_cfg.load_run), agent_cfg.load_checkpoint
            )
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    if args_cli.task == stage3m1_task:
        from instinct_rl.composable_parkour.stage3m1_config import configure_stage3m1

        configure_stage3m1(env_cfg, agent_cfg, c2_path=args_cli.stage3m1_c2_checkpoint,
                           resume=resume_path if agent_cfg.resume else None, overrides=hydra_args)
    elif args_cli.task == stage2m1_task:
        from instinct_rl.composable_parkour.stage2m1_config import configure_stage2m1

        configure_stage2m1(env_cfg, agent_cfg, args_cli, resume_path if agent_cfg.resume else None)
    elif args_cli.task in stage5a_tasks:
        from instinct_rl.composable_parkour.stage5a_checkpoint import configure_stage5a

        configure_stage5a(env_cfg, agent_cfg, amp_source=args_cli.amp_source_checkpoint,
                          resume=resume_path if agent_cfg.resume else None, overrides=hydra_args)
    elif args_cli.task in (stage4a_task, stage4a1_task):
        from instinct_rl.composable_parkour.depth_stage4a import apply_camera_settings, student_metadata
        from instinctlab.tasks.shadowing.perceptive.config.g1.composable_depth_stage4a_cfg import camera_metadata

        teacher = agent_cfg.algorithm.teachers[0]
        if args_cli.task == stage4a1_task:
            from instinct_rl.composable_parkour.depth_stage4a1 import configure_stage4a1

            configure_stage4a1(env_cfg, agent_cfg, resume=resume_path if agent_cfg.resume else None,
                               teacher_path=args_cli.teacher_checkpoint, overrides=hydra_args)
        elif agent_cfg.resume:
            saved = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
            if "stage4a1_version" in saved:
                raise ValueError("Use the Stage 4A.1 task to resume a Stage 4A.1 student.")
            apply_camera_settings(env_cfg, student_metadata(saved))
            teacher["checkpoint"] = args_cli.teacher_checkpoint or saved["stage4a_teacher"]["checkpoint"]
            del saved
        teacher["checkpoint"] = os.path.abspath(os.path.expanduser(teacher["checkpoint"]))
        if not os.path.isfile(teacher["checkpoint"]):
            raise FileNotFoundError(f"Stage 4A C.2 teacher not found: {teacher['checkpoint']}")
        agent_cfg.algorithm.camera_metadata = camera_metadata(env_cfg)
    elif args_cli.task in finetune_flags:
        from instinct_rl.composable_parkour import v32_checkpoint

        configure = {
            v32_task: v32_checkpoint.configure_v32, v321_task: v32_checkpoint.configure_v321,
            v33a1_task: v32_checkpoint.configure_v33a1, v33b_task: v32_checkpoint.configure_v33b,
            v33c2_task: v32_checkpoint.configure_v33c2,
        }[args_cli.task]
        source_flag = finetune_flags[args_cli.task]
        configure(env_cfg, agent_cfg, source=getattr(args_cli, source_flag),
                  resume=resume_path if agent_cfg.resume else None, overrides=hydra_args)
    elif joint_task:
        from instinct_rl.composable_parkour.joint_config import configure_joint

        configure_joint(env_cfg, agent_cfg, resume_path if agent_cfg.resume else None)
    cli_args.configure_mirror_frame(env_cfg, args_cli, resume_path if agent_cfg.resume else None)
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
    if getattr(env_cfg, "run_name", None):
        log_dir += f"_{env_cfg.run_name}"
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
        log_dir += cli_args.override_suffix(hydra_args)
    log_dir = os.path.join(log_root_path, log_dir)

    if agent_cfg.resume:
        print(f"[INFO] Resuming experiment from directory: {resume_path}")
        resume_run_name = os.path.basename(os.path.dirname(resume_path))
        # Also accept a checkpoint copied into a directory without a timestamp.
        log_dir += "_from" + "_".join(resume_run_name.split("_")[:2])

    if args_cli.fusion_step_tune:
        from instinctlab.tasks.locomotion.config.g1.fusion_step_tune import enable_step_tune

        enable_step_tune(env_cfg, checkpoint=resume_path if agent_cfg.resume else None,
                         overrides=hydra_args, spin_weight=args_cli.fusion_spin_weight or -.12)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    # create runner from instinct-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.stage2_check:
        from instinct_rl.composable_parkour.height_stage2 import check_initial_batch

        check_initial_batch(runner, env)
    # # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
    elif args_cli.task in finetune_flags:
        runner.load(os.path.expanduser(getattr(args_cli, source_flag)), **{source_flag: True})
    elif getattr(agent_cfg, "init_checkpoint", None):
        runner.initialize_from_student(agent_cfg.init_checkpoint)

    # dump the configuration into log-directory
    if not ("LOCAL_RANK" in os.environ and dist.get_rank() > 0):
        # prevent dumping the config in non-rank-0 process
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        if hasattr(runner.alg, "fusion_summary"):
            dump_yaml(os.path.join(log_dir, "params", "fusion.yaml"), runner.alg.fusion_summary)

    if args_cli.cprofile:
        import cProfile

        cprofile = cProfile.Profile()
        print(
            "Profiling enabled, a .profile file will be saved in the log directory after the program successfully"
            " finished."
        )
        cprofile.enable()

    # run training
    try:
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations,
            init_at_random_ep_len=getattr(agent_cfg, "init_at_random_ep_len", False),
        )
    finally:
        runner.close()

    if args_cli.cprofile:
        cprofile.disable()
        cprofile.dump_stats(os.path.join(log_dir, "cprofile_stats.profile"))

    if "LOCAL_RANK" in os.environ:
        dist.destroy_process_group()
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
