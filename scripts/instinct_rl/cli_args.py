from __future__ import annotations

import argparse
import os
import yaml
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg


def override_suffix(overrides):
    """Keep paths such as the IK cache in the saved config, outside the run name."""
    fields = []
    for arg in overrides:
        key, sep, value = arg.partition("=")
        if sep and "/" not in arg and "\\" not in arg:
            fields.append(f"_{key.rsplit('.', 1)[-1]}-{value}")
    return "".join(fields)


def _env_fraction(value: str) -> float:
    """Require both Loco and Transition to have a nonzero share."""
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a fraction strictly between 0 and 1.") from exc
    if not 0.0 < fraction < 1.0:
        raise argparse.ArgumentTypeError("Expected a fraction strictly between 0 and 1.")
    return fraction


def add_instinct_rl_args(parser: argparse.ArgumentParser):
    """Add INSTINCT-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    arg_group = parser.add_argument_group("instinct_rl", description="Arguments for Instinct-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    arg_group.add_argument("--coordinate_frame", choices=("global", "object", "edge"),
                           help="Mirror teacher pelvis frame. Defaults to the config or the loaded checkpoint.")
    arg_group.add_argument(
        "--loco_env_fraction", type=_env_fraction, default=None,
        help="Masked-Transition tasks: Loco environment fraction in (0, 1); the rest are Transition. "
             "Overrides the environment config for training or Play without changing run_name.",
    )
    # -- load arguments
    arg_group.add_argument("--resume", default=None, action="store_true", help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    arg_group.add_argument("--teacher_checkpoint", type=str, default=None,
                          help="Depth DAgger teacher checkpoint. Stage 4A accepts a full V3.3-C.2 model_*.pt.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices=("tensorboard", "wandb"), help="Training logger to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="W&B project name when using --logger wandb."
    )


def configure_mirror_frame(env_cfg, args_cli, checkpoint=None):
    """Resolve mirror teacher settings before naming the run and constructing the scene."""
    step35 = args_cli.task in ("Instinct-Composable-Step35-Mirror-G1-v0", "Instinct-Composable-Step35-Mirror-G1-Play-v0")
    if not step35 and args_cli.task not in ("Instinct-Composable-Climb58-Mirror-G1-v0", "Instinct-Composable-Climb58-Mirror-G1-Play-v0"):
        if args_cli.coordinate_frame is not None:
            raise ValueError("--coordinate_frame requires a Climb58 or Step35 Mirror task.")
        return

    import torch
    from instinct_rl.composable_parkour.mirror_frames import configure_frame

    # Map tensors lazily. Only metadata is needed before the runner loads weights.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if checkpoint else None
    if step35:
        from instinct_rl.composable_parkour.step35_motion import configure_step35
        frame = configure_step35(env_cfg, state, args_cli.coordinate_frame, evaluation="-Play-" in args_cli.task)
        name = "Step35Mirror"
    else:
        frame = configure_frame(env_cfg, args_cli.coordinate_frame, state)
        name = "Climb58Mirror"
    if not isinstance(env_cfg, dict):
        env_cfg.run_name = f"{name}_{frame}"
    print(f"[{name}] coordinate_frame={frame}")


def update_env_cfg(env_cfg, args_cli: argparse.Namespace):
    """Apply shared training/Play environment overrides after loading saved configs."""
    fraction = getattr(args_cli, "loco_env_fraction", None)
    if fraction is not None:
        if isinstance(env_cfg, dict) and "loco_env_fraction" in env_cfg:
            env_cfg["loco_env_fraction"] = fraction
        elif not isinstance(env_cfg, dict) and hasattr(env_cfg, "loco_env_fraction"):
            env_cfg.loco_env_fraction = fraction
        else:
            raise ValueError("--loco_env_fraction requires a Masked-Transition task with loco_env_fraction.")
    return env_cfg


def parse_instinct_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> InstinctRlOnPolicyRunnerCfg:
    """Parse configuration for Instinct-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for Instinct-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    # load the default configuration
    instinctrl_cfg: InstinctRlOnPolicyRunnerCfg = load_cfg_from_registry(task_name, "instinct_rl_cfg_entry_point")
    instinctrl_cfg = update_instinct_rl_cfg(instinctrl_cfg, args_cli)
    return instinctrl_cfg


def update_instinct_rl_cfg(agent_cfg: InstinctRlOnPolicyRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for Instinct-RL agent based on inputs.

    Args:
        agent_cfg: The configuration for Instinct-RL agent.
        args_cli: The command line arguments.

    Returns:
        The updated configuration for Instinct-RL agent based on inputs.
    """
    # override the default configuration with CLI arguments
    teacher_path = getattr(args_cli, "teacher_checkpoint", None)
    if teacher_path is not None:
        if not getattr(agent_cfg, "requires_teacher_checkpoint", False):
            raise ValueError("--teacher_checkpoint requires a depth DAgger training task.")
        agent_cfg.algorithm.teachers[0]["checkpoint"] = os.path.abspath(os.path.expanduser(teacher_path))
    if getattr(agent_cfg, "requires_teacher_checkpoint", False) and not agent_cfg.algorithm.teachers[0]["checkpoint"]:
        raise ValueError("Pass --teacher_checkpoint /absolute/path/to/unified_ppo_run/model_XXXXX.pt.")
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if hasattr(getattr(agent_cfg, "algorithm", None), "amp_dataset"):
        from instinct_rl.amp_features import AMP_RUN_NAMES

        # Apply after Hydra and before naming the run or writing params/agent.yaml.
        dataset = getattr(args_cli, "amp_dataset", None) or agent_cfg.algorithm.amp_dataset
        if dataset not in AMP_RUN_NAMES:
            raise ValueError(f"Unknown AMP dataset {dataset!r}. Choose from {tuple(AMP_RUN_NAMES)}.")
        agent_cfg.algorithm.amp_dataset = dataset
        if agent_cfg.run_name in AMP_RUN_NAMES.values():
            agent_cfg.run_name = AMP_RUN_NAMES[dataset]
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    if args_cli.log_project_name is not None:
        if agent_cfg.logger != "wandb":
            raise ValueError("--log_project_name requires --logger wandb.")
        agent_cfg.wandb_project = args_cli.log_project_name

    return agent_cfg
