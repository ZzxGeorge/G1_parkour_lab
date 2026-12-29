"""Play a Stage 1A Fusion or CmdV4 AMP checkpoint in a standalone MuJoCo process."""

import argparse
import os
from pathlib import Path
import pickle
import re
import sys

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sim2sim"

from . import ROOT
from .keyboard import MAX_LIMITS, MAX_REVERSE, Keyboard
from .policy import load_policy


EXPERIMENTS = ("g1_unified_omni_loco_amp_fusion", "g1_unified_omni_loco_amp")


def latest_checkpoint(run):
    """Select by iteration, independent of modification time or digit count."""
    checkpoints = {}
    for path in run.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match and path.is_file():
            checkpoints[int(match[1])] = path
    return checkpoints[max(checkpoints)] if checkpoints else None


def select_checkpoint(path, logs=ROOT / "logs/instinct_rl", *, experiments=EXPERIMENTS, title="Stage 1A"):
    if path is not None:
        path = path.expanduser().resolve()
        if path.is_file():
            return path
        if path.is_dir():
            latest = latest_checkpoint(path)
            if latest:
                return latest
        raise FileNotFoundError(f"Expected a .pt checkpoint or a run containing model_N.pt: {path}")

    choices = []
    for experiment in experiments:
        folder = logs / experiment
        if folder.is_dir():
            for run in sorted(folder.iterdir(), reverse=True):
                if run.is_dir() and (latest := latest_checkpoint(run)):
                    choices.append(latest)
    if not choices:
        raise FileNotFoundError(f"No {title} runs under {logs}. Supply --checkpoint FILE_OR_RUN.")
    print(f"{title} runs (highest saved iteration per run)")
    for index, checkpoint in enumerate(choices, 1):
        print(f"  [{index}] {checkpoint.relative_to(logs)}")
    if not sys.stdin.isatty():
        raise ValueError("Non-interactive use requires --checkpoint FILE_OR_RUN.")
    choice = input("Select a run number: ").strip()
    if not choice.isdecimal() or not 1 <= int(choice) <= len(choices):
        raise ValueError("Invalid run number.")
    return choices[int(choice) - 1]


def run_headless(robot, policy, command, seconds, warmup):
    """Apply a constant heading-frame command after an optional zero-command period."""
    from .robot import DT

    steps = max(1, round(seconds / DT))
    zero = np.zeros(3, dtype=np.float32)
    n_warmup = round(warmup / DT)
    velocities = []
    for i in range(n_warmup + steps):
        target = zero if i < n_warmup else command
        robot.step(policy(robot.observe(target)))
        v = robot.velocity()
        if i >= n_warmup:
            velocities.append(v)
        if (i + 1) % round(1 / DT) == 0 or robot.stopped or i + 1 == n_warmup + steps:
            print(f"t={robot.data.time:6.2f}s  target={target}  measured={v.round(3)}  pelvis_z={robot.position[2]:.3f}")
        if robot.stopped:
            print("FALLEN (playback stop threshold)")
            return 1
    mean = np.mean(velocities, axis=0)
    print(f"Completed {steps} command steps. Mean [vx vy wz]={mean.round(3)}  error={(mean - command).round(3)}")
    return 0


def run_player(parser, *, title, experiments, policy_loader, robot_factory, headless_runner=None):
    """Both players use the same menu, command ranges, graphical controls and headless loop."""
    parser.add_argument("--checkpoint", type=Path, help="Native model_N.pt or one run directory. Omit for a menu.")
    parser.add_argument("--speed", type=float, default=.5, help="Initial X/Y command limits in m/s (default 0.5).")
    parser.add_argument("--yaw-rate", type=float, default=1., help="Initial yaw limit in rad/s (default 1).")
    parser.add_argument("--friction", type=float, default=.6, help="Ground and robot sliding friction (default 0.6).")
    parser.add_argument("--headless", action="store_true", help="Run a finite check without a window or keyboard.")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"), help="Headless [m/s, m/s, rad/s].")
    parser.add_argument("--seconds", type=float, help="Headless command duration (default 10 s).")
    parser.add_argument("--warmup", type=float, help="Headless zero-command time before the command (default 0 s).")
    args = parser.parse_args()
    if not args.headless and any(x is not None for x in (args.command, args.seconds, args.warmup)):
        parser.error("--command, --seconds and --warmup require --headless.")
    seconds = 10. if args.seconds is None else args.seconds
    warmup = args.warmup or 0.
    if not (np.isfinite(seconds) and seconds > 0. and np.isfinite(warmup) and warmup >= 0.):
        parser.error("Use finite --seconds > 0 and --warmup >= 0.")
    vx, vy, wz = args.command or (0., 0., 0.)
    command = np.array([vx, vy, wz], dtype=np.float32)
    if args.headless:
        os.environ["MUJOCO_GL"] = "disable"
    try:
        torch.set_num_threads(1)
        path = select_checkpoint(args.checkpoint, experiments=experiments, title=title)
        print(f"Checkpoint: {path}", flush=True)
        policy = policy_loader(path)
        if hasattr(policy, "metadata"):
            args.policy_metadata = policy.metadata
        max_forward = getattr(policy, "max_forward", MAX_LIMITS[0])
        if not (-MAX_REVERSE <= vx <= max_forward and abs(vy) <= MAX_LIMITS[1] and abs(wz) <= MAX_LIMITS[2]):
            parser.error(f"Command outside limits: vx [-0.7,{max_forward}], vy +/-0.7, wz +/-1.57.")
        keyboard = Keyboard(args.speed, args.yaw_rate, spawn=getattr(args, "spawn", None), max_forward=max_forward)
        if args.headless and headless_runner is not None:
            return headless_runner(args, path, policy, command, seconds, warmup)
        robot = robot_factory(args)
        if args.headless:
            return run_headless(robot, policy, command, seconds, warmup)
        from .viewer import run_viewer
        print("Hold W/S, A/D, Q/E. L speed limits, Space stop, P pause, R reset, Esc quit.")
        if keyboard.spawn in ("ground", "platform"):
            print("G reset on ground, T reset on platform. No automatic reset or fall stop.")
        run_viewer(robot, policy, keyboard, title=title)
        return 0
    except ImportError as exc:
        parser.exit(2, f"{exc}\nInstall dependencies with python -m pip install -r scripts/sim2sim/requirements.txt\n")
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        parser.exit(2, f"Sim2sim error: {exc}\n")
    except KeyboardInterrupt:
        return 130


def main():
    def make_robot(args):
        from .robot import G1, build_model
        return G1(build_model(friction=args.friction))

    return run_player(argparse.ArgumentParser(description=__doc__), title="Stage 1A", experiments=EXPERIMENTS,
                      policy_loader=load_policy, robot_factory=make_robot)


if __name__ == "__main__":
    sys.exit(main())
