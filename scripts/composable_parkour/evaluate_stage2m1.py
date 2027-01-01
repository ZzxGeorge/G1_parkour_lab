"""Stage 2M.1 deterministic Isaac Play and paired 995D student screening."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.composable_parkour.evaluate_mirror import ROOT, launch_app


TASK = "Instinct-Composable-Stage2M1-Height-DAgger-995D-G1-Play-v0"


def parse_args(launcher, argv=None):
    from instinct_rl.composable_parkour.stage2m1_eval import CASES, GROUPS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", required=True)
    parser.add_argument("--baseline", type=Path, help="V3.3-C.2 checkpoint for paired regression checks")
    parser.add_argument("--step35-teacher", type=Path, help="Optional 1B.3 control on the same Full starts")
    parser.add_argument("--play", choices=CASES, help="Watch one student and one case")
    parser.add_argument("--group", choices=GROUPS + CASES, default="all")
    parser.add_argument("--step35-level", type=int, choices=(0, 1, 2), help="Default to first student's saved level")
    parser.add_argument("--episodes", type=int, help="Per case, default 32 in evaluation or unlimited in Play")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    launcher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.play:
        if len(args.checkpoint) != 1 or args.baseline or args.step35_teacher:
            parser.error("Play takes just one 995D checkpoint")
    else:
        args.episodes = args.episodes or 32
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = args.output or ROOT / "logs/evaluation" / f"stage2m1_{stamp}.json"
        if args.output.exists():
            parser.error(f"Specify a new --output file, {args.output} exists")
    return args


def actor(state, device):
    """Materialize only the saved policy RMS and 995D action mean, with no teacher dependencies."""
    from torch import nn
    from instinct_rl.composable_parkour.depth_stage4a import HIDDEN, _submodule
    from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
    from instinct_rl.modules.mlp import MlpModel
    from instinct_rl.modules.normalizer import EmpiricalNormalization

    if (not (state.get("stage2m1_version") == 1 or state.get("stage3_v33c2_version") == 1)
            or state.get("student_obs_dim") != STUDENT_DIM
            or tuple(map(tuple, state.get("student_obs_schema", ()))) != STUDENT_SCHEMA):
        raise ValueError("Expected a Stage 2M.1 or V3.3-C.2 995D checkpoint with native observation order.")
    policy = MlpModel(STUDENT_DIM, HIDDEN, 29, nn.ELU).model
    policy.load_state_dict(_submodule(state["model_state_dict"], "actor."))
    rms = EmpiricalNormalization(STUDENT_DIM)
    rms.load_state_dict(state["policy_normalizer_state_dict"])
    return nn.Sequential(rms, policy).to(device).requires_grad_(False).eval()


def step_teacher(path, device):
    from instinct_rl.algorithms.heterogeneous_dagger import TeacherAdapter, TeacherSpec
    from instinct_rl.amp_features import G1_JOINT_ORDER

    spec = TeacherSpec.from_config(dict(name="step35", route_id=1, obs_group="teacher_step35",
                                        checkpoint=str(path), expected_obs_dim=448, expected_action_dim=29,
                                        require_normalizer=True, expected_algorithm_class="Step35TeacherPPO"))
    policy = TeacherAdapter(spec, device)
    policy.configure_action_order(list(G1_JOINT_ORDER))
    return policy.act


def play(env, args, app, policy):
    env.seed(args.seed)
    obs, _ = env.reset()
    count = 0
    while app.is_running() and (args.episodes is None or count < args.episodes):
        start = time.monotonic()
        obs, _, done, _ = env.step(policy(obs))
        if done[0].item():
            count += 1
            row = env.unwrapped.stage2m1_step
            print(f"{args.play} #{count}", {k: row[k][0].item() for k in
                  ("completed", "recovered", "fall", "timeout", "lead") if k in row})
        if not args.headless:
            time.sleep(max(0., env.unwrapped.step_dt - (time.monotonic()-start)))


def screen(env, seed, policy, initial, *, full_only=False):
    import torch
    from instinct_rl.composable_parkour.stage2m1_eval import FirstAttempts

    env.seed(seed)
    obs, info = env.reset()
    raw = env.unwrapped
    # reset() updates the simulator, commands and observation histories together.
    # Never call compute() again here; it would advance the history an extra step.
    robot = raw.scene["robot"].data
    terrain = raw.transition.buffer.terrain
    start = torch.cat((robot.root_link_pos_w, robot.root_link_quat_w, robot.root_com_vel_w,
                       robot.joint_pos, robot.joint_vel, terrain.box_pose, terrain.slot[:, None], obs), 1)
    if initial is None:
        initial = start
    elif not torch.allclose(initial, start, atol=1.e-4, rtol=1.e-5):
        raise RuntimeError("Initial robot, platform or policy observations differ between checkpoints.")
    scores = FirstAttempts(env.unwrapped.plan, env.unwrapped.step_dt, full_only=full_only)
    if full_only:
        targets = scores.pending.nonzero(as_tuple=True)[0]
        actions = obs.new_zeros((env.num_envs, 29))
    for tick in range(1, env.max_episode_length+2):
        if full_only:
            # Separate teacher control run. Other cases are idle and never counted.
            actions[targets] = policy(info["observations"]["teacher_step35"][targets])
        else:
            actions = policy(obs)
        obs, _, done, info = env.step(actions)
        if scores.step(env.unwrapped.stage2m1_step, done, tick):
            return initial, sorted(scores.rows, key=lambda r: r["env_id"])
    raise RuntimeError(f"{scores.pending.sum().item()} replicas did not terminate at the environment limit")


def run(args, app):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
    from instinct_rl.composable_parkour.stage2m1_config import _read, configure_play
    from instinct_rl.composable_parkour.stage2m1_eval import compare, select_cases, summarize
    from instinct_rl.composable_parkour.step35_motion import WINDOWS

    cases = select_cases(args.play or args.group)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1 if args.play else len(cases)*args.episodes)
    first = _read(args.checkpoint[0])
    configure_play(cfg, first, level=args.step35_level)
    cfg.eval_cases = cases
    cfg.seed = args.seed
    if args.step35_teacher:
        if not set(cases).intersection(select_cases("step35_full")):
            raise ValueError("--step35-teacher requires a group containing Step35 Full starts")
        ref = _read(args.step35_teacher)
        if (ref.get("step35_version") != 1 or ref["step35_windows"] != WINDOWS
                or ref["coordinate_frame"] != cfg.coordinate_frame
                or ref["legacy_link_velocity"] != cfg.legacy_link_velocity):
            raise ValueError("1B.3 control uses different Step35 reference or observation settings.")
        cfg.expose_step35_teacher = True

    env = InstinctRlVecEnvWrapper(gym.make(TASK, cfg=cfg))
    try:
        with torch.no_grad():
            if args.play:
                return play(env, args, app, actor(first, env.device))
            report = dict(task=TASK, seed=args.seed, episodes_per_case=args.episodes, cases=cases,
                          step35_level=cfg.step35_level, students=[])
            initial = None
            inputs = [("student", p) for p in args.checkpoint]
            if args.baseline:
                inputs.insert(0, ("c2", args.baseline))
            if args.step35_teacher:
                inputs.insert(0, ("step35", args.step35_teacher))
            for role, path in inputs:
                print(f"[2M.1] Evaluating {role}  {path}")
                if role == "step35":
                    policy = step_teacher(path, env.device)
                else:
                    state = first if path == args.checkpoint[0] else _read(path)
                    if role == "c2" and state.get("stage3_v33c2_version") != 1:
                        raise ValueError("--baseline requires the original V3.3-C.2 checkpoint.")
                    policy = actor(state, env.device)
                initial, rows = screen(env, args.seed, policy, initial, full_only=role == "step35")
                result = dict(checkpoint=str(path.resolve()), metrics=summarize(rows), rows=rows)
                for case, stats in result["metrics"].items():
                    print(f"  {case:30s}  n={stats['n']:4d}  success={stats['success_rate']:.1%}")
                if role == "student":
                    if args.baseline:
                        result["vs_c2"] = compare(report["c2"], result)
                        print("  Review C.2 drops >=5 pp", result["vs_c2"]["review_drops"])
                    if args.step35_teacher:
                        result["vs_step35"] = compare(report["step35"], result)
                    report["students"].append(result)
                else:
                    report[role] = result
    finally:
        env.close()
    if args.baseline and args.group == "all":
        retained = [s for s in report["students"] if not s["vs_c2"]["review_drops"]]
        if retained:
            def weaker_direction(student):
                return min(student["metrics"][f"step35_{d}_natural_all"]["success_rate"] for d in ("up", "down"))

            report["screen_candidate"] = max(retained, key=weaker_direction)["checkpoint"]
            print("Candidate for a larger paired run", report["screen_candidate"])
        else:
            print("All candidates have C.2 regressions to recheck with a larger paired sample.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Report  {args.output.resolve()}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    options = parse_args(AppLauncher)
    launcher = launch_app(AppLauncher, options)
    try:
        run(options, launcher.app)
    finally:
        launcher.app.close()
