"""Compare two descent scorecards on the same full-start trials. No PPO update or promotion."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.composable_parkour import evaluate_mirror as ev


def audit_metrics(n, device):
    from instinct_rl.composable_parkour.mirror_metrics import MirrorMetrics

    class DownAudit(MirrorMetrics):
        """Add terminal contact details to the two scores computed by the teacher."""

        def _support(self, streak, loads, unloaded, height, vz):
            stable, live = super()._support(streak, loads, unloaded, height, vz)
            if streak is self.ground_streak:
                self.tail = dict(left_n=loads[:, 0], right_n=loads[:, 1], unloaded=unloaded,
                                 height_m=height, vz_mps=vz.clone())
            return stable, live

        def update(self, *args, **kwargs):
            row = super().update(*args, **kwargs)
            # Only the diagnostic report preserves the old field names used in
            # archived comparisons. The official evaluation uses completed directly.
            row.update(self.tail, completed=row["strict_completed"], candidate=row["completed"])
            return row

    return DownAudit(n, device)


def outcome(row):
    if row["completed"]:
        return "strict_pass"
    if row["reason"] != "segment_end":
        return row["reason"]
    for key, label in (("top_supported", "no_top_support"), ("crossed", "exit_not_crossed"),
                       ("landed", "no_ground_load"), ("beyond_exit", "back_inside"),
                       ("recent_stable", "no_recent_double_support"), ("live_ground", "tail_state_lost")):
        if not row[key]:
            return label
    return "recent_pass_only"


def summarize(rows):
    n = len(rows)
    return dict(episodes=n, strict=sum(r["completed"] for r in rows) / n,
                recent_and_live=sum(r["candidate"] for r in rows) / n,
                outcomes=dict(Counter(map(outcome, rows))))


def run(args):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
    from instinct_rl.runners import OnPolicyRunner

    train = args.conditions == "train"
    task = ev.TASK.replace("-Play-v0", "-v0") if train else ev.TASK
    cfg = parse_env_cfg(task, device=args.device, num_envs=2 * args.episodes)
    cfg.seed = args.seed
    buf = cfg.scene.motion_reference.motion_buffers["mirror"]
    buf.group, buf.rsi, buf.terrain = -2, False, args.terrain
    # Small headless evaluation batch, no large training contact buffer needed.
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    agent = load_cfg_from_registry(task, "instinct_rl_cfg_entry_point")
    env = InstinctRlVecEnvWrapper(gym.make(task, cfg=cfg))
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.device)
        raw = env.unwrapped
        policy = ev.load_policy(runner, args.checkpoint, cfg=raw.cfg)
        if train:
            # Freeze the saved normalizer, sample PPO actions with the saved noise std.
            def policy(obs):
                return runner.alg.actor_critic.act(runner.normalizers["policy"](obs))
        term = raw.termination_manager.get_term_cfg("segment_end").func
        term.metrics = audit_metrics(env.num_envs, env.device)
        with torch.no_grad():
            rows = ev.evaluate(env, policy, args.seed)
        groups = {g: summarize([r for r in rows if r["group"] == g]) for g in ev.GROUPS[2:]}
        report = dict(checkpoint=str(args.checkpoint.resolve()), seed=args.seed, conditions=args.conditions,
                      record_scores={"completed": "strict", "candidate": "recent_and_live"},
                      terrain=args.terrain, coordinate_frame=raw.cfg.coordinate_frame, groups=groups, records=rows)
        path = ev.ROOT / "logs/composable_parkour/mirror_eval" / datetime.now().strftime("down_%Y%m%d_%H%M%S_%f.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        for g, stats in groups.items():
            print(f"{g}: strict={stats['strict']:.1%}, recent_and_live={stats['recent_and_live']:.1%}, "
                  f"counts={stats['outcomes']}")
        print(f"Report: {path}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=512, help="Full starts per descent group")
    parser.add_argument("--conditions", choices=("train", "play"), default="train")
    parser.add_argument("--terrain", choices=("early", "middle", "late", "square", "short"), default="early")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.episodes < 1 or not args.checkpoint.is_file():
        parser.error("Specify an existing checkpoint and a positive episode count.")
    sys.argv = [sys.argv[0]]
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=args.device)
    try:
        run(args)
    finally:
        launcher.app.close()
