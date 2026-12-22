"""Check all G1 teacher configurations under Isaac Lab without building a scene."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from unittest import TestCase


BASE = "Instinct-Unified-OmniLoco-G1"
AMP = "Instinct-Unified-OmniLoco-AMP-G1"
FUSION = "Instinct-Unified-OmniLoco-AMP-Fusion-G1"


def reward_table(legacy, fusion):
    """Resolved manager options, including weights and entity filters, before scene creation."""
    def terms(cfg):
        result = {}
        for name, term in vars(cfg).items():
            if term is None:
                continue
            entry = term.to_dict()
            entry["func"] = term.func.__name__
            for key, entity in entry["params"].items():
                if isinstance(entity, dict) and "name" in entity:
                    # Keep configured selectors. Numeric scene ids are resolved
                    # by the simulator later, and are not portable across scenes.
                    entry["params"][key] = {k: v for k, v in entity.items() if v is not None and v != slice(None)}
            result[name] = entry
        return result

    before, after = terms(legacy), terms(fusion)
    return {
        name: {"amp": before.get(name), "fusion": after.get(name), "changed": before.get(name) != after.get(name)}
        for name in dict.fromkeys((*before, *after))
    }


def check_configs():
    import gymnasium as gym
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import instinctlab.tasks  # noqa: F401
    from instinct_rl.amp_features import validate_front_scan

    check = TestCase()

    def load(task, play=False):
        key = task + ("-Play-v0" if play else "-v0")
        env = load_cfg_from_registry(key, "env_cfg_entry_point")
        runner = load_cfg_from_registry(key, "instinct_rl_cfg_entry_point")
        env.validate()
        runner.validate()
        return env, runner

    def snapshot(pair):
        return tuple(cfg.to_dict() for cfg in pair)

    old = {(task, play): load(task, play) for task in (BASE, AMP) for play in (False, True)}
    originals = {key: snapshot(pair) for key, pair in old.items()}
    legacy, legacy_runner = old[AMP, False]
    train, runner = load(FUSION)
    play, inference = load(FUSION, True)
    module = import_module("instinctlab.tasks.locomotion.config.g1.omni_loco_amp_fusion_env_cfg")
    for is_play, (env, agent) in enumerate(((train, runner), (play, inference))):
        key = FUSION + ("-Play-v0" if is_play else "-v0")
        entry = gym.spec(key).entry_point
        if isinstance(entry, str):
            package, name = entry.split(":")
            entry = getattr(import_module(package), name)
        check.assertIs(entry, module.G1OmniLocoAmpFusionEnv)
        check.assertIs(type(env), module.G1OmniLocoAmpFusionPlayEnvCfg if is_play else module.G1OmniLocoAmpFusionEnvCfg)
        check.assertEqual(agent.experiment_name, "g1_unified_omni_loco_amp_fusion")
        check.assertEqual(agent.policy.to_dict(), legacy_runner.policy.to_dict())
        check.assertEqual(agent.normalizers.to_dict(), legacy_runner.normalizers.to_dict())
        check.assertFalse(hasattr(agent.algorithm, "amp_dataset"))
        check.assertEqual(agent.algorithm.class_name, "PPO" if is_play else "OmniLocoAmpFusionPPO")
        check.assertEqual(hasattr(agent.algorithm, "fusion_manifest"), not is_play)
        check.assertEqual((env.decimation, env.sim.dt), (4, .005))
        check.assertEqual(env.commands.base_velocity.sequence_fraction, 0. if is_play else .25)
        check.assertEqual(env.commands.base_velocity.debug_vis, bool(is_play))
        check.assertEqual(env.rsi_probability, 0. if is_play else .5)
        check.assertEqual(hasattr(env.observations, "fusion_amp"), not is_play)
        check.assertFalse(hasattr(env.observations, "amp"))
        reference = old[AMP, bool(is_play)][0]
        for path in ("scene", "actions", "events", "terminations"):
            check.assertEqual(getattr(env, path).to_dict(), getattr(reference, path).to_dict())
        for group in ("policy", "critic"):
            check.assertEqual(getattr(env.observations, group).to_dict(), getattr(reference.observations, group).to_dict())
        scan = env.scene.height_scanner
        rays, _ = scan.pattern_cfg.func(scan.pattern_cfg, "cpu")
        validate_front_scan(rays + rays.new_tensor(scan.offset.pos))

    check.assertEqual((runner.num_steps_per_env, runner.save_interval, runner.max_iterations), (24, 500, 20500))
    check.assertTrue(runner.to_dict()["compact_logs"])
    check.assertEqual(runner.algorithm.expert_sampling, "stratified")
    check.assertEqual((runner.algorithm.disc_updates, runner.algorithm.disc_batch_size), (4, 2048))
    check.assertEqual((runner.algorithm.task_weight, runner.algorithm.style_scale), (.70, 4.))
    check.assertEqual((runner.algorithm.disc_learning_rate, runner.algorithm.entropy_coef), (1.e-4, .005))
    check.assertEqual(train.rewards.to_dict(), play.rewards.to_dict())
    check.assertEqual(train.commands.base_velocity.class_type, module.FusionVelocityCommand)
    endpoints = train.observations.fusion_amp.state.params["asset_cfg"]
    check.assertTrue(endpoints.preserve_order)
    check.assertEqual(tuple(endpoints.body_names), module.ENDPOINT_BODIES)
    table = reward_table(legacy.rewards, train.rewards)
    check.assertEqual({name: row["fusion"]["weight"] for name, row in table.items() if row["changed"]},
                      {"track_lin_vel_xy_exp": 1.5, "feet_slide": -.30, "flight_low_speed": -1.,
                       "foot_clearance_reward": 0., "foot_clearance": -1.})
    check.assertEqual(legacy.rewards.feet_slide.weight, -.25)
    check.assertEqual(legacy.rewards.foot_clearance_reward.weight, .5)
    check.assertIs(train.rewards.feet_slide.func, legacy.rewards.feet_slide.func)
    check.assertIs(train.rewards.foot_clearance.func, module.fusion_rewards.feet_clearance)
    params = train.rewards.foot_clearance.params
    check.assertEqual(params["command_name"], "base_velocity")
    check.assertEqual((params["target_height"], params["command_threshold"]), (.10, .10))
    check.assertEqual(tuple(params["site_offset"]), (.04, 0., -.035))
    check.assertEqual(params["asset_cfg"].body_names, ["left_ankle_roll_link", "right_ankle_roll_link"])

    # Reverse the creation order after mutating nested options on existing instances.
    expected = snapshot((train, runner))
    expected_play = snapshot((play, inference))
    train.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
    train.rewards.feet_slide.weight = -5.
    train.rewards.feet_y_distance.params["lateral_threshold"] = 3.
    train.scene.height_scanner.offset.pos = (0., 0., 0.)
    runner.policy.actor_hidden_dims[0] = 1
    check.assertEqual(snapshot((play, inference)), expected_play)
    check.assertEqual(snapshot(load(FUSION, True)), expected_play)
    check.assertEqual(snapshot(load(FUSION)), expected)
    for key in reversed(old):
        check.assertEqual(snapshot(old[key]), originals[key])
        check.assertEqual(snapshot(load(*key)), originals[key])
    print("[PASS] Baseline, AMP and Fusion Train/Play isolation. Resolved AMP -> Fusion weights:")
    for name, row in table.items():
        original = row["amp"]["weight"] if row["amp"] else None
        print(f"{name:30} {str(original):>10} -> {row['fusion']['weight']:g}")
    return table


def export_table(path, table, validation):
    report = {
        "validation": validation, "stage": "pre-scene config defaults",
        "note": "All weights are rates before dt=0.02 and the Fusion task multiplier 0.70. "
                "Entity selectors retain names. Weight zero disables a term.",
        "terms": table,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON path for all reward terms and differences.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        source = Path(__file__).resolve().parents[2] / "source"
        sys.path[:0] = [str(source / name) for name in ("instinctlab", "instinct_rl")]
        os.environ.pop("G1_FUSION_MANIFEST", None)
        os.environ.pop("AMP_MOTION_DIR", None)
        result = check_configs()
        if args.output is not None:
            export_table(args.output, result, "Isaac Lab AppLauncher, registered Train/Play configs, no scene")
    finally:
        launcher.app.close()
