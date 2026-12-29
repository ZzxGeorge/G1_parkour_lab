"""Read only physically paired cases. IDs alone are not comparable across sweeps."""

from pathlib import Path

from .eval_generalization import read_json

SCHEMA = "v33c.1"
_GRIDS = {"experiments", "up_heights", "down_heights", "lengths", "widths", "heights",
          "angles", "sizes", "exit_edges", "trials"}
_SIM = ("control_hz", "support", "contact_threshold_n", "max_flight_s", "max_exit_speed_mps",
        "walking_support_s")
_POSE = ("experiment", "direction", "length", "width", "h_up", "h_down", "angle_deg", "exit_edge",
         "repetition", "start_x", "start_y", "start_yaw_deg", "distance_m", "lateral_m")


def sources(roots, config, *, comparison=False):
    """Accept an original run or a parent containing multiple timestamped runs."""
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            continue
        for file in sorted(root.rglob("config.json"), reverse=True):
            old = read_json(file)
            checkpoint = old.get("checkpoint", {})
            digest = old.get("sha256") or (checkpoint.get("sha256") if isinstance(checkpoint, dict) else None)
            if not digest:
                continue
            same_model = digest == config["sha256"]
            if (comparison and same_model) or (not comparison and not same_model):
                continue
            if (any(old.get(k) != config[k] for k in _SIM)
                    or any(old.get("versions", {}).get(k) != config["versions"][k] for k in ("mujoco", "numpy", "torch"))
                    or any(old.get("protocol", {}).get(k) != v for k, v in config["protocol"].items() if k not in _GRIDS)):
                continue
            if (file.parent / "plan.json").is_file():
                yield file.parent, old


def _key(case):
    code = case.get("suite") or f"e{case['experiment']}"
    return (code, case.get("variant", code), *(case[k] for k in _POSE))


def matched_rows(runs, plan, *, comparison=False):
    """Import partial runs by exact geometry, pose, interventions and repetition."""
    if not runs or not plan:
        return {}
    wanted = {_key(case): case for case in plan if not comparison or case["suite"] == "e7"}
    matched = {}
    for folder, old in runs:
        for source in read_json(folder / "plan.json"):
            case = wanted.get(_key(source))
            if not case or case["trial_id"] in matched:
                continue
            if "suite" in source:
                # Adding E7 height pairs changes enumeration, and size sweeps
                # add cohort labels. Neither changes the physical rollout.
                ignore = {"trial_id", "prefix_id"} if case["suite"] == "e7" else set()
                if case["suite"] == "sizes":
                    ignore = {"size_axis", "size_in_range", "size_group"}
                if old.get("schema") != SCHEMA or any(
                    source.get(k) != case.get(k) for k in (source.keys() | case.keys()) - ignore
                ):
                    continue
            elif case["suite"] not in ("e6", "e7"):
                continue
            name = source["trial_id"] + ".json"
            path = folder / "successes" / name
            if not path.exists():
                path = folder / "failures" / name
            if not path.exists():
                continue
            row = read_json(path)
            if any(row.get(k) != v for k, v in source.items()):
                continue
            # A partial stop cannot be reconstructed from the final pose alone.
            if (case["suite"] in ("sizes", "c3") and case["direction"] == "UP"
                    and row.get("up_recovered") and not {"recovery_yaw_deg", "stop_lateral_m"} <= row.keys()):
                continue
            # Previous A.1 annotations are external to the policy rollout.
            row = {k: v for k, v in row.items() if not k.startswith("a1_")}
            matched[case["trial_id"]] = {**row, **case, "reused_from": str(path)}
        if len(matched) == len(wanted):
            break
    return matched
