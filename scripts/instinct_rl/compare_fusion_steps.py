"""Compare two matched Fusion Play reports without Isaac Sim or model files."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import eval_amp_fusion as ev
else:
    import eval_amp_fusion as ev


MATCH = ("protocol", "seed", "replicas", "initial_state_sha256", "dynamics_sha256", "commands_sha256",
         "screen", "dt_s", "contact_threshold_n", "debounce_samples", "command_consistency")
TURNS = ("turn_left", "turn_right")


def _check(report):
    if report.get("task") != ev.FUSION or report.get("protocol") != ev.PROTOCOL:
        raise ValueError(f"Expected Fusion Play task and protocol {ev.PROTOCOL}")
    if report.get("command_consistency") is not True:
        raise ValueError("Expected command_consistency on all steps")
    if set(report["cases"]) != set(ev.metrics.CASES):
        raise ValueError("Expected all Fusion Play cases")
    diagnostic = set()
    for name, case in report["cases"].items():
        expected = list(ev.metrics.segments(name))
        if case["replicas"] != report["replicas"] or len(expected) != len(case["segments"]):
            raise ValueError(f"{name}: inconsistent replicas or segments")
        for segment, (start, end, cmd) in zip(case["segments"], expected):
            if (tuple(segment["command"]) != cmd or segment["start_s"] != start * ev.metrics.DT
                    or segment["end_s"] != end * ev.metrics.DT):
                raise ValueError(f"{name}: unexpected command or duration")
            diagnostic.add(segment.get("foot_diagnostics") is not None)
    if len(diagnostic) != 1 or (True in diagnostic and not report.get("foot_screen")):
        raise ValueError("Incomplete foot diagnostics or missing foot_screen")
    return True in diagnostic


def _pair(old, new):
    return {"before": old, "after": new, "delta": new - old if old is not None and new is not None else None}


def _window(segment, phase):
    # Legacy JSON has whole-segment support and slip only. Never attribute
    # those averages to either the start or the steady window.
    if phase == "all":
        fields = {key: segment.get(key) for key in ("heading_change_rad", "planar_drift_m", "success_rate")}
        fields.update(segment["naturalness"])
    else:
        fields = dict(segment[phase])
        if phase == "steady":
            # This legacy mean uses complete replicas only. Keep it separate
            # from the diagnostic mean over all valid samples.
            fields["steady_signed_mps"] = segment.get("steady_signed_mps")
    if segment.get("foot_diagnostics"):
        fields.update(segment["foot_diagnostics"][phase])
    return {key: value for key, value in fields.items()
            if key != "reward_signals" and (value is None or isinstance(value, (int, float)))}


def _segment(old, new):
    result = {key: old[key] for key in ("command", "start_s", "end_s")}
    for phase in ("all", "first_second", "steady"):
        a, b = _window(old, phase), _window(new, phase)
        result[phase] = {key: _pair(a.get(key), b.get(key)) for key in sorted(a.keys() | b.keys())}
    return result


def _turn_screen(segment):
    """Screen spin only after tracking. Raw measurements remain available for every run."""
    def at_least(value, limit):
        # Float32 samples can land just below the inclusive 90% boundary.
        if value is None:
            return None
        return value >= limit or math.isclose(value, limit, rel_tol=1e-6)

    steady = segment["steady"]
    speed = steady["signed_wz_rad_s"]
    target = abs(segment["command"][2])
    spin = steady["contact_spin_mean_rad_s"]
    ref, new = speed["before"], speed["after"]
    tracking = {
        "baseline_at_least_80pct_target": at_least(ref, .8 * target),
        "after_at_least_80pct_target": at_least(new, .8 * target),
        "retains_90pct_speed": at_least(new, .9 * ref) if ref is not None and ref > 0 else None,
    }
    turns = segment["all"]["turn_successes"]
    comparable = (all(tracking.values()) and min(turns["before"], turns["after"]) > 0
                  and spin["before"] is not None and spin["before"] > 0 and spin["after"] is not None)
    return {
        **tracking,
        "spin_reduction_fraction": 1 - spin["after"] / spin["before"] if comparable else None,
        "spin_reduced_20pct": at_least(.8 * spin["before"], spin["after"]) if comparable else None,
        "both_feet_landed_replicas": steady["both_feet_landed_replicas"],
        "spin_per_rad": steady["spin_per_rad"],
        "turn_failures": segment["all"]["turn_failures"],
        "air_fraction": steady["air_fraction"],
        "synchronous_landings": steady["synchronous_landings"],
    }


def compare(before, after):
    for key in MATCH:
        if before.get(key) is None or before[key] != after.get(key):
            raise ValueError(f"Missing or unmatched {key}")
    diagnostic = [_check(report) for report in (before, after)]
    if all(diagnostic) and before["foot_screen"] != after["foot_screen"]:
        raise ValueError("Unmatched foot_screen")
    cases = {}
    for name in ev.metrics.CASES:
        old, new = before["cases"][name], after["cases"][name]
        case = {key: _pair(old.get(key), new.get(key)) for key in
                ("completed", "success_rate", "fall_rate", "timeout_rate", "invalid_replicas", "warmup_failures")}
        case["segments"] = [_segment(a, b) for a, b in zip(old["segments"], new["segments"])]
        cases[name] = case
    return {
        "before": before["checkpoint"], "after": after["checkpoint"],
        "matched": {key: before[key] for key in MATCH},
        "missing_foot_diagnostics": [label for label, ok in zip(("before", "after"), diagnostic) if not ok],
        "foot_screen": before["foot_screen"] if all(diagnostic) else None,
        "turn_screen": {name: _turn_screen(cases[name]["segments"][1]) for name in TURNS} if all(diagnostic) else None,
        "cases": cases,
    }


def display(result):
    def pair(entry):
        def value(x):
            if x is None:
                return "N/A"
            return str(x) if isinstance(x, int) else f"{x:.3f}"
        return value(entry["before"]) + ">" + value(entry["after"]) if entry else "N/A"

    if result["missing_foot_diagnostics"]:
        print("Missing --foot-diagnostics:", ", ".join(result["missing_foot_diagnostics"]))
    print(f"{result['matched']['replicas']} replicas. Before>after. Along-command speed (turns rad/s, others m/s).")
    print("Slip and air use the whole segment. Success and falls use the whole case.")
    print("Both feet counts replicas with effective left and right landings in the steady window.")
    titles = ("success", "falls", "steady speed", "steady spin", "slip", "air", "both feet")
    print(f"{'Scenario':<21}" + "".join(f"{key:>15}" for key in titles))
    for name, case in result["cases"].items():
        for i, segment in enumerate(case["segments"][1:], 1):
            label = name if i == 1 else f"  segment {i}"
            speed = "signed_wz_rad_s" if segment["command"][2] else "steady_signed_mps"
            steady, full = segment["steady"], segment["all"]
            columns = (case["success_rate"], case["fall_rate"], steady.get(speed),
                       steady.get("contact_spin_mean_rad_s"), full["slip_mps"], full["air_fraction"],
                       steady.get("both_feet_landed_replicas"))
            print(f"{label:<21}" + "".join(f"{pair(x):>15}" for x in columns))
    for name, checks in (result["turn_screen"] or {}).items():
        flags = [f"{key}={value if value is not None else 'N/A'}" for key, value in checks.items()
                 if key != "spin_reduction_fraction" and not isinstance(value, dict)]
        print(name, "steady", *flags,
              "spin_per_rad=" + pair(checks["spin_per_rad"]),
              "turn_failures=" + pair(checks["turn_failures"]),
              "sync=" + pair(checks["synchronous_landings"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON with all cases and windows, delta = after - before")
    args = parser.parse_args()
    try:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after)))
        if args.output:
            payload = json.dumps(result, indent=2, allow_nan=False)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
        display(result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
