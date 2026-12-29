"""Paired Climb58 cases. Keep the original pose generator, including E4's exact yaw."""

from collections import Counter

from .generalization_plan import H0, Protocol, make_plan
from .selection_report import HEIGHTS

SUITES = ("c1", "c2", "c3", "e6", "e7", "heading")


def protocol(trials, seed):
    return Protocol(experiments=(1, 2, 4, 6, 7), trials=trials, seed=seed, lengths=(1., 1.5, 2., 3.),
                    widths=(1., 1.5, 2.), angles=(0., -15., 15., -30., 30.), sizes=(6.,),
                    up_heights=HEIGHTS, down_heights=(H0,))


def _case(cfg, base, suite, variant, prefix, **overrides):
    case = dict(base, **overrides, suite=suite, variant=variant, prefix_id=prefix)
    if suite not in ("e6", "e7"):
        case["trial_id"] = f"{prefix}-{variant}"
    top = max(case["h_up"], case["h_down"])
    case.update(spawn="platform" if case["direction"] == "DOWN" else "ground",
                surfaces=dict(entry_z=top-case["h_up"], top_z=top, exit_z=top-case["h_down"]))
    if suite in ("c1", "c2"):
        from .v33c_commands import command_plan
        schedule = command_plan(cfg, case)
    else:
        forward = [cfg.speed, 0., 0.]
        stop = case["direction"] == "UP"
        schedule = dict(approach=forward, event="up_recovered" if stop else "down_recovered",
                        command=[0., 0., 0.] if stop else forward, post_s=cfg.post_s,
                        transit="waypoints" if suite == "e6" else "forward")
    case["command_plan"] = dict(schedule, warmup_s=cfg.warmup_s, warmup=[0., 0., 0.])
    return case


def plan_cases(cfg, suites, c1_height=H0):
    """Use one 3x3 reference for both length and width. Angle zero has no yaw noise."""
    plan = []
    for base in make_plan(cfg):
        exp, direction, rep = base["experiment"], base["direction"], base["repetition"]
        if exp == 6 and base["exit_edge"] == "+X" and "c1" in suites:
            for branch in ("forward", "stop", "left", "right"):
                plan.append(_case(cfg, base, "c1", branch, f"C1-{rep:04d}", direction="UP",
                                  condition=branch, h_up=c1_height, h_down=c1_height))
        if exp == 1 and base["length"] == 3. and "c2" in suites:
            for branch in ("baseline", "early_stop", "stop", "left", "right"):
                plan.append(_case(cfg, base, "c2", branch, f"C2-{direction}-{rep:04d}",
                                  condition=f"{branch} {direction}"))
        if exp in (1, 2) and "c3" in suites:
            prefix = "C3-" + base["trial_id"]
            plan.append(_case(cfg, base, "c3", "length" if exp == 1 else "width", prefix))
            if exp == 1 and direction == "UP" and base["length"] < 3.:
                plan.append(_case(cfg, base, "c3", "short_chain", prefix, direction="CHAIN",
                                  condition=f"short_chain L={base['length']:g}"))
        if exp == 4 and "c3" in suites:
            for height in ((H0, .50, .65) if abs(base["angle_deg"]) <= 15. else (H0,)):
                label = "H0" if height == H0 else f"{height:.2f}"
                plan.append(_case(cfg, base, "c3", "angle", f"C3-{label}-{base['trial_id']}",
                                  h_up=height, h_down=height, condition=f"{label} {base['condition']}"))
        if exp in (6, 7) and f"e{exp}" in suites:
            key = f"e{exp}"
            plan.append(_case(cfg, base, key, key, base["trial_id"]))
    return plan


def arc_followups(cfg, rows):
    """Only repeat turns with a net recovery loss on the actually intervened pairs."""
    baseline = {r["prefix_id"]: r for r in rows if r["suite"] == "c2" and r["variant"] == "baseline"}
    changes = Counter()
    for row in rows:
        if row["suite"] == "c2" and row["variant"] in ("left", "right") and row["intervened"]:
            before = baseline[row["prefix_id"]]["recovered"]
            changes[row["direction"], row["variant"]] += int(before) - int(row["recovered"])
    if not any(delta > 0 for delta in changes.values()):
        return []
    plan = []
    for base in plan_cases(cfg, ("c2",)):
        if changes[base["direction"], base["variant"]] > 0:
            name = "arc_" + base["variant"]
            plan.append(_case(cfg, base, "c2", name, base["prefix_id"], condition=f"{name} {base['direction']}"))
    return plan
