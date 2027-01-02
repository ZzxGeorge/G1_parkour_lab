"""Stage 3M.1 paired evaluation. Only starts and real velocity commands depend on the plan."""

from collections import Counter, defaultdict
from statistics import mean

from . import stage2m1_eval as base
from .stage2m1_eval import CLIMB_CASES, FULL, LOCO_CASES, NAT, RSI
from .step35_metrics import FAILURE_REASONS


# Values index the Step35 command scripts. The 14 original cases use mode 0.
CHECKS = {"withdraw": 1, "release": 2, "turn": 3, "compound": 4}
STEP_CASES = tuple(f"step35_{direction}_{suffix}" for direction in ("up", "down")
                   for suffix in (*FULL, *RSI, *NAT, *CHECKS))
CASES = LOCO_CASES + CLIMB_CASES + STEP_CASES
GROUPS = base.GROUPS + ("step35_main", "step35_checks")


def select_cases(group):
    if group == "all":
        return CASES
    if group in CASES:
        return (group,)
    if group == "step35_main":
        return base.STEP_CASES
    if group == "step35_checks":
        return tuple(c for c in STEP_CASES if c not in base.STEP_CASES)
    if group in ("step35", "step35_up", "step35_down"):
        return tuple(c for c in STEP_CASES if c.startswith(group + "_"))
    return base.select_cases(group)


class EvaluationPlan(base.EvaluationPlan):
    """Use the existing 0.8 m/s Natural start for each additional command probe."""

    def __init__(self, cases, num_envs, seed, device):
        if num_envs <= 0 or any(c not in CASES for c in cases):
            raise ValueError("Expected named Stage 3M.1 cases and a positive number of environments.")
        starts = [c if c in base.CASES else c.rsplit("_", 1)[0] + "_natural" for c in cases]
        super().__init__(starts, num_envs, seed, device)
        self.names = [c for c in cases for _ in range(self.count)]
        # LOCO and Climb58 keep their original case indices for the inherited scripts.
        self.case = self.case.new_tensor([CASES.index(c) for c in self.names])
        self.step_mode = self.start_source.new_tensor(
            [CHECKS.get(c.split("_", 2)[2], 0) for c in self.names if c in STEP_CASES]
        )


class FirstAttempts(base.FirstAttempts):
    """Keep the first outgoing verdict and the command executed on its final tick."""

    def step(self, row, done, tick):
        before = len(self.rows)
        finished = super().step(row, done, tick)
        ended = self.rows[before:]
        if ended:
            ids = [r["env_id"] for r in ended]
            for name in ("command", "measured", "entry_command", "core_command"):
                if name not in row:
                    continue
                for result, value in zip(ended, row[name][ids].tolist(), strict=True):
                    result[name] = value
            for result in ended:
                case = result["case"]
                if case not in STEP_CASES:
                    continue
                if case.endswith("_withdraw"):
                    result["success"] = bool(result["cancel_success"])
                # A fall during FOLLOW cannot undo physical completion or score a follow.
                result["follow_success"] = bool(result["follow_success"] and result["follow_available"]
                                                and result["recovered"] and not result["fall"])
        return finished


def _rate(rows, key):
    return mean(float(r[key]) for r in rows) if rows else None


def metrics(rows):
    case = rows[0]["case"]
    if case in LOCO_CASES + CLIMB_CASES:
        out = base.metrics(rows)
        if case in CLIMB_CASES:
            out.update(response_rate=_rate(rows, "response"), mean_xy_error=_rate(rows, "xy_error"),
                       mean_yaw_error=_rate(rows, "yaw_error"))
        return out
    out = dict(n=len(rows), success_rate=_rate(rows, "success"), fall_rate=_rate(rows, "fall"),
               timeout_rate=_rate(rows, "timeout"), wrong_edge_rate=_rate(rows, "wrong_edge"))
    if case.endswith("_withdraw"):
        out.update(cancelled_rate=_rate(rows, "cancelled"), cancel_success_rate=_rate(rows, "cancel_success"),
                   unintended_rate=_rate(rows, "unintended"), entered_rate=_rate(rows, "entered"))
        return out

    # Denominators are assigned at reset. A missed trigger, an early fall or a
    # missing lead remains in the original crossing cohort.
    completed = [r for r in rows if r["completed"]]
    follow = [r for r in rows if r["follow_available"]]
    failures = Counter(FAILURE_REASONS[r["failure_code"]] if 0 < r["failure_code"] < len(FAILURE_REASONS)
                       else "timeout" if r["timeout"] else "other" for r in rows if not r["completed"])
    out.update(physical_completion_rate=_rate(rows, "completed"), recovery_rate=_rate(rows, "recovered"),
               follow_success_rate=_rate(rows, "follow_success"), follow_available=len(follow),
               follow_unavailable=len(rows) - len(follow),
               follow_given_space=_rate(follow, "follow_success"), fall_given_completion=_rate(completed, "fall"),
               completed_correct_rate=mean(float(r["completed"] and r["correct_side"]) for r in rows),
               unknown_first_rate=mean(float(r["lead"] < 0) for r in rows),
               second_given_first=_rate([r for r in rows if r["first_foot"]], "second_foot"),
               failures=dict(failures))
    for key in ("first_foot", "second_foot", "wrist_support", "knee_support", "aux_support",
                "aux_before_first", "aux_after_first"):
        out[key + "_rate"] = _rate(rows, key)
    suffix = case.split("_", 2)[2]
    if suffix in FULL + RSI:
        out["mean_alpha"] = _rate(rows, "alpha")
        return out
    entered = [r for r in rows if r["entered"]]
    changed = [r for r in entered if r["changed"]]
    out.update(triggered=len(entered), entered_rate=_rate(rows, "entered"),
               success_given_trigger=_rate(entered, "success"), mean_alpha=_rate(entered, "alpha"),
               mean_entry_speed=_rate(entered, "entry_speed"), mirror_rate=_rate(entered, "mirror"),
               mean_entry_actual=_rate(entered, "entry_actual"), no_history_count=sum(r["no_history"] for r in entered),
               mean_cost=_rate(entered, "cost"), mean_confidence=_rate(entered, "confidence"),
               extended_rate=_rate(rows, "extended"), stalled_rate=_rate(rows, "stalled"),
               changed_given_trigger=_rate(entered, "changed"), mean_switch_step=_rate(changed, "switch_step"),
               start_distance_range=[min(r["start_distance"] for r in rows), max(r["start_distance"] for r in rows)])
    return out


def _groups(rows):
    groups = defaultdict(list)
    for r in rows:
        case = r["case"]
        groups[case].append(r)
        if case in base.STEP_CASES:
            _, direction, suffix = case.split("_", 2)
            source = "full" if suffix in FULL else "rsi" if suffix in RSI else "natural"
            groups[f"step35_{direction}_{source}_all"].append(r)
            if source == "full":
                groups["step35_full_all"].append(r)
    return groups


def summarize(rows):
    return {key: metrics(group) for key, group in _groups(rows).items()}


def compare(baseline, result):
    """Compute student minus baseline on the same first-attempt rows and definitions."""
    ref = {r["env_id"]: r for r in baseline["rows"]}
    if (len(ref) != len(baseline["rows"]) or len(ref) != len(result["rows"])
            or {k: r["case"] for k, r in ref.items()} != {r["env_id"]: r["case"] for r in result["rows"]}):
        raise ValueError("Expected the same unique env IDs and cases in both reports.")
    old = {k: v for k, v in result["metrics"].items() if k in LOCO_CASES + CLIMB_CASES}
    changes = base.compare(baseline, dict(result, metrics=old))
    for key, rows in _groups(result["rows"]).items():
        if key in old:
            continue
        pairs = [(r["success"], ref[r["env_id"]]["success"]) for r in rows]
        stats, previous = result["metrics"][key], baseline["metrics"][key]
        paired = dict(delta=stats["success_rate"] - previous["success_rate"],
                      gains=sum(a and not b for a, b in pairs), losses=sum(b and not a for a, b in pairs))
        for metric in ("physical_completion_rate", "recovery_rate", "follow_success_rate", "aux_support_rate"):
            if metric in stats:
                paired["delta_" + metric] = stats[metric] - previous[metric]
        changes["paired"][key] = paired
    return changes
