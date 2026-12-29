"""Paired Stage 4A outcome counts. No simulator or checkpoint dependency."""

from collections import defaultdict

from .eval_v33c import _csv
from .selection_report import _table
from .v33c_report import _fmt, _num


def _recovered(row):
    if row["suite"] == "loco" or row["variant"] == "early_stop":
        return None
    if row["suite"] in ("c1", "c2"):
        # The command evaluator's 'recovered' also requires an eligible intervention.
        # Preserve raw physical recovery here and count effective switches separately.
        return row["down_recovered" if row["direction"] == "DOWN" else "up_recovered"]
    return row["recovered"]


def _metrics(row):
    yield "success", row["success"]
    recovered = _recovered(row)
    if recovered is not None:
        yield "recovery", recovered
    if row["direction"] == "CHAIN":
        yield "up_recovery", row["up_recovered"]
    if row["suite"] in ("c1", "c2") and row["variant"] != "baseline":
        yield "switch", row["intervened"]
        if row["variant"] != "early_stop":
            yield "recovery_given_switch", recovered if row["intervened"] else None
        if not row["intervened"]:
            recovered = False
    if recovered is not None:
        yield "response_given_recovery", row["success"] if recovered else None


def paired_tables(plan, results):
    """Keep all starts. Conditional metrics use each model's own eligible rows."""
    ids = {c["trial_id"] for c in plan}
    lookups = {model: {r["trial_id"]: r for r in rows} for model, rows in results.items()}
    if any(set(index) != ids or len(results[k]) != len(plan) for k, index in lookups.items()):
        raise ValueError("Incomplete or duplicate Stage 4A trial IDs.")
    groups = defaultdict(lambda: defaultdict(dict))
    trials, forks = [], defaultdict(dict)
    for case in plan:
        key, suite = case["trial_id"], case["suite"]
        pair = dict(trial_id=key, suite=suite, condition=case["condition"])
        for label, index in lookups.items():
            row = index[key]
            if any(row.get(k) != v for k, v in case.items()):
                raise ValueError(f"Mismatched {label} trial {key}")
            for name, value in _metrics(row):
                groups[suite, case["condition"], name][label][key] = value
            pair.update({label+"_success": row["success"], label+"_failure": row["failure"],
                         label+"_recovery": _recovered(row)})
        if "teacher" in results:
            pair["outcome"] = (("both_failed", "student_gained"), ("student_lost", "both_passed"))[
                int(pair["teacher_success"])][int(pair["student_success"])]
        trials.append(pair)
        if suite == "sizes" and case["direction"] in ("UP", "CHAIN"):
            forks[case["prefix_id"]][case["direction"]] = case

    # A failed approach counts once against the joint result. No filtering on recovery.
    for prefix, fork in forks.items():
        if not {"UP", "CHAIN"} <= fork.keys():
            continue
        stop, chain = fork["UP"], fork["CHAIN"]
        if any(stop[k] != chain[k] for k in ("start_x", "start_y", "start_yaw_deg", "length", "width")):
            raise ValueError(f"Mismatched control starts for {prefix}")
        size = f'{stop["length"]:.4g} x {stop["width"]:.4g}'
        for label, index in lookups.items():
            both = index[stop["trial_id"]]["success"] and index[chain["trial_id"]]["success"]
            groups["control", size, "stop_and_chain"][label][prefix] = both

    summary = []
    for (suite, condition, metric), series in groups.items():
        g = dict(suite=suite, condition=condition, metric=metric)
        for label, by_id in series.items():
            values = [v for v in by_id.values() if v is not None]
            n, k = len(values), sum(values)
            g.update({label+"_n": n, label+"_count": k, label+"_rate": k/n if n else None})
        if "teacher" in series:
            s, t = g["student_rate"], g["teacher_rate"]
            g["delta_pp"] = 100*(s-t) if s is not None and t is not None else None
            # Only compare gains and losses for common eligible starts.
            pairs = [(teacher, series["student"][i]) for i, teacher in series["teacher"].items()
                     if teacher is not None and series["student"][i] is not None]
            g.update(paired_n=len(pairs), student_gained=sum(not t and s for t, s in pairs),
                     student_lost=sum(t and not s for t, s in pairs), both_failed=sum(not t and not s for t, s in pairs))
        summary.append(g)
    return trials, summary


def write_report(out, plan, results, models, seed):
    trials, stats = paired_tables(plan, results)
    _csv(out / "paired_trials.csv", trials)
    _csv(out / "summary.csv", stats)
    paired = "teacher" in models
    lines = ["# Stage 4A · MuJoCo 深度闭环", "",
             f"种子 {seed}，每个模型 {len(plan)} 条计划。地形起点与 C.2 相同。平地每个固定指令独立运行一次。", ""]
    for model, info in models.items():
        lines.append(f'- {model} · `{info["path"]}` · SHA-256 `{info["sha256"]}`')
    if paired:
        lines += ["", "差值为学生减教师，单位为百分点。新增失败为教师通过但学生失败。"
                  "共同失败表示教师在该起点也失败。条件指标各用自身有效分母，配对增减只比较双方均有效的样本。"]
    lines += ["", "UP 恢复看登顶，DOWN 与连续通过看下层恢复。短台连续通过允许登顶后直接受控下台。"
              "平地、提前撤令不要求恢复。独立 UP 要求登顶后停车，独立 DOWN 要求落地后继续前进。"]

    def section(title, metrics):
        rows = [r for r in stats if r["metric"] in metrics]
        if not rows:
            return
        lines.append("## " + title)
        columns = ["组", "工况", "指标", "学生"]
        if paired:
            columns.extend(["教师", "Δ pp", "配对数", "新增失败", "挽回", "共同失败"])
        cells = []
        for r in rows:
            values = [r["suite"], r["condition"], metrics[r["metric"]], _fmt(r["student_count"], r["student_n"])]
            if paired:
                values += [_fmt(r["teacher_count"], r["teacher_n"]), _num(r["delta_pp"]),
                           *(str(r[k]) for k in ("paired_n", "student_lost", "student_gained", "both_failed"))]
            cells.append(values)
        _table(lines, columns, cells)

    section("同起点可控性", {"stop_and_chain": "停车与连续通过均成功"})
    section("完整成功率", {"success": "成功"})
    section("物理恢复", {"recovery": "目标面恢复", "up_recovery": "连续通过中登顶"})
    section("改令与恢复后跟令", {"switch": "实际改令", "recovery_given_switch": "改令后恢复 / 实际改令",
                               "response_given_recovery": "跟令成功 / 有效恢复"})
    lines += ["C1 在登顶恢复后改令。C2 提前撤令在接近期间触发，其余干预在上台手触台或下台摆腿事件后触发。"
              "改令分支的跟令率仅统计实际改令且恢复的试次。", "",
              "[汇总 CSV](summary.csv) · [逐起点结果](paired_trials.csv)"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
