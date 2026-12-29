"""Experiment 7 rates, checkpoint choice and paired diagnostic report."""

from collections import Counter
import csv
from pathlib import Path

from .generalization_plan import H0
from .generalization_results import _summarize


HEIGHTS = (.45, .50, H0, .60, .65, .70)
GROUPS = {"regular": (.50, H0, .60), "boundary": (.45, .65), "extreme": (.70,)}
GATES = {"h0_success_rate": "H0 完整成功", "regular_success_rate": "常规组完整成功",
         "exit_given_up": "上台恢复后到达指定出口"}
TARGET = .95


def _rate(result, name, rows, event, given=None):
    cohort = [r for r in rows if not given or r[given]]
    n = len(cohort)
    k = sum(bool(r[event]) for r in cohort)
    result[name] = k / n if n else None
    result[name + "_k"], result[name + "_n"] = k, n


def rates(rows):
    # Use the original cumulative milestones, including ordered recovery and
    # its hand -> right knee conditional denominator. Keep raw k/n for audit.
    base = _summarize(rows)
    result = {"trials": len(rows)}
    for name in ("success_rate", "up_recovery_rate", "reached_exit_rate", "down_start_rate",
                 "down_recovery_rate", "fall_rate", "timeout_rate", "wrong_edge_rate", "hand_contact_rate",
                 "right_knee_contact_rate", "hand_to_knee_rate", "foot_on_platform_rate"):
        for suffix in ("", "_k", "_n"):
            result[name.removeprefix("right_") + suffix] = base[name + suffix]
    _rate(result, "exit_given_up", rows, "reached_exit", "up_recovered")
    _rate(result, "down_given_trigger", rows, "down_recovered", "down_started")
    _rate(result, "success_given_up", rows, "success", "up_recovered")
    result["failure_counts"] = base["failure_counts"]
    return result


def summarize_runs(runs):
    overall, by_height = [], []
    for path, rows in runs.items():
        result = dict(checkpoint=path.name, path=str(path), **rates(rows))
        for h in HEIGHTS:
            batch = [r for r in rows if r["h_up"] == h]
            by_height.append(dict(checkpoint=path.name, h_up=h, h_down=H0, **rates(batch)))
        _rate(result, "h0_success_rate", [r for r in rows if r["h_up"] == H0], "success")
        for group, heights in GROUPS.items():
            subset = [r for r in rows if r["h_up"] in heights]
            _rate(result, group + "_up_recovery_rate", subset, "up_recovered")
            _rate(result, group + "_success_rate", subset, "success")
        result["qualified"] = all(result[k] is not None and result[k] >= TARGET for k in GATES)
        overall.append(result)
    return overall, by_height


def choose(overall):
    """Use the worst gate deficit, then the sum of deficits, only if no model passes."""
    candidates = [r for r in overall if r["qualified"]]
    if not candidates:
        def deficit(r):
            gaps = [max(0., TARGET - (r[k] or 0.)) for k in GATES]
            return max(gaps), round(sum(gaps), 12)
        smallest = min(map(deficit, overall))
        candidates = [r for r in overall if deficit(r) == smallest]

    # Identical denominators (40). One trial is the resolution of the boundary cohort.
    best_k = max(r["boundary_up_recovery_rate_k"] for r in candidates)
    close = [r for r in candidates if r["boundary_up_recovery_rate_k"] >= best_k - 1]
    return max(close, key=lambda r: (r["success_rate"], -r["wrong_edge_rate"], -r["fall_rate"],
                                     r["boundary_up_recovery_rate"]))


def pct(value):
    return "N/A" if value is None else f"{value:.1%}"


def fraction(r, key):
    if r[key] is None:
        return "N/A"
    return f"{pct(r[key])} ({r[key + '_k']}/{r[key + '_n']})"


def _table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def _paired_trend(lines, runs, overall, lookup):
    # Pair on the same initial state AND a successful ascent in both models.
    # Otherwise a policy that loses hard ascents could appear to steer better.
    lines += ["## 航向稳定性与越障能力", "",
              "实验七全程无航向纠偏。条件出口率和错误边缘率可反映平台直行表现，也受上台后的姿态和位置影响。"
              "原始航向变化字段只覆盖落地后响应段，不能用作全程偏航。", ""]
    if len(runs) == 1:
        lines.append("仅评测了一个模型，无法比较训练过程中的变化。")
        return

    ref = overall[0]["checkpoint"]
    base = {r["trial_id"]: r for r in next(iter(runs.values()))}
    lines.append(f"配对基准为 {ref}。出口率仅比较两者都完成上台恢复的相同初始状态。"
                 "新增和丢失次数按所有配对试次的完整成功事件统计。")
    table = []
    changes_by_model = []
    for path, rows in list(runs.items())[1:]:
        common = [r for r in rows if r["up_recovered"] and base[r["trial_id"]]["up_recovered"]]
        prior = [base[r["trial_id"]] for r in common]
        n = len(common)
        old = sum(r["reached_exit"] for r in prior)
        new = sum(r["reached_exit"] for r in common)
        changes_by_model.append((n, old, new))
        gained = sum(r["success"] and not base[r["trial_id"]]["success"] for r in rows)
        lost = sum(not r["success"] and base[r["trial_id"]]["success"] for r in rows)
        changes = []
        for h in (.45, .65):
            diff = lookup[path.name, h]["up_recovery_rate"] - lookup[ref, h]["up_recovery_rate"]
            changes.append(f"{100*diff:+.1f}")
        table.append([path.name, str(n), pct(old/n if n else None), pct(new/n if n else None),
                      *changes, str(gained), str(lost)])
    _table(lines, ["模型", "共同上台恢复数", "基准出口率", "当前出口率", "0.45 m 恢复变化 (百分点)",
                   "0.65 m 恢复变化 (百分点)", "新增成功", "丢失成功"], table)
    n, old, new = changes_by_model[-1]
    if not n:
        lines.append("首末模型没有共同上台恢复样本，无法据此比较直行表现。")
    else:
        change = "提高" if new > old else "降低" if new < old else "持平"
        lines.append(f"从 {ref} 到 {overall[-1]['checkpoint']}，共同上台恢复样本的出口率{change}"
                     f"（{old}/{n} → {new}/{n}）。")
    first, last = overall[0], overall[-1]
    lines.append(f"同期边界组上台恢复率从 {pct(first['boundary_up_recovery_rate'])} 变为 "
                 f"{pct(last['boundary_up_recovery_rate'])}，错误边缘率从 {pct(first['wrong_edge_rate'])} "
                 f"变为 {pct(last['wrong_edge_rate'])}。单高度共 20 次，一次结果对应 5 个百分点。")


def _report(runs, overall, by_height, best):
    lookup = {(r["checkpoint"], r["h_up"]): r for r in by_height}
    name = best["checkpoint"]
    lines = ["# V3.3-B 初始化模型筛选", "",
             f"推荐 **{name}**" + ("，三项门槛均通过。" if best["qualified"] else "，仅作候选，未通过全部门槛。"),
             "", f"`{best['path']}`", "",
             f"每个模型配对评测 {best['trials']} 次，平台 6 × 3 m，下台固定 H0 = {H0} m。"
             "沿用实验七的 0.4 s 静立，随后持续发送 (0.8, 0, 0)，摩擦系数 0.6，随机种子 42。",
             "", "## 总体表现"]
    _table(lines, ["模型", "完整成功", "上台恢复", "指定出口", "下台恢复", "摔倒", "超时", "错误边缘"],
           ([r["checkpoint"], *(pct(r[k]) for k in ("success_rate", "up_recovery_rate", "reached_exit_rate",
              "down_recovery_rate", "fall_rate", "timeout_rate", "wrong_edge_rate"))] for r in overall))
    lines.append("下表括号内为实际次数。N/A 表示分母为零。")
    _table(lines, ["模型", "出口 / 上台恢复", "下台恢复 / 下台触发", "完整成功 / 上台恢复", "通过全部门槛"],
           ([r["checkpoint"], *(fraction(r, k) for k in ("exit_given_up", "down_given_trigger", "success_given_up")),
             "是" if r["qualified"] else "否"] for r in overall))
    for key, title in (("up_recovery_rate", "按上台高度对比上台恢复率"), ("success_rate", "按上台高度对比完整成功率")):
        lines.append("## " + title)
        _table(lines, ["模型", *("H0" if h == H0 else f"{h:.2f} m" for h in HEIGHTS)],
               ([r["checkpoint"], *(pct(lookup[r["checkpoint"], h][key]) for h in HEIGHTS)] for r in overall))
        lines.extend([f"![{title}]({key}_heatmap.png)", ""])
    lines += ["## 高度分组", "",
              "常规组含 0.50、H0、0.60 m，边界组含 0.45、0.65 m，极限组仅含 0.70 m。"]
    _table(lines, ["模型", "常规恢复", "常规成功", "边界恢复", "边界成功", "极限恢复", "极限成功"],
           ([r["checkpoint"], *(fraction(r, g + "_" + k) for g in GROUPS
             for k in ("up_recovery_rate", "success_rate"))] for r in overall))
    lines.extend(["![模型指标](checkpoint_metrics.png)", ""])
    _paired_trend(lines, runs, overall, lookup)

    lines += ["", "## 推荐依据与风险", "",
              "H0 完整成功率、常规组完整成功率和上台恢复后的指定出口率均要求 ≥ 95%。"
              "优先比较达标模型，边界组上台恢复次数相差不超过最高值 1 次（2.5 个百分点）视为接近。"
              "再依次比较全部试次完整成功率、较低的错误边缘率和较低的摔倒率。"
              "仍相同时取边界恢复次数较高者，完全同分取较早的模型。极限组仅参与总体统计。", ""]
    if not best["qualified"]:
        missing = "、".join(label for key, label in GATES.items() if (best[key] or 0.) < TARGET)
        lines += ["**没有模型满足全部门槛。** 先最小化三项门槛中最大的缺口，再最小化缺口之和。"
                  f"无分母的条件率按未达标且缺口为 95 个百分点处理。{name} 仍未达标的项目为{missing}。", ""]
    else:
        passed = [r for r in overall if r["qualified"]]
        high = max(r["boundary_up_recovery_rate_k"] for r in passed)
        close = [r for r in passed if high - r["boundary_up_recovery_rate_k"] <= 1]
        lines.append(f"{len(passed)} 个模型通过门槛。达标模型中边界组最多恢复 {high} 次，"
                     f"进入最终比较的有 {'、'.join(r['checkpoint'] for r in close)}。")
        if len(close) > 1:
            lines.append("最终候选的完整成功次数依次为" + "、".join(
                f"{r['checkpoint']} {r['success_rate_k']} 次" for r in close) + "。")
    lines.append(f"{name} 的" + "，".join(f"{label}为 {fraction(best, k)}" for k, label in GATES.items()) + "。")
    lines.append(f"边界组上台恢复率为 {fraction(best, 'boundary_up_recovery_rate')}，"
                 f"全程成功率为 {fraction(best, 'success_rate')}，错误边缘率为 {pct(best['wrong_edge_rate'])}，"
                 f"摔倒率为 {pct(best['fall_rate'])}。")
    boundary = lookup[name, .65]
    lines.extend(["", f"重点关注 0.65 m，上台恢复率 {fraction(boundary, 'up_recovery_rate')}，"
                  f"手撑后右膝承重率 {fraction(boundary, 'hand_to_knee_rate')}，"
                  f"足部上台率 {fraction(boundary, 'foot_on_platform_rate')}。"])
    failures = Counter(r["failure"] for r in runs[Path(best["path"])] if not r["success"])
    if failures:
        worst = min(HEIGHTS, key=lambda h: lookup[name, h]["success_rate"])
        lines.append(f"完整成功率最低的高度为 {worst:.4g} m（{pct(lookup[name, worst]['success_rate'])}）。"
                     "主要失败分类为" + "、".join(f"{k} {n} 次" for k, n in failures.most_common(3)) + "。")
    else:
        lines.append("本轮未观察到失败。筛选仅覆盖固定速度和下台高度，未验证其他指令和下台高度。")
    lines.extend(["", "## 原始实验七结果", ""])
    for path in runs:
        lines.append(f"- [{path.name}]({path.stem}/summary.md)")
    return "\n".join(lines) + "\n"


def write_comparison(out, runs):
    from .selection_figures import write_figures

    overall, by_height = summarize_runs(runs)
    best = choose(overall)
    for r in overall:
        r["recommended"] = r is best
    for filename, rows in (("checkpoint_comparison.csv", overall), ("checkpoint_by_height.csv", by_height)):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: v if v is not None else "N/A" for k, v in row.items()})
    write_figures(out, overall, by_height)
    (out / "checkpoint_comparison.md").write_text(_report(runs, overall, by_height, best), encoding="utf-8")
    return best
