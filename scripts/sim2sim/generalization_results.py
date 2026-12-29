"""Per-condition generalization statistics. Empty cohorts are undefined, never zero."""

from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import fmean


FIELDS = ("experiment", "condition", "direction", "length", "width", "h_up", "h_down", "angle_deg", "exit_edge")
TRACKING = ("xy_error_mps", "yaw_error_radps", "displacement_m", "heading_change_deg")
MATRICES = {"up_recovery_rate": "Ascent recovery", "down_given_up_rate": "Descent recovery given ascent",
            "success_rate": "End-to-end success"}
TITLES = ("平台长度", "平台宽度", "平台高度", "接近角度", "上台后运动", "指定出口", "上下台高度组合")


def wilson(k, n):
    """Two-sided 95% Wilson score interval for k successes in n trials."""
    if not n:
        return None, None
    z = 1.959963984540054
    center = k + z*z/2
    spread = z * math.sqrt(k*(n-k)/n + z*z/4)
    return (0. if k == 0 else (center-spread)/(n+z*z),
            1. if k == n else (center+spread)/(n+z*z))


def _summarize(rows):
    result = {key: rows[0][key] for key in FIELDS}
    result["trials"] = len(rows)
    up = [r for r in rows if r["direction"] != "DOWN"]
    down = [r for r in rows if r["direction"] in ("DOWN", "CHAIN")]
    chain = [r for r in rows if r["direction"] == "CHAIN"]
    motion = [r for r in rows if r["experiment"] == 5 and r["up_recovered"]]

    def rate(name, event, cohort=rows, given=None):
        if given:
            cohort = [r for r in cohort if r[given]]
        k, n = sum(bool(r[event]) for r in cohort), len(cohort)
        result[name] = k / n if n else None
        result[name + "_k"], result[name + "_n"] = k, n
        result[name + "_low95"], result[name + "_high95"] = wilson(k, n)

    rate("start_rate", "started")
    rate("hand_contact_rate", "hand", up)
    rate("right_knee_contact_rate", "knee", up)
    rate("hand_to_knee_rate", "hand_to_knee", up, "hand")
    rate("foot_on_platform_rate", "foot_on_platform", up)
    rate("recovery_rate", "recovered")
    rate("recovery_given_start_rate", "recovered", rows, "started")
    rate("success_rate", "success")
    rate("fall_rate", "fallen")
    rate("timeout_rate", "timeout")
    rate("wrong_edge_rate", "wrong_edge")
    rate("post_recovery_failure_rate", "post_recovery_failure", rows, "recovered")
    rate("stable_rate", "stable", motion)
    rate("unexpected_exit_rate", "unexpected_exit", motion)
    rate("up_recovery_rate", "up_recovered", up)
    rate("down_start_rate", "down_started", down)
    rate("down_recovery_rate", "down_recovered", down)
    rate("down_given_up_rate", "down_recovered", chain, "up_recovered")
    # Report cumulative and conditional progress side by side for continuous episodes.
    for field, previous in (("platform_motion", "up_recovered"), ("reached_exit", "platform_motion"),
                            ("down_recovered", "reached_exit"), ("success", "down_recovered")):
        if field in ("platform_motion", "reached_exit"):
            rate(field + "_rate", field, chain)
        rate(f"{field}_given_{previous}_rate", field, chain, previous)

    for key in TRACKING:
        samples = [r[key] for r in rows if r[key] is not None]
        result[key] = fmean(samples) if samples else None
        result[key + "_n"] = len(samples)
    reasons = Counter(r["failure"] or "unknown" for r in rows if not r["success"])
    result["failure_counts"] = json.dumps(reasons, sort_keys=True, ensure_ascii=False)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["experiment"], r["condition"], r["direction"]].append(r)
    return sorted((_summarize(batch) for batch in groups.values()),
                  key=lambda g: (g["experiment"], g["length"], g["width"], g["h_up"], g["h_down"],
                                 g["angle_deg"], g["exit_edge"], g["direction"] == "DOWN"))


def _matrix_axes(rows, planned):
    heights = [(r["h_up"], r["h_down"]) for r in rows if r["experiment"] == 7]
    if planned is not None:
        heights.extend((r["h_up"], r["h_down"]) for r in planned if r["experiment"] == 7)
    return sorted({up for up, _ in heights}), sorted({down for _, down in heights})


def _matrices(directory, groups, axes):
    up, down = axes
    lookup = {(g["h_up"], g["h_down"]): g for g in groups}
    for metric in MATRICES:
        cells = [[lookup.get((y, x), {}).get(metric) for x in down] for y in up]
        with (directory / f"exp7_{metric}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["H_up/H_down", *down])
            for height, row in zip(up, cells, strict=True):
                writer.writerow([height, *("N/A" if v is None else v for v in row)])


def _percent(value):
    return f"{value:.1%}" if value is not None else "N/A"


def _markdown(rows, summaries):
    lines = ["# MuJoCo 995D 泛化评测", "", f"已记录 {len(rows)} 次试验，覆盖 {len(summaries)} 个条件。",
             "表中完整成功率按全部已记录试次统计，括号内为成功次数和试次数。区间采用双侧 95% Wilson 置信区间。"
             "N/A 表示分母为零或指标不适用。", "",
             "## 统计口径", "",
             "- 启动、接触、恢复、完整成功、摔倒、超时和错误出口均按本条件全部试次统计。"
             "手、右膝和足部上台仅适用于含上台的试次，手到膝以发生手撑的试次为分母。"
             "接触事件仅供诊断。",
             "- 连续任务的物理恢复要求完成两次恢复。恢复后失败以完成物理恢复的试次为分母。"
             "上台后稳定和意外离台以上台已恢复的运动试次为分母。",
             "- 条件率字段中的 given 后半部分为分母事件。"
             "实验 7 的条件下台恢复率以上台已恢复的全部试次为分母，包含中途失败的试次。",
             "- summary.csv 保存各比例、分子（_k）、分母（_n）、区间上下界（_low95、_high95）"
             "和失败原因计数。运动指标先逐试次测量，再对有记录的试次等权求均值并记录样本数。"]
    for exp, records in groupby(summaries, key=lambda g: g["experiment"]):
        groups = list(records)
        reasons = Counter()
        lines += ["", f"## 实验 {exp} · {TITLES[exp-1]}", ""]
        if exp == 5:
            extra = ["上台恢复", "台上稳定", "意外离台", "线速度误差 m/s", "角速度误差 rad/s", "位移 m", "航向变化 °"]
            rates = ("up_recovery_rate", "stable_rate", "unexpected_exit_rate")
        elif exp >= 6:
            extra = ["上台恢复", "台上运动", "指定出口", "下台恢复", "下台恢复给定上台恢复"]
            rates = ("up_recovery_rate", "platform_motion_rate", "reached_exit_rate",
                     "down_recovery_rate", "down_given_up_rate")
        else:
            extra = ["启动", "手撑", "右膝承重", "足部上台", "物理恢复"]
            rates = ("start_rate", "hand_contact_rate", "right_knee_contact_rate",
                     "foot_on_platform_rate", "recovery_rate")
        header = ["条件", "方向", *extra, "完整成功", "95% CI", "摔倒", "超时"]
        lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for g in groups:
            reasons.update(json.loads(g["failure_counts"]))
            label = g["condition"].removesuffix(" " + g["direction"])
            cells = [label, g["direction"], *(_percent(g[k]) for k in rates)]
            if exp == 5:
                cells += [f"{g[k]:.3f}" if g[k] is not None else "N/A" for k in TRACKING]
            cells += [f"{_percent(g['success_rate'])} ({g['success_rate_k']}/{g['trials']})",
                      f"{g['success_rate_low95']:.1%}–{g['success_rate_high95']:.1%}",
                      _percent(g["fall_rate"]), _percent(g["timeout_rate"])]
            lines.append("| " + " | ".join(cells) + " |")
        if reasons:
            lines += ["", "失败原因（占本实验失败试次）", ""]
            lines += [f"- {key} {n} 次（{n/sum(reasons.values()):.1%}）" for key, n in reasons.most_common()]
    return "\n".join(lines) + "\n"


def paired_comparison(directory, rows, previous):
    """Report only paired trial IDs, even when a baseline run was interrupted."""
    with previous.open(newline="", encoding="utf-8") as file:
        baseline = {r["trial_id"]: r["success"] == "True" for r in csv.DictReader(file)}
    groups = defaultdict(list)
    for row in rows:
        trial = row["trial_id"]
        if trial in baseline:
            groups[(row["experiment"], row["condition"])].append((baseline[trial], row["success"]))
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "condition", "paired_n", "baseline_rate", "baseline_low95",
                         "baseline_high95", "current_rate", "current_low95", "current_high95",
                         "delta_percentage_points", "gained", "lost"))
        for key, pairs in groups.items():
            n = len(pairs)
            a, b = map(sum, zip(*pairs))
            writer.writerow((*key, n, a/n, *wilson(a, n), b/n, *wilson(b, n),
                             100*(b-a)/n, pairs.count((False, True)), pairs.count((True, False))))


def write_results(directory: Path, rows: list[dict], *, plots=True, planned=None):
    """Summarize only completed trials. Include unobserved height pairs as N/A."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summaries = summarize(rows)
    (directory / "summary.md").write_text(_markdown(rows, summaries), encoding="utf-8")
    if not summaries:
        return
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    axes = _matrix_axes(rows, planned)
    if axes[0]:
        _matrices(directory, [g for g in summaries if g["experiment"] == 7], axes)
    if plots:
        from .generalization_figures import plot_results
        plot_results(directory / "figures", summaries, axes)
