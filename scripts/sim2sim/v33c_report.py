"""Paired counts and decision report for V3.3-C.1. No simulator dependency."""

from collections import Counter, defaultdict
import csv
from statistics import fmean

from .generalization_plan import H0
from .selection_report import _table

DEFAULT_THRESHOLDS = dict(e7=.95, c1=.80, early_stop=.90, paired_drop=.10, min_pairs=10)
BRANCHES = ("forward", "stop", "left", "right")
INTERVENTIONS = ("stop", "left", "right")
NAMES = dict(forward="直行", stop="停止", left="左转", right="右转", early_stop="提前撤令",
             baseline="持续前进", arc_left="预先左转", arc_right="预先右转")
KEYS = ("suite", "variant", "direction", "h_up", "h_down", "length", "width", "angle_deg", "exit_edge")


def _rate(k, n):
    return k / n if n and k is not None else None


def _count(rows, field):
    return sum(bool(r.get(field)) for r in rows)


def _averages(g, rows, fields):
    for key in fields:
        values = [r[key] for r in rows if r.get(key) is not None]
        g[key], g[key + "_n"] = (fmean(values) if values else None), len(values)


def _base(first, rows):
    g = {key: first[key] for key in (*KEYS, "condition")}
    g["n"] = len(rows)
    for name, field in (("success", "success"), ("recovery", "recovered"), ("up_recovery", "up_recovered"),
                        ("down_recovery", "down_recovered"), ("wrong_edge", "wrong_edge"), ("fall", "fallen")):
        g[field] = _count(rows, field)
        g[name + "_rate"] = _rate(g[field], len(rows))
    return g


def _c1(rows):
    # A failed approach counts once in N. Branch rates use only the shared recovery cohort.
    forks = defaultdict(dict)
    for r in rows:
        forks[r["prefix_id"]][r["variant"]] = r
    valid = []
    for key, block in forks.items():
        if set(block) != set(BRANCHES) or len({r["triggered"] for r in block.values()}) != 1:
            raise ValueError(f"Incomplete or inconsistent C1 prefix {key}")
        if block["forward"]["triggered"]:
            valid.append(block)
    n, r = len(forks), len(valid)
    k = sum(all(row["success"] for row in block.values()) for block in valid)
    total = {key: rows[0][key] for key in KEYS}
    yield dict(total, variant="all", condition="C1", n=n, recovered=r, success=k, response_rate=_rate(k, r),
               recovery_rate=_rate(r, n), success_rate=_rate(k, n))
    for name in BRANCHES:
        cohort = [block[name] for block in valid]
        g = _base(next(iter(forks.values()))[name], cohort)
        _averages(g, cohort, ("displacement_m", "forward_m", "braking_distance_m", "max_lateral_m",
                              "max_vertical_m", "min_margin_m", "heading_change_deg", "turn_error_deg"))
        if name in ("left", "right"):
            g["turn_within_20"] = _count(cohort, "turn_within_20")
            g["turn_within_20_rate"] = _rate(g["turn_within_20"], r)
        yield g


def _c2(g, rows, baseline):
    variant = g["variant"]
    for field in ("triggered", "pre_failure", "too_late", "untriggered"):
        g[field] = _count(rows, field)
    if variant == "baseline" or variant.startswith("arc_"):
        g["effective"] = None
        g["arc_switches"] = _count(rows, "intervened") if variant.startswith("arc_") else None
        return
    actual = [r for r in rows if r["intervened"]]
    n = g["effective"] = len(actual)
    g["success"] = _count(actual, "success")
    g["success_rate"] = _rate(g["success"], len(rows))
    g["effective_success_rate"] = _rate(g["success"], n)
    if variant == "early_stop":
        # No destination recovery is required when braking before an edge.
        g["recovered"] = g["recovery_rate"] = None
        _averages(g, actual, ("min_margin_m", "braking_distance_m"))
        return
    g["recovered"] = _count(actual, "recovered")
    g["recovery_rate"] = _rate(g["recovered"], len(rows))
    g["effective_recovery_rate"] = _rate(g["recovered"], n)
    g["follow_given_recovery"] = _rate(g["success"], g["recovered"])
    # Match by shared prefix, never by execution order. Arc trials have a different command prefix.
    pairs = [(r, baseline[r["direction"], r["prefix_id"]]) for r in actual]
    g["paired_baseline"] = sum(bool(b["recovered"]) for _, b in pairs)
    g["paired_baseline_rate"] = _rate(g["paired_baseline"], n)
    g["paired_delta_pp"] = 100 * (g["recovered"] - g["paired_baseline"]) / n if n else None
    for label, gained in (("gained", True), ("lost", False)):
        ids = [r["trial_id"] for r, b in pairs if r["recovered"] == gained and b["recovered"] != gained]
        g[label], g[label + "_ids"] = len(ids), " ".join(ids)


def _c3(g, rows, controls):
    _averages(g, rows, ("edge_yaw_deg", "edge_vx_mps", "edge_vy_mps", "edge_speed_mps",
                        "edge_lateral_m", "max_abs_lateral_m"))
    feet = Counter(r.get("edge_support") for r in rows)
    g.update({"support_" + side: feet[side] for side in ("left", "right", "both", "none")})
    if g["variant"] == "short_chain":
        for key, field in (("top_load", "top_load_steps"), ("forward_pass", "forward_pass"),
                           ("valid_exit", "valid_exit")):
            g[key] = _count(rows, field)
            g[key + "_rate"] = _rate(g[key], len(rows))
        _averages(g, rows, ("top_load_steps", "max_top_load_steps"))
        matched = [(r, controls[r["prefix_id"]]) for r in rows if r["prefix_id"] in controls]
        g.update(stop_pairs=len(matched), stop_success=sum(bool(b["success"]) for _, b in matched),
                 chain_success=sum(bool(r["success"]) for r, _ in matched),
                 chain_only=sum(bool(r["success"] and not b["success"]) for r, b in matched),
                 stop_only=sum(bool(b["success"] and not r["success"]) for r, b in matched))


def summarize(rows):
    """One row per condition, plus a joint C1 row. The shared 3×3 point enters both size curves."""
    baseline = {(r["direction"], r["prefix_id"]): r for r in rows if r["variant"] == "baseline"}
    controls = {r["prefix_id"]: r for r in rows if r["variant"] == "length" and r["direction"] == "UP"}
    batches, forks = defaultdict(list), []
    for r in rows:
        if r["suite"] == "c1":
            forks.append(r)
        else:
            batches[tuple(r[k] for k in KEYS)].append(r)
    groups = list(_c1(forks)) if forks else []
    for batch in batches.values():
        g = _base(batch[0], batch)
        if g["suite"] == "c2":
            _c2(g, batch, baseline)
        elif g["suite"] == "c3":
            _c3(g, batch, controls)
        else:
            g["reached_exit"] = _count(batch, "reached_exit")
            g["exit_given_up"] = _rate(g["reached_exit"], g["up_recovered"])
        groups.append(g)
        if g["variant"] == "length" and g["length"] == g["width"] == 3.:
            groups.append(dict(g, variant="width"))
    for g in groups:
        if g["variant"] in ("angle", "length", "width"):
            controls = [b for b in groups if b["variant"] == g["variant"] and b["direction"] == g["direction"]
                        and b["h_up"] == g["h_up"] and b["angle_deg"] == 0 and b["length"] == b["width"] == 3.]
            if controls:
                b = controls[0]
                g.update(control_success=b["success"], control_n=b["n"],
                         delta_pp=100 * (g["success_rate"] - b["success_rate"]))
    return groups


def _fmt(k, n):
    return f"{k}/{n} ({k/n:.1%})" if n and k is not None else "N/A"


def _num(v):
    return f"{v:.2f}" if v is not None else "N/A"


def _label(g):
    if g["variant"] == "angle":
        return f'{g["direction"]} {g["h_up"]:.3f} m {g["angle_deg"]:+g}°'
    return f'{g["direction"]} {g["length"]:g}×{g["width"]:g} m'


def _c1_report(lines, groups):
    joint, *branches = groups
    r = joint["recovered"]
    weak = min(g["success"] for g in branches)
    names = "、".join(NAMES[g["variant"]] for g in branches if g["success"] == weak)
    lines += ["## C1 · 同一登顶状态改令", "",
              "以首次恢复为零时刻。各支通过率以 R 为分母，分别要求末段支撑和速度响应、有效运动、全程无跌倒和意外离台。"
              "转角精度单独统计。位移和余量为各试次测量值的均值，单位 m。"]
    _table(lines, ["分支", "响应", "净位移", "前移", "制动峰值", "横摆峰值", "竖直峰值", "最近边余量",
                   "净转角 °", "绝对误差 °", "误差 ≤20°"],
           ([NAMES[g["variant"]], _fmt(g["success"], r),
             *(_num(g[k]) for k in ("displacement_m", "forward_m", "braking_distance_m", "max_lateral_m",
                                    "max_vertical_m", "min_margin_m", "heading_change_deg", "turn_error_deg")),
             _fmt(g.get("turn_within_20"), r)] for g in branches))
    if not r:
        result = "没有可分叉状态。"
    elif all(g["success"] == weak for g in branches):
        result = f"四支并列 {_fmt(weak, r)}。"
    else:
        result = f"最低响应为{names} {_fmt(weak, r)}。"
    return (f'登顶 R/N {_fmt(r, joint["n"])}，四支通过 K/R {_fmt(joint["success"], r)}，'
            f'K/N {_fmt(joint["success"], joint["n"])}。{result}')


def _c2_report(lines, groups, min_pairs):
    active = [g for g in groups if g["variant"] in INTERVENTIONS]
    early = [g for g in groups if g["variant"] == "early_stop"]
    lines += ["## C2 · 撤令和动作承诺", "", "先列持续前进对照，若有圆弧复核则另列。两者均以全部起点计。"]
    _table(lines, ["方向", "条件", "触发", "实际转向", "物理恢复", "完整跟令"],
           ([g["direction"], NAMES[g["variant"]], _fmt(g["triggered"], g["n"]), _fmt(g["arc_switches"], g["n"]),
             _fmt(g["recovered"], g["n"]), _fmt(g["success"], g["n"])]
            for g in groups if g["effective"] is None))
    lines.append("N 为计划数，I 为事件下一拍实际生效的干预数。触发包含同拍过晚，未触发栏另排除改令前失败。"
                 "提前撤令只考察停车，表中最后两列为提前撤令时各试次最小余量及最大制动位移的均值。")
    _table(lines, ["方向", "指令", "N", "触发", "改令前失败", "未触发", "过晚", "I", "恢复/N", "恢复/I",
                   "成功/N", "成功/I", "成功/恢复", "余量 m", "制动 m"],
           ([g["direction"], NAMES[g["variant"]], *(str(g[k]) for k in
              ("n", "triggered", "pre_failure", "untriggered", "too_late", "effective")),
             *(_fmt(g[event], g[base]) for event in ("recovered", "success") for base in ("n", "effective")),
             _fmt(g["success"], g["recovered"]), _num(g.get("min_margin_m")), _num(g.get("braking_distance_m"))]
            for g in early + active))
    lines.append("配对对照仅取实际干预的相同起点。增减指物理恢复，列出对应改令试次。")
    _table(lines, ["方向", "指令", "持续前进", "改令恢复", "差值 pp", "新增", "丢失", "复核"],
           ([g["direction"], NAMES[g["variant"]], _fmt(g["paired_baseline"], g["effective"]),
             _fmt(g["recovered"], g["effective"]), _num(g["paired_delta_pp"]),
             g["gained_ids"] or "—", g["lost_ids"] or "—", "先查触发覆盖" if g["effective"] < min_pairs else "—"]
            for g in active))
    summary = []
    for e in early:
        choices = [g for g in active if g["direction"] == e["direction"] and g["effective"]]
        text = f'{e["direction"]} 提前停 {_fmt(e["success"], e["n"])}'
        if choices:
            g = min(choices, key=lambda b: b["effective_success_rate"])
            low = [b for b in choices if b["effective_success_rate"] == g["effective_success_rate"]]
            label = "、".join(NAMES[b["variant"]] for b in low)
            label = f'{label}并列，取{NAMES[g["variant"]]}为例' if len(low) > 1 else f'{label}跟令率最低'
            text += (f'，动作中{label}，恢复 {_fmt(g["recovered"], g["effective"])}，'
                     f'恢复后跟令 {_fmt(g["success"], g["recovered"])}')
        else:
            text += "，无有效动作中干预"
        summary.append(text + "。")
    return "".join(summary)


def _c3_report(lines, groups):
    angles = [g for g in groups if g["variant"] == "angle"]
    sizes = [g for g in groups if g["variant"] in ("length", "width")]
    chains = [g for g in groups if g["variant"] == "short_chain"]
    lines += ["## C3 · 角度与尺寸", "",
              "差值以同高 0° 或同方向 3×3 m 为基准，单位为百分点。固定角度组按指定射线起步。"
              "台沿偏航、世界系速度和支撑脚只统计到达入口或出口带的样本。"]
    _table(lines, ["角度组", "恢复", "停车或跟令/恢复", "完整", "差值", "到沿数", "实际偏航 °",
                   "速度 m/s", "左/右/双/无"],
           ([_label(g), _fmt(g["recovered"], g["n"]), _fmt(g["success"], g["recovered"]),
             _fmt(g["success"], g["n"]), _num(g.get("delta_pp")), str(g["edge_yaw_deg_n"]),
             _num(g["edge_yaw_deg"]), _num(g["edge_speed_mps"]),
             "/".join(str(g["support_" + k]) for k in ("left", "right", "both", "none"))] for g in angles))
    lines.append("长度与宽度表共用同一批 3×3 m 方台对照，表中仅展示一次。UP 要求登顶后停车，DOWN 要求落地后跟令。")
    _table(lines, ["尺寸组", "恢复", "停车或跟令/恢复", "完整", "差值", "最大侧偏 m", "错边", "跌倒"],
           ([_label(g), _fmt(g["recovered"], g["n"]), _fmt(g["success"], g["recovered"]),
             _fmt(g["success"], g["n"]), _num(g.get("delta_pp")), _num(g["max_abs_lateral_m"]),
             _fmt(g["wrong_edge"], g["n"]), _fmt(g["fallen"], g["n"])]
            for g in sizes if not (g["variant"] == "width" and g["width"] == 3.)))
    lines += ["### 短台连续通过", "", "标准 UP 恢复仅作诊断。停车与连续通过按相同起点配对。"]
    _table(lines, ["长 m", "足承重", "平均承重拍", "标准 UP 恢复", "前行", "有效离台", "下层恢复", "跟令/恢复",
                   "完整", "配对停车", "仅连续通过", "仅停车"],
           ([f'{g["length"]:g}', _fmt(g["top_load"], g["n"]), _num(g["top_load_steps"]),
             *(_fmt(g[k], g["n"]) for k in ("up_recovered", "forward_pass", "valid_exit", "down_recovered")),
             _fmt(g["success"], g["down_recovered"]), _fmt(g["success"], g["n"]),
             *(_fmt(g[k], g["stop_pairs"]) for k in ("stop_success", "chain_only", "stop_only"))] for g in chains))
    summary = []
    for name, batch in (("±15°", [g for g in angles if abs(g["angle_deg"]) == 15]), ("尺寸", sizes)):
        if batch:
            g = min(batch, key=lambda b: b.get("delta_pp", 0))
            if g.get("delta_pp", 0) < 0:
                summary.append(f'{name}降幅最大的是 {_label(g)}，完整 {_fmt(g["success"], g["n"])}'
                               f'（{_num(g["delta_pp"])} pp），恢复 {_fmt(g["recovered"], g["n"])}。')
            else:
                summary.append(f'{name}各组均未低于对照，最低完整率为 {_fmt(min(b["success"] for b in batch), g["n"])}。')
    if chains:
        g = min(chains, key=lambda b: b["success_rate"])
        summary.append(f'短台最低为 {g["length"]:g} m，足承重、前行、离台、落地恢复、继续行走依次为 ' +
                       " → ".join(f'{g[k]}/{g["n"]}' for k in
                                  ("top_load", "forward_pass", "valid_exit", "down_recovered", "success")) + "。")
    return "".join(summary)


def _regression(lines, e6, e7, heading):
    if e6:
        lines.append("## E6 · 6 m 方台指定出口，使用航点纠偏")
        _table(lines, ["出口", "完整", "错误出口"],
               ([g["exit_edge"], _fmt(g["success"], g["n"]), _fmt(g["wrong_edge"], g["n"])] for g in e6))
    if e7:
        lines += ["## E7 · 6×3 m 无纠偏，固定 H0 下台", "",
                  "常规组为 0.50、H0、0.60 m。0.45、0.70 m 上台超出训练高度，只作压力测试。"]
        _table(lines, ["上台 m", "上台恢复", "指定出口/上台恢复", "下台恢复", "完整", "错边"],
               ([("H0" if g["h_up"] == H0 else f'{g["h_up"]:.2f}') +
                 (" 压力" if g["h_up"] in (.45, .70) else ""), _fmt(g["up_recovered"], g["n"]),
                 _fmt(g["reached_exit"], g["up_recovered"]), _fmt(g["down_recovered"], g["n"]),
                 _fmt(g["success"], g["n"]), _fmt(g["wrong_edge"], g["n"])] for g in e7))
    if heading:
        lines += ["## 平地航向回归", "", "[原始航向报告](heading/summary.md)，偏航为连续解包后的净转角，横移按实际前进距离插值。"]
        _table(lines, ["场景", "速度 m/s", "5 s °", "10 s °", "20 s °", "5 m 横移 m", "10 m 横移 m", "跌倒"],
               ([r["case"], str(r["speed_mps"]), *(_num(r.get(k)) for k in
                  ("heading_drift_5s_deg", "heading_drift_10s_deg", "heading_drift_20s_deg",
                   "lateral_deviation_5m", "lateral_deviation_10m")), "是" if r["fallen"] else "否"] for r in heading))


def _decision(rows, groups, limits, regular):
    """Recommend one verification target. Never infer a training benefit from isolated misses."""
    candidates, sparse = [], []
    minimum = limits["min_pairs"]

    def flag(text, examples, instruction):
        ids = "、".join(r["trial_id"] for r in examples[:3])
        candidates.append(f"{text}。优先复核 {ids}。若复现，只调整{instruction}。")

    def low_coverage(label, sample):
        ids = "、".join(r["trial_id"] for r in sample[:3])
        sparse.append(f"{label}，有效样本少于 {minimum}。" + (f"复核 {ids}。" if ids else ""))

    if regular and _count(regular, "success") < limits["e7"] * len(regular):
        misses = [r for r in regular if not r["success"]]
        if len(regular) >= minimum and len(misses) > 2:
            flag(f'E7 常规组完整 {_fmt(len(regular)-len(misses), len(regular))}', misses, "连续翻越失败段的初态分布")
    for g in groups:
        suite, mode, n = g["suite"], g["variant"], g["n"]
        subset = [r for r in rows if r["suite"] == suite and r["condition"] == g["condition"]]
        if suite == "c1" and mode == "all":
            den = g["recovered"]
            if den < minimum:
                low_coverage(f"C1 登顶 {_fmt(den, n)}",
                             [r for r in rows if r["suite"] == "c1" and r["variant"] == "forward" and not r["triggered"]])
            elif g["response_rate"] < limits["c1"] and den - g["success"] > 2:
                failed = {r["prefix_id"]: r for r in rows if r["suite"] == "c1" and r["triggered"] and not r["success"]}
                flag(f'C1 四支通过 {_fmt(g["success"], den)}', list(failed.values()), "登顶后恢复状态与指令分布")
        elif suite == "c2" and g["effective"] is not None:
            den = g["effective"]
            label = f'{g["direction"]} {NAMES[mode]}'
            if den < minimum:
                low_coverage(f'{label} 干预 {_fmt(den, n)}', [r for r in subset if not r["intervened"]])
            elif mode == "early_stop":
                if g["success_rate"] < limits["early_stop"] and n - g["success"] > 2:
                    flag(f'{label} 成功 {_fmt(g["success"], n)}', [r for r in subset if not r["success"]], "边缘前撤令距离分布")
            elif g["paired_delta_pp"] < -100 * limits["paired_drop"] and g["lost"] - g["gained"] > 2:
                flag(f'{label} 恢复 {_fmt(g["recovered"], den)}，对照 {_fmt(g["paired_baseline"], den)}',
                     [r for r in subset if r["trial_id"] in g["lost_ids"].split()], "CORE 改令时机与指令采样")
            elif g["recovered"] >= minimum and g["recovered"] - g["success"] > 2:
                flag(f'{label} 恢复后跟令 {_fmt(g["success"], g["recovered"])}',
                     [r for r in subset if r["intervened"] and r["recovered"] and not r["success"]], "恢复后的指令分布")
        elif suite == "c3" and n >= minimum and g.get("delta_pp", 0) < -100 * limits["paired_drop"]:
            angle = mode == "angle" and abs(g["angle_deg"]) == 15
            regular_size = mode in ("length", "width") and g[mode] >= 2.
            if (angle or regular_size) and g["control_success"] - g["success"] > 2:
                flag(f'{_label(g)} 完整 {_fmt(g["success"], n)}，对照 {_fmt(g["control_success"], g["control_n"])}',
                     [r for r in subset if not r["success"]], "入口状态采样" if angle else "平台长宽课程")
    if candidates:
        return "暂缓训练，换种子复核。" + candidates[0]
    if sparse:
        return f"暂缓训练，先查前缀失败和触发覆盖。{sparse[0]}"
    if not regular or not {"c1", "c2", "c3"} <= {g["suite"] for g in groups}:
        return "仅覆盖部分条件，先补齐主实验和回归评测。"
    return f'常规 E7 完整 {_fmt(_count(regular, "success"), len(regular))}。本轮未发现足以启动 C 短训的重复损失，建议保留 B 权重。'


def write_report(directory, rows, heading_rows, config):
    groups = summarize(rows)
    by_suite = defaultdict(list)
    for g in groups:
        by_suite[g["suite"]].append(g)
    limits = {**DEFAULT_THRESHOLDS, **config.get("thresholds", {})}
    e7 = [r for r in rows if r["suite"] == "e7"]
    regular = [r for r in e7 if r["h_up"] in (.50, H0, .60)]
    lines, conclusions = [], []
    if by_suite["c1"]:
        lines += [f'C1 评测高度 {by_suite["c1"][0]["h_up"]:.6f} m。', ""]
        conclusions.append("**四支响应** " + _c1_report(lines, by_suite["c1"]))
    if by_suite["c2"]:
        conclusions.append("**动作承诺** " + _c2_report(lines, by_suite["c2"], limits["min_pairs"]))
    if by_suite["c3"]:
        conclusions.append("**角度与尺寸** " + _c3_report(lines, by_suite["c3"]))
    conclusions.append("**建议** " + _decision(rows, groups, limits, regular))
    _regression(lines, by_suite["e6"], by_suite["e7"], heading_rows)
    if e7:
        high = [r for r in e7 if r["h_up"] == .65]
        conclusions.append(f'**E7** 常规组完整 {_fmt(_count(regular, "success"), len(regular))}，'
                           f'常规组出口/登顶 {_fmt(_count(regular, "reached_exit"), _count(regular, "up_recovered"))}，'
                           f'全组出口/登顶 {_fmt(_count(e7, "reached_exit"), _count(e7, "up_recovered"))}，'
                           f'0.65 m 登顶 {_fmt(_count(high, "up_recovered"), len(high))}。')
        pairs = [r for r in e7 if r.get("a1_success") is not None]
        if pairs:
            common = [r for r in pairs if r["up_recovered"] and r["a1_up_recovered"]]
            conclusions.append(f'**A.1 → B 同初态** 完整 {_fmt(_count(pairs, "a1_success"), len(pairs))} → '
                               f'{_fmt(_count(pairs, "success"), len(pairs))}，共同登顶后的出口率 '
                               f'{_fmt(_count(common, "a1_reached_exit"), len(common))} → '
                               f'{_fmt(_count(common, "reached_exit"), len(common))}。')
    title = ["# Climb58 · V3.3-C.1 改令与泛化评测", "", *[f"- {text}" for text in conclusions], "",
             f'模型 `{config["checkpoint"]}`，SHA-256 `{config["sha256"]}`。',
             f'共 {len(rows)} 条地形试次，其中复用 {config.get("reused_trials", 0)} 条，'
             f'另有 {len(heading_rows)} 个航向工况。N/A 表示无有效分母或不适用。', "",
             f'筛查线为 E7 常规 {limits["e7"]:.0%}、C1 四支 {limits["c1"]:.0%}、提前停 {limits["early_stop"]:.0%}。'
             f'配对下降超过 {100*limits["paired_drop"]:g} 个百分点需复核，1–2 例变化不足以启动训练。'
             f'有效配对不足 {limits["min_pairs"]} 时先查触发覆盖及前缀失败。', ""]
    for stem, name in (("c1", "四支响应"), ("c2", "动作承诺"), ("c3_angles", "高度与角度"),
                       ("c3_sizes", "平台尺寸"), ("regression", "能力回归")):
        if (directory / "figures" / f"{stem}.png").is_file():
            lines += [f"![{name}](figures/{stem}.png)", ""]
    (directory / "summary.md").write_text("\n".join(title + lines) + "\n", encoding="utf-8")
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = dict.fromkeys(k for g in groups for k in g)
        writer = csv.DictWriter(handle, fieldnames=list(fields) or ["suite", "variant", "n"])
        writer.writeheader()
        writer.writerows(groups)
