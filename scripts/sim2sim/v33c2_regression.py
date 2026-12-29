"""Paired B and C.2 regressions. Keep common event cohorts separate from all scheduled starts."""

from collections import defaultdict
from statistics import fmean

from .generalization_plan import H0
from .selection_report import GROUPS, HEIGHTS, _table
from .v33c_report import BRANCHES, INTERVENTIONS, NAMES, _c1, _fmt, _label


def _pairs(rows, key):
    """Align by trial identity, independent of parallel worker completion order."""
    def index(items):
        result = {key(r): r for r in items}
        if len(result) != len(items):
            raise ValueError("Duplicate regression trial")
        return result

    b, c = (index(rows.get(label, [])) for label in ("B", "C2"))
    if b.keys() != c.keys():
        raise ValueError("B and C.2 regression trials differ")
    return [(b[k], c[k]) for k in b]


def _both(pairs, field):
    return [(b, c) for b, c in pairs if b[field] and c[field]]


def _group(pairs, *fields):
    groups = defaultdict(list)
    for b, c in pairs:
        groups[tuple(b[k] for k in fields)].append((b, c))
    return groups


def _height(value):
    return "H₀" if value == H0 else f"{value:.2f}"


def regression(rows, headings):
    """Return long-format aggregate metrics and Markdown for the full paired report."""
    metrics = []
    lines = ["## 原有能力回归", "",
             "表中按 B → C.2 排列。比例差为 C.2 减 B，单位为百分点。N/A 表示没有共同有效样本。"]
    terrain = {k: [r for r in v if r["suite"] != "sizes"] for k, v in rows.items()}
    pairs = _pairs(terrain, lambda r: r["trial_id"])
    suites = _group(pairs, "suite")
    for b, c in pairs:
        if any(b.get(k) != c.get(k) for k in ("suite", "variant", "direction", "prefix_id", "command_plan",
                                                "start_x", "start_y", "start_yaw_deg", "length", "width",
                                                "h_up", "h_down", "exit_edge")):
            raise ValueError(f"Mismatched regression case {b['trial_id']}")

    def compare(suite, condition, metric, pairs, field, focus=None, unit="rate"):
        values = [(b[field], c[field]) for b, c in pairs
                  if b.get(field) is not None and c.get(field) is not None]
        n = len(values)
        x, y = (map(fmean, zip(*values)) if n else (None, None))
        delta = y - x if n else None
        row = dict(suite=suite, condition=condition, metric=metric, unit=unit,
                   B_n=n, C2_n=n, B=x, C2=y, delta=delta)
        if suite == "heading":
            row["distinct_cases"] = len({(b["case"], b["speed_mps"]) for b, c in pairs
                                         if b.get(field) is not None and c.get(field) is not None})
        if focus:
            row["focus"] = focus
        metrics.append(row)
        if not n:
            return "N/A"
        if unit == "rate":
            return f"{_fmt(round(x*n), n)} → {_fmt(round(y*n), n)}，{delta*100:+.1f}"
        return f"{x:.3f} → {y:.3f}（n={n}）"

    if c1 := suites["c1",]:
        # Use the original prefix integrity checks before collapsing the four branches.
        for model in (0, 1):
            next(_c1([pair[model] for pair in c1]))
        forks = _group(c1, "prefix_id")
        joint = []
        for block in forks.values():
            joint.append(tuple(dict(recovered=all(pair[i]["recovered"] for pair in block),
                                    success=all(pair[i]["success"] for pair in block)) for i in (0, 1)))
        common = _both(joint, "recovered")
        valid = _both(c1, "recovered")
        turns = [(b, c) for b, c in valid if b["variant"] in ("left", "right")]
        lines += ["", "### C1 · 登顶后指令分支", "",
                  "每个模型从自己的同一登顶状态分出四支。跨模型按原始起点配对，转向响应合计按左右两支计数。"]
        table = [
            ["全部起点登顶", compare("c1", "all", "recovery_rate", joint, "recovered")],
            ["全部起点四支通过", compare("c1", "all", "success_rate", joint, "success")],
            ["共同登顶后四支通过", compare("c1", "common", "joint_rate", common, "success", "c1_joint")],
            ["共同登顶后转向响应", compare("c1", "turn", "response_rate", turns, "success", "c1_turn")],
        ]
        branches = _group(valid, "variant")
        for name in BRANCHES:
            table.append([NAMES[name], compare("c1", name, "response_rate", branches[name,], "success")])
        _table(lines, ["试次", "通过率"], table)

    if c2 := suites["c2",]:
        lines += ["### C2 · 提前撤令与动作承诺", "",
                  "提前撤令按全部计划起点计。执行中停车、左转和右转只在两边均已实际改令的起点比较恢复，"
                  "恢复后响应再限定为双方均恢复。持续前进与圆弧复核另计，不混入动作承诺。"]
        early = [(b, c) for b, c in c2 if b["variant"] == "early_stop"]
        active = [(b, c) for b, c in c2 if b["variant"] in INTERVENTIONS]
        issued = _both(active, "intervened")
        lines += ["", "提前撤令成功 " + compare("c2", "early_stop", "success_rate", early, "success", "c2_early") +
                  "。执行中改令恢复 " + compare("c2", "core", "recovery_rate", issued, "recovered", "c2_commit") +
                  "。恢复后跟令 " + compare("c2", "core", "follow_rate", _both(issued, "recovered"),
                                           "success", "c2_follow") + "。"]
        table = []
        for (direction, variant), batch in _group(c2, "direction", "variant").items():
            label = direction + " " + NAMES[variant]
            effect = _both(batch, "intervened") if variant in INTERVENTIONS else batch
            table.append([
                label, compare("c2", label, "success_rate", batch, "success"),
                "—" if variant == "early_stop" else compare("c2", label, "recovery_rate", effect, "recovered"),
                compare("c2", label, "follow_rate", _both(effect, "recovered"), "success")
                if variant in INTERVENTIONS else "—",
            ])
        _table(lines, ["方向与指令", "成功 / 全部", "恢复", "跟令 / 共同恢复"], table)

    if c3 := suites["c3",]:
        lines += ["### C3 · 接近角度、平台尺寸与短台连续通过", ""]
        angles = [(b, c) for b, c in c3 if b["variant"] == "angle"]
        lines += ["高度与接近角度组合完整率 " +
                  compare("c3", "angle", "success_rate", angles, "success", "c3_angle") + "。"]
        table = []
        for batch in _group(c3, "variant", "direction", "h_up", "angle_deg", "length", "width").values():
            label = _label(batch[0][0])
            table.append([label, compare("c3", label, "recovery_rate", batch, "recovered"),
                          compare("c3", label, "success_rate", batch, "success")])
        _table(lines, ["工况", "恢复率", "完整率"], table)

    for suite, title, focus in (("e6", "E6 · 航点引导的各出口", "e6"), ("e7", "E7 · 固定前进的高度组合", "e7")):
        trials = suites[suite,]
        if not trials:
            continue
        lines += ["### " + title, "", "全部工况完整率 " +
                  compare(suite, "all", "success_rate", trials, "success", focus) + "。"]
        if suite == "e6":
            batches = [(edge, batch) for (edge,), batch in _group(trials, "exit_edge").items()]
        else:
            grid = _group(trials, "h_up", "h_down")
            c1_set = [(b, c) for b, c in trials if b["h_up"] in HEIGHTS and b["h_down"] == H0]
            regular = [(b, c) for b, c in c1_set if b["h_up"] in GROUPS["regular"]]
            lines += ["原 C.1 六种上台高度、固定 H₀ 下台的完整率 " +
                      compare("e7", "C1", "success_rate", c1_set, "success", "e7_c1") +
                      "。其中 0.50、H₀、0.60 m 常规组 " +
                      compare("e7", "regular", "success_rate", regular, "success", "e7_regular") + "。"]
            batches = [(_height(u) + " → " + _height(d), batch) for (u, d), batch in sorted(grid.items())]
        table = []
        for label, batch in batches:
            first = batch[0][0]
            key = "e7_065_up" if suite == "e7" and first["h_up"] == .65 and first["h_down"] == H0 else None
            table.append([label, compare(suite, label, "up_recovery_rate", batch, "up_recovered", key),
                          compare(suite, label, "exit_given_up", _both(batch, "up_recovered"), "reached_exit"),
                          compare(suite, label, "success_rate", batch, "success"),
                          compare(suite, label, "wrong_edge_rate", batch, "wrong_edge")])
        _table(lines, ["出口" if suite == "e6" else "上台 → 下台 m", "登顶", "指定出口 / 共同登顶",
                       "完整", "错误出口"], table)

    if heading := _pairs(headings, lambda r: (r["case"], r["speed_mps"], r.get("repetition", 1))):
        lines += ["### 平地航向稳定性", "",
                  "同转向程序、同直行速度配对。航向与横向偏移均取绝对值，仅比较双方都达到的时间或距离。"
                  "跌倒率按全部试次计。n 为有效配对数，确定性重复不增加独立起点数量。"]
        table = []
        fields = (("abs_heading_drift_5s_deg", "deg"), ("abs_heading_drift_10s_deg", "deg"),
                  ("abs_heading_drift_20s_deg", "deg"), ("abs_lateral_deviation_5m", "m"),
                  ("abs_lateral_deviation_10m", "m"), ("vx_mae_mps", "m/s"), ("fallen", "rate"))
        focus = {"abs_heading_drift_10s_deg": "heading_10s", "fallen": "heading_fall"}
        labels = {"straight": "直行", "left_then_straight": "左转后直行", "right_then_straight": "右转后直行"}
        groups = [(labels.get(name, name), batch) for (name,), batch in _group(heading, "case").items()]
        for label, batch in [("全部", heading), *groups]:
            table.append([label, *(compare("heading", label, key, batch, key,
                                           focus.get(key) if label == "全部" else None, unit)
                                   for key, unit in fields)])
        _table(lines, ["工况", "5 s °", "10 s °", "20 s °", "5 m 横移 m", "10 m 横移 m", "速度 MAE m/s", "跌倒"],
               table)
    return metrics, lines
