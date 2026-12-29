"""Full V3.3-C.2 comparison. Keep unconditional outcomes and common-stop measurements separate."""

from collections import Counter, defaultdict
from statistics import fmean
import math

from .eval_v33c import _csv
from .generalization_plan import H0
from .selection_report import HEIGHTS, _table
from .v33c_report import _fmt, _num, summarize
from .v33c2_regression import regression
from .v33c2_sizes import paired_tables

MODELS = ("B", "C2")
TASKS = ("UP", "DOWN", "CHAIN")
GROUPS = {"grid": "训练节点", "interpolation": "单轴插值", "held_out": "双轴未见组合", "extrapolation": "范围外"}
PHASES = {"edge_yaw_deg": "入口 °", "recovery_yaw_deg": "恢复 °", "stop_yaw_deg": "停后 °"}
STOP = {"stop_signed_yaw_deg": "净转角 °", "stop_abs_yaw_deg": "绝对转角 °", "stop_displacement_m": "净位移 cm",
        "stop_lateral_m": "横移 cm", "stop_abs_lateral_m": "绝对横移 cm", "right_turn": "向右次数"}
FOCUS = {"c1_joint": "登顶四支", "c1_turn": "左右转响应", "c2_early": "提前撤令", "c2_commit": "改令恢复",
         "c2_follow": "恢复后响应", "c3_angle": "角度泛化", "e6": "E6", "e7": "E7 全矩阵",
         "e7_c1": "原 C.1 高度组", "e7_regular": "E7 常规组", "e7_065_up": "0.65 m 登顶"}
FAILURES = {"fall": "跌倒", "wrong_edge": "走错边缘", "unexpected_exit": "意外离台", "post_support": "恢复后支撑不足",
            "timeout_up": "上台超时", "timeout_down": "下台超时", "timeout_approach": "接近超时",
            "timeout_exit_approach": "接近出口超时", "uncontrolled_exit": "未受控越边", "no_top_load": "台面无足部承重",
            "excess_flight": "腾空过久", "crossed_after_cancel": "撤令后越边", "started_after_cancel": "撤令后启动",
            "too_late": "改令过晚", "untriggered": "未触发", "response_stop": "停车响应不足",
            "response_walk": "行走响应不足", "missed_platform_motion": "缺少台面运动"}


def _angle(values):
    rad = list(map(math.radians, values))
    return math.degrees(math.atan2(sum(map(math.sin, rad)), sum(map(math.cos, rad))))


def _measure(pairs, field, *, absolute=False, common=True):
    """The entry and recovery headings survive a later fall. Stop endpoints require a full interval."""
    cols = []
    for model in MODELS:
        other = "C2" if model == "B" else "B"
        values = [p[model+"_"+field] for p in pairs if p[model+"_"+field] is not None
                  and (not common or p[other+"_"+field] is not None)]
        if absolute:
            values = list(map(abs, values))
        avg = _angle if field in PHASES else fmean
        cols.append((len(values), avg(values) if values else None))
    return cols


def stop_stats(pairs):
    """Only compare the same starts. Right is negative, +Y points to the left."""
    common = [p for p in pairs if p["B_recovery"] and p["C2_recovery"]]
    full = [p for p in common if all(p[m+"_"+k] is not None for m in MODELS
                                    for k in ("stop_yaw_deg", "stop_signed_yaw_deg", "stop_lateral_m",
                                              "stop_displacement_m"))]
    out = dict(common_n=len(common), full_n=len(full))
    for name in (*PHASES, *STOP):
        if name == "right_turn":
            out[name] = [(len(full), fmean(p[m+"_stop_signed_yaw_deg"] < 0 for p in full) if full else None)
                         for m in MODELS]
        else:
            key = name.replace("abs_yaw", "signed_yaw").replace("abs_lateral", "lateral")
            group = common if name in ("edge_yaw_deg", "recovery_yaw_deg") else full
            out[name] = _measure(group, key, absolute=key != name)
    return out


def _measurement(values, scale=1., *, counts=False):
    if counts:
        return " → ".join(f"{round(x*n)}/{n}" if n else "N/A" for n, x in values)
    return " → ".join(_num(x*scale) if x is not None else "N/A" for _, x in values)


def _diff(values):
    (_, b), (_, c) = values
    return c - b if b is not None and c is not None else None


def _metric(condition, name, values, unit, **meta):
    (bn, b), (cn, c) = values
    delta = _diff(values)
    if name in PHASES and delta is not None:
        delta = (delta + 180) % 360 - 180
    return dict(suite="sizes", condition=condition, metric=name, unit=unit, B_n=bn, C2_n=cn,
                B=b, C2=c, delta=delta, **meta)


def _rates(pairs, field="success"):
    return _measure(pairs, field, common=False)


def _rate_text(values, short=False):
    delta = _diff(values)
    if delta is None:
        return "N/A"
    text = " → ".join(f"{x:.1%}" if short else _fmt(round(n*x), n) for n, x in values)
    return f"{text}（{100*delta:+.1f} pp）"


def _size_tables(plan, rows, metrics):
    size_plan = [c for c in plan if c["suite"] == "sizes"]
    pairs, cells = paired_tables(size_plan, rows)
    by_size = defaultdict(lambda: defaultdict(list))
    cohorts = defaultdict(lambda: defaultdict(list))
    for p, case in zip(pairs, size_plan, strict=True):
        length, width = p["length"], p["width"]
        p["size_axis"] = case["size_axis"]
        direction = p["direction"]
        by_size[length, width][direction].append(p)
        cohorts[p["size_group"]][direction].append(p)
        if length <= 1.:
            cohorts["short"][direction].append(p)
        if width <= 1.2:
            cohorts["narrow"][direction].append(p)
    from instinct_rl.composable_parkour.mirror_terrain import box_geometry
    original = box_geometry()[0]
    cohorts["original"] = by_size[original]
    names = {"short": "短台 L ≤ 1 m", "narrow": "窄台 W ≤ 1.2 m", "original": "原始 L₀ × W₀", **GROUPS}
    order = sorted(by_size, key=lambda t: (t[1] != 3., t[0] != 3., -t[0], -t[1]))
    lines = ["## 尺寸泛化", "", "完整率按全部计划起点统计，顺序为 B → C.2，pp 为百分点。"
             "短台、窄台与原始尺寸有交集。训练节点按课程可采范围划分，未见双轴组合均为区间内插值。"
             "3 × 1 m 的宽度低于 W₀，单列为外推。"]
    scores = {}
    for name, title in names.items():
        scores[name] = {}
        for task in TASKS:
            subset = cohorts[name][task]
            scores[name][task] = _rates(subset)
            for key in ("success", "recovery"):
                metrics.append(_metric(name, key+"_rate", _rates(subset, key), "rate", direction=task))
    _table(lines, ["分组", *TASKS], ([title, *(_rate_text(scores[n][d]) for d in TASKS)]
                                      for n, title in names.items()))
    detail, braking = [], []
    stops = {}
    for dims in order:
        length, width = dims
        batch = by_size[dims]
        title = f"{length:.5g} × {width:.5g}"
        kind = batch["UP"][0]["size_group"]
        meta = dict(length=length, width=width, size_group=kind, size_axis=batch["UP"][0]["size_axis"])
        for task in TASKS:
            group = batch[task]
            for key in ("success", "recovery", "wrong_edge", "fall", "unexpected_exit"):
                if key == "unexpected_exit" and task != "UP":
                    continue
                metrics.append(_metric(title, key+"_rate", _rates(group, key), "rate", direction=task, **meta))
        detail.append([title, GROUPS[kind], _rate_text(_rates(batch["UP"], "recovery"), True),
                       *(_rate_text(_rates(batch[d]), True) for d in TASKS)])
        stop = stops[dims] = stop_stats(batch["UP"])
        values = [title, f"{stop['common_n']} / {stop['full_n']}"]
        for key in (*PHASES, *STOP):
            unit = "m" if key.endswith("_m") else "rate" if key == "right_turn" else "deg"
            metrics.append(_metric(title, key, stop[key], unit, direction="UP", cohort="paired", **meta))
            values.append(_measurement(stop[key], 100. if unit == "m" else 1., counts=unit == "rate"))
        braking.append(values)
    _table(lines, ["长 × 宽 m", "类别", "UP 恢复", "UP 停车完整", "DOWN 完整", "持续通过"], detail)
    lines += ["### UP 入口、登顶与停车", "",
              "航向相对平台 +X，左转和沿 +Y 横移为正。入口和恢复航向取共同恢复起点的圆均值。"
              "两边都完成 1.2 s 才计停车末态，净转角按逐拍解包累加。提前离台与跌倒仍保留在全样本成绩中。"
              "绝对转角为各次净转角取绝对值后的均值。"]
    _table(lines, ["长 × 宽 m", "共同恢复 / 完整窗", *PHASES.values(), *STOP.values()], braking)
    return pairs, cells, scores, stops, lines


def _failures(rows):
    # Do not let adaptive arc repetitions or repeated flat starts dominate the primary causes.
    counts = {}
    for label, trials in rows.items():
        counts[label] = Counter(r["failure"] for r in trials if not r["success"]
                                and not r["variant"].startswith("arc_"))
    def label(key):
        return FAILURES.get(key, key)
    lines = ["## 失败分布", "", "按主地形计划的失败试次计数。每条只取协议记录的首个原因，"
             "多分支共享起点。附加圆弧与平地单列在明细中。"]
    _table(lines, ["失败类别", "B", "C.2"], ([label(key), str(counts["B"][key]), str(counts["C2"][key])]
                                           for key, _ in (counts["C2"] + counts["B"]).most_common()))
    def top(c):
        if not c:
            return "没有失败"
        key, n = c.most_common(1)[0]
        return f"{label(key)}（{n}/{sum(c.values())}）"
    size = Counter(r["failure"] for r in rows["C2"] if r["suite"] == "sizes" and not r["success"])
    return f"C.2 主计划首要失败项为{top(counts['C2'])}，尺寸专项为{top(size)}。", lines

def _verdict(scores, focus, stop, limits, covered):
    minimum = limits["min_pairs"]
    if (stop["full_n"] < minimum or
            focus["heading_10s"]["distinct_cases"] < minimum or
            any(focus[key]["B_n"] < minimum for key in ("c1_joint", "c2_commit", "c2_follow"))):
        return "暂缓结束 C.2。共同登顶、有效改令、窄台停车或航向有效样本不足，先查失败明细。"
    issues = []
    if covered < 3:
        issues.append("部分未见尺寸尚无连续通过记录")
    for key, limit in (("e7_regular", "e7"), ("c1_joint", "c1"), ("c2_early", "early_stop")):
        if focus[key]["C2"] < limits[limit]:
            issues.append(FOCUS[key] + "低于筛查线")
    for key, name in FOCUS.items():
        delta = focus[key]["delta"]
        if delta is not None and delta < -limits["paired_drop"]-1.e-9:
            issues.append(name + "回落超过 10 pp")
    if focus["heading_fall"]["delta"] > 0 or (focus["heading_10s"]["C2"] > 8 and focus["heading_10s"]["delta"] > 0):
        issues.append("平地跌倒增加或 10 s 偏航恶化且超过 8°")
    for group, label in (("short", "短台"), ("narrow", "窄台"), ("original", "原始尺寸"), ("held_out", "未见组合")):
        if any(_diff(pair) < -limits["paired_drop"]-1.e-9 for pair in scores[group].values()):
            issues.append(label + "有任务回落超过 10 pp")
    if issues:
        return "暂缓进入下一阶段，建议优先复核" + "、".join(issues[:4]) + "。"
    if (any(_diff(stop[k]) > 0 for k in ("stop_abs_yaw_deg", "stop_displacement_m"))
            or any(_diff(scores[g]["CHAIN"]) <= 0 for g in ("short", "narrow") if scores[g]["CHAIN"][1][1] < 1)):
        return "建议先复核。短台和窄台连续通过未同时改善，或 3 × 1 m 停车指标存在取舍。"
    return "建议结束 C.2 并进入下一阶段，保留 B 作回归基线。连续通过与窄台停车满足本轮筛查条件。"


def _overview(scores, stop, focus, failure, limits, cells):
    def task_group(key):
        return "，".join(d+" "+_rate_text(scores[key][d], True) for d in TASKS)
    def brief(key):
        r = focus[key]
        if r["delta"] is None:
            return FOCUS[key] + " N/A"
        return f"{FOCUS[key]} {r['delta']*100:+.1f} pp"
    def yaw(key):
        return _measurement(stop[key]) + "°"
    flat = focus["heading_10s"]
    covered = sum(c["C2_success"] > 0 for c in cells
                  if c["size_group"] == "held_out" and c["direction"] == "CHAIN")
    drops = [label for k, label in FOCUS.items() if (focus[k]["delta"] or 0) < 0]
    trend = ("本轮下降项为" + "、".join(drops)) if drops else "有可比样本的地形指标未见下降"
    turn = _measurement(stop["right_turn"], counts=True)
    rise = _diff(stop["stop_abs_yaw_deg"])
    dist = _diff(stop["stop_displacement_m"])
    if rise is None:
        conclusion = "没有共同完整停车窗口。"
    elif rise < 0 and dist < 0:
        conclusion = "平均绝对偏航和净位移均下降。"
    elif rise > 0 and dist > 0:
        conclusion = "平均绝对偏航和净位移均上升。"
    else:
        conclusion = "两项指标未同时下降。"
    return ["# V3.3-B 与 V3.3-C.2 泛化能力对比", "",
            "以下均按 B → C.2 排列。完整率变化取 C.2 减 B，单位为百分点（pp）。", "",
            "**1. 短台、窄台和原始尺寸表现**", "",
            "- 短台（长 ≤ 1 m）" + task_group("short"),
            "- 窄台（宽 ≤ 1.2 m）" + task_group("narrow"),
            "- 原始 L₀ × W₀ " + task_group("original"), "",
            f"**2. 未见组合**　C.2 在 {covered}/3 种未见组合上至少连续通过一次。" +
            task_group("held_out") + "。三种未见组合均位于训练尺寸区间内，"
            "范围外 3 × 1 m 的持续通过为 " + _rate_text(scores["extrapolation"]["CHAIN"]) + "。", "",
            f"**3. 3 × 1 m 停车**　共同恢复 {stop['common_n']} 对，完整停车 {stop['full_n']} 对。"
            f"右偏 {turn}，有符号净转角 {yaw('stop_signed_yaw_deg')}，平均绝对偏航 {yaw('stop_abs_yaw_deg')}，"
            f"净位移 {_measurement(stop['stop_displacement_m'], 100)} cm。{conclusion}", "",
            "**4. 原能力变化**　" + trend + "。" + "，".join(brief(k) for k in FOCUS) +
            f"。平地 10 s 平均绝对偏航 {_num(flat['B'])}° → {_num(flat['C2'])}°，"
            f"跌倒率变化 {focus['heading_fall']['delta']*100:+.1f} pp。", "",
            "**5. 主要失败原因**　" + failure, "",
            "**6. 阶段建议**　" + _verdict(scores, focus, stop, limits, covered), ""]


def _narrow_reference(rows):
    lines = ["## 3 × 1 m 右偏复核", "",
             "历史 B 记录为 17 次恢复全部右偏，约 −12.3°、27.7 cm。下表按各模型自身全部恢复试次复算，"
             "只对 1.2 s 完整窗取均值。C3 沿用原实体，尺寸专项使用 C.2 的 0.75 m 厚实体。"
             "首页的共同起点对比可排除恢复样本变化。"]
    table = []
    for suite, name in (("c3", "C3 原协议"), ("sizes", "尺寸专项")):
        for label, records in rows.items():
            group = [r for r in records if r["suite"] == suite and r["direction"] == "UP"
                     and (r["length"], r["width"]) == (3., 1.)]
            recovered = [r for r in group if r["recovered"]]
            stops = [r for r in recovered if r.get("stop_signed_yaw_deg") is not None]
            def avg(k, scale=1.):
                return _num(scale*fmean(r[k] for r in stops)) if stops else "N/A"
            table.append([name, label, _fmt(len(recovered), len(group)), _fmt(sum(r["success"] for r in group), len(group)),
                          _fmt(sum(r["stop_signed_yaw_deg"] < 0 for r in stops), len(stops)),
                          avg("stop_signed_yaw_deg"), avg("stop_displacement_m", 100), avg("stop_lateral_m", 100)])
    _table(lines, ["协议", "模型", "恢复", "完整", "右偏 / 完整窗", "净转角 °", "净位移 cm", "横移 cm"], table)
    return lines


def write_report(out, plan, rows, headings, configs):
    from .v33c2_figures import plot
    # Reject unequal plans before aggregating. A replay ID alone does not
    # identify the same physical start when a height grid changes.
    for records in rows.values():
        for case, row in zip(plan, records, strict=True):
            if any(row.get(k) != v for k, v in case.items()):
                raise ValueError(f"Case differs from paired plan: {case['trial_id']}")
    all_rows = []
    for label in MODELS:
        all_rows.extend(dict(model=label, **r) for r in rows[label])
        for r in headings[label]:
            key = f"flat-{r['case']}-{r['speed_mps']:g}-{r['repetition']:04d}"
            all_rows.append(dict(model=label, suite="heading", trial_id=key, success=not r["fallen"],
                                 failure="fall" if r["fallen"] else "", **r))
    _csv(out / "trials.csv", all_rows)
    failed = [r for r in all_rows if not r["success"]]
    if failed:
        _csv(out / "failures.csv", failed)
    else:
        (out / "failures.csv").write_text("model,suite,trial_id,success,failure\n", encoding="utf-8")
    metrics, regression_lines = regression(rows, headings)
    focus = {r["focus"]: r for r in metrics if "focus" in r}
    pairs, cells, scores, stops, size_lines = _size_tables(plan, rows, metrics)
    _csv(out / "summary.csv", metrics)
    _csv(out / "paired_sizes.csv", pairs)
    _csv(out / "by_size.csv", cells)
    failure, failure_lines = _failures(rows)
    lines = _overview(scores, stops[3., 1.], focus, failure, configs["B"]["thresholds"], cells)
    cfg = configs["B"]["protocol"]
    lines += ["## 评测口径", "",
              f"每模型 {len(plan)} 条地形试次，另有 {len(headings['B'])} 条平地记录。"
              f"每格 {cfg['trials']} 次，seed {cfg['seed']}，地形前进速度 {cfg['speed']} m/s，摩擦 {cfg['friction']}。"
              "E6 按同一航点规则纠偏，E7 和尺寸连续通过全程前进。短台要求台面足部承重、受控离台和落地跟令，"
              "不要求下台前先完成标准 UP 恢复。圆弧复核取两模型触发组的并集。"
              "平地保留原 12 个固定工况，相同初态的确定性重复不增加独立样本。"
              "平地首轮曲线见 [航向报告](heading/summary.md)，逐次指标见 [全部重复](heading/repetitions.csv)。", "",
              "建议仅供筛查。沿用 C.1 常规 E7 ≥95%、登顶后四支 ≥80%、提前撤令 ≥90%、有效配对至少 10 条，"
              "另查超过 10 pp 的回落、跌倒增加、10 s 偏航恶化且超过 8°、短台和窄台持续通过改善或满分，"
              "以及 3 × 1 m 停车偏航与净位移是否恶化。小样本变化需结合实际失败样本判断。", ""]
    for label, meta in configs.items():
        # Preserve the original branch-level response, baseline-vs-switch
        # and 90-degree turn diagnostics with exactly the C.1 E7 cohort.
        original = [r for r in rows[label] if r["suite"] != "sizes" and (
            r["suite"] != "e7" or (r["h_up"] in HEIGHTS and r["h_down"] == H0))]
        _csv(out / label / "c1_protocol.csv", summarize(original))
        lines.append(f"- {label}　`{meta['checkpoint']}`，复用 {meta['reused_trials']} 条地形记录，"
                     f"SHA-256 `{meta['sha256']}`。[原 C.1 统计]({label}/c1_protocol.csv)")
    for image in plot(out / "figures", rows, headings):
        lines += ["", f"![{image}](figures/{image})"]
    lines += ["", *_narrow_reference(rows), *size_lines, *regression_lines, *failure_lines]
    (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
