"""C.2 physical size grid and matched comparisons, separate from C.1's default suite."""

from collections import defaultdict
import csv
from dataclasses import replace
from statistics import fmean

import numpy as np

from .generalization_plan import H0, _initial_state
from .selection_report import GROUPS, _table
from .v33c_plan import _case, plan_cases
from .v33c_report import _fmt, _num


def size_plan(cfg, *, include_e7=False):
    """Original C.2 quick grid, including chains only on shorter boxes."""
    plan = _size_trials(cfg, full=False)
    if include_e7:
        plan.extend(c for c in plan_cases(cfg, ("e7",)) if c["h_up"] in GROUPS["regular"])
    return plan


def full_size_plan(cfg):
    """18 rectangles, each with independent UP, DOWN and uninterrupted forward traversal."""
    return _size_trials(cfg, full=True)


def _size_trials(cfg, *, full):
    from instinct_rl.composable_parkour.mirror_terrain import box_geometry

    (l0, w0), _ = box_geometry()
    # Preserve the first nine slot IDs for earlier size runs and failure replay.
    grid = ((3., 3.), (1.5, 3.), (1., 3.), (3., 1.), (l0, 3.), (3., w0),
            (l0, w0), (1., 1.2), (1.25, 1.35))
    if full:
        grid += ((2., 3.), (1.25, 3.), (.85, 3.), (3., 2.), (3., 1.5), (3., 1.2),
                 (1.5, 1.5), (.85, 1.15), (2.2, 1.3))
    noise = np.random.default_rng(cfg.seed).uniform(-1., 1., (cfg.trials, 3)).tolist()
    plan = []
    for slot, (length, width) in enumerate(grid):
        axis = ("standard", "length", "width", "both")[int(length != 3.) + 2 * int(width != 3.)]
        in_range = l0 <= length <= 3. and w0 <= width <= 3.
        # C.2 unlocks the full 4x4 Cartesian product. Off-grid pairs are
        # held out jointly; single-axis interpolation has its own cohort.
        if not in_range:
            label = "extrapolation"
        elif length in (3., 1.5, 1., l0) and width in (3., 1.5, 1.2, w0):
            label = "grid"
        else:
            label = "held_out" if axis == "both" else "interpolation"
        for direction in ("UP", "DOWN"):
            base = dict(condition=f"{length:.4g} x {width:.4g} {direction}", direction=direction,
                        experiment=2 if length == 3. and width < 3. else 1, length=length, width=width,
                        platform_thickness=.75, angle_deg=0., exit_edge="+X", h_up=H0, h_down=H0, size_group=label)
            if full:
                base.update(size_axis=axis, size_in_range=in_range)
            spawn = cfg
            # Preserve existing starts whenever the entire jitter interval fits.
            if direction == "DOWN" and length / 2 - cfg.spawn_margin < cfg.distance_jitter:
                spawn = replace(cfg, exit_distance=length / 2, distance_jitter=length / 2 - cfg.spawn_margin)
            for rep, sample in enumerate(noise, 1):
                start = dict(base, repetition=rep, **_initial_state(spawn, base, sample))
                prefix = f"S{slot:02d}-{direction}-{rep:04d}"
                plan.append(_case(cfg, start, "sizes", "stop" if direction == "UP" else "walk", prefix))
                if direction == "UP" and (full or length < 3.):
                    plan.append(_case(cfg, start, "sizes", "short_chain", prefix, direction="CHAIN",
                                      condition=f"{length:.4g} x {width:.4g} CHAIN"))
    return plan


def _fields(row):
    # Movement may return a partial trace after falling or exiting. A 1.2 s
    # braking measurement is defined only when the entire interval elapsed.
    stop = row["direction"] == "UP"
    full = stop and row["recovered"] and any(
        seg["name"] == "stop" and abs(seg["duration_s"] - 1.2) < 1.e-6 for seg in row["segment_results"])
    return dict(recovery=bool(row["recovered"]), success=bool(row["success"]), fall=bool(row["fallen"]),
                wrong_edge=bool(row["wrong_edge"]),
                unexpected_exit=bool(row["unexpected_exit"]) if stop and row["recovered"] else None,
                up_recovery=bool(row["up_recovered"]) if row["direction"] != "DOWN" else None,
                reached_exit_given_up=bool(row["reached_exit"]) if row["suite"] == "e7" and row["up_recovered"] else None,
                edge_yaw_deg=row.get("edge_yaw_deg"), recovery_yaw_deg=row.get("recovery_yaw_deg"),
                stop_yaw_deg=row.get("stop_yaw_deg") if full else None,
                stop_lateral_m=row.get("stop_lateral_m") if full else None,
                stop_displacement_m=row["displacement_m"] if full else None,
                stop_signed_yaw_deg=row["heading_change_deg"] if full else None)


def _average(values):
    return fmean(values) if values else None


def paired_tables(plan, results):
    """Use the complete intervention plan as ground truth, even when IDs coincide."""
    indexed = {label: {r["trial_id"]: r for r in rows} for label, rows in results.items()}
    groups = defaultdict(list)
    pairs = []
    for case in plan:
        trial = case["trial_id"]
        kind = case.get("size_group", "e7")
        key = (kind, case["direction"], case["length"], case["width"], case["h_up"])
        pair = dict(trial_id=trial, size_group=kind, direction=case["direction"], length=case["length"],
                    width=case["width"], height=case["h_up"], repetition=case["repetition"])
        for label, lookup in indexed.items():
            row = lookup.get(trial)
            if row is None or any(row.get(k) != v for k, v in case.items()):
                raise ValueError(f"Unpaired {label} trial {trial}")
            pair.update({label+"_"+k: v for k, v in _fields(row).items()})
        pairs.append(pair)
        groups[key].append(pair)
    if any(c["suite"] == "e7" for c in plan):
        groups["e7_regular", "CHAIN", 6., 3., None] = [p for p in pairs if p["size_group"] == "e7"]

    table = []
    for (kind, direction, length, width, height), rows in groups.items():
        rec = dict(size_group=kind, direction=direction, length=length, width=width, height=height, n=len(rows))
        for label in results:
            for metric in ("recovery", "success", "fall", "wrong_edge", "unexpected_exit",
                           "up_recovery", "reached_exit_given_up"):
                key = label + "_" + metric
                values = [p[key] for p in rows if p[key] is not None]
                rec[key] = sum(values) if values else None
                rec[key + "_rate"] = _average(values)
            for metric in ("stop_displacement_m", "stop_signed_yaw_deg"):
                key = label + "_" + metric
                values = [p[key] for p in rows if p[key] is not None]
                rec[key], rec[label + "_stop_n"] = _average(values), len(values)
        if len(results) == 2:
            for key in ("recovery", "success"):
                rec[key + "_delta_pp"] = 100 * (rec["C2_"+key] - rec["B_"+key]) / len(rows)
                rec[key + "_gained"] = sum(p["C2_"+key] and not p["B_"+key] for p in rows)
                rec[key + "_lost"] = sum(p["B_"+key] and not p["C2_"+key] for p in rows)
            both = [p for p in rows if p["B_stop_displacement_m"] is not None and p["C2_stop_displacement_m"] is not None]
            rec["paired_stop_n"] = len(both)
            for field in ("stop_displacement_m", "stop_signed_yaw_deg"):
                rec[field + "_delta"] = _average([p["C2_"+field] - p["B_"+field] for p in both])
        table.append(rec)
    return pairs, table


def _pretty(g):
    if g["size_group"] == "e7_regular":
        return "E7 regular"
    if g["size_group"] == "e7":
        return f"E7 {g['height']:.4g} m"
    return f"{g['length']:.4g} × {g['width']:.4g}"


def write_comparison(out, configs, plan, results):
    from .generalization_figures import _figure, _save
    from .v33c_figures import _matrix

    pairs, table = paired_tables(plan, results)
    for name, rows in (("paired_trials", pairs), ("summary", table)):
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Climb58 · V3.3-C.2 尺寸复评", "",
             f"每个模型共 {len(plan)} 条地形试次。共享相同试次、几何、姿态和指令。"
             "UP 恢复后停车 1.2 s，DOWN 落地后行走 1.2 s。CHAIN 统计下层恢复与完整通过，"
             "短台要求真实足部承重和受控离台，允许在标准 UP 恢复前下台。", ""]
    for label, meta in configs.items():
        lines.append(f'- {label} · `{meta["checkpoint"]}` · SHA-256 `{meta["sha256"]}` · [明细]({label}/trials.csv)')
    if (out / "heading/summary.md").is_file():
        lines += ["", "[平地航向回归](heading/summary.md)"]
    for group, title in (("grid", "训练尺寸节点"), ("extrapolation", "外推 · 宽度低于示范"),
                         ("held_out", "未训练组合"), ("e7", "E7 常规组 · 无航向纠偏")):
        cohort = [g for g in table if g["size_group"].startswith(group)]
        if not cohort:
            continue
        lines += ["", "## " + title]
        _table(lines, ["长 × 宽 (m) / 高度", "任务", "策略", "恢复", "完整", "跌倒", "错边", "意外离台/恢复"],
               ([_pretty(g), g["direction"], label,
                 *(_fmt(g[label+"_"+metric], g["n"]) for metric in ("recovery", "success", "fall", "wrong_edge")),
                 _fmt(g[label+"_unexpected_exit"], g[label+"_recovery"])] for g in cohort for label in configs))
        if group == "e7":
            _table(lines, ["E7", "策略", "登顶", "到达出口/登顶"],
                   ([_pretty(g), label, _fmt(g[label+"_up_recovery"], g["n"]),
                     _fmt(g[label+"_reached_exit_given_up"], g[label+"_up_recovery"])]
                    for g in cohort for label in configs))
    lines += ["## 登顶后停车", "", "只对完整经历 1.2 s 停车窗的试次求均值，提前离台或跌倒单列。"
              "偏航为带符号净转角，左转为正。"]
    _table(lines, ["长 × 宽 (m)", "策略", "有效数", "净位移 m", "有符号偏航 °"],
           ([_pretty(g), label, str(g[label+"_stop_n"]), _num(g[label+"_stop_displacement_m"]),
             _num(g[label+"_stop_signed_yaw_deg"])] for g in table if g["direction"] == "UP" for label in configs))
    if len(configs) == 2:
        lines += ["## 配对变化 · C.2 减 B", "", "停车变化仅取两模型均有完整停车窗口的同一起点。"]
        _table(lines, ["长 × 宽 (m) / 高度", "任务", "恢复 pp", "完整 pp", "完整新增/丢失", "停车配对数", "位移 Δm", "偏航 Δ°"],
               ([_pretty(g), g["direction"], _num(g["recovery_delta_pp"]), _num(g["success_delta_pp"]),
                 f'{g["success_gained"]}/{g["success_lost"]}', str(g["paired_stop_n"]),
                 _num(g["stop_displacement_m_delta"]), _num(g["stop_signed_yaw_deg_delta"])] for g in table))

    fig = _figure(8., 4.7)
    axes = fig.subplots(1, len(configs), squeeze=False)
    labels = list(dict.fromkeys(_pretty(g) for g in table if g["direction"] == "UP"))
    for ax, label in zip(axes[0], configs):
        values = {(_pretty(g), g["direction"]): g[label+"_success_rate"] for g in table}
        tasks = ("UP", "DOWN", "CHAIN")
        _matrix(ax, f"{label} | Full success", tasks, labels,
                [[values.get((size, task)) for task in tasks] for size in labels])
    (out / "figures").mkdir()
    _save(fig, out / "figures", "size_success")
    lines += ["", "![尺寸完整成功率](figures/size_success.png)"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
