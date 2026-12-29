"""Heading stability reports. All plots compare the same schedules across policies."""

import numpy as np

CASES = {"straight": 0, "left_then_straight": 1, "right_then_straight": -1}
HORIZONS = (1, 2, 5, 10, 20)
_NAMES = ("Straight", "Left then straight", "Right then straight")


def _markdown(rows, config):
    def number(value):
        return f"{value:.3f}" if value is not None else "N/A"

    lines = ["# MuJoCo 平地航向稳定性评测", "",
             f"摩擦系数 {config['friction']:g}。静立 {config['warmup_s']:g} s 后直接直行，"
             f"或先以 vx={config['turn_speed']:g} m/s 和 ±{config['turn_rate']:g} rad/s 转向 "
             f"{config['turn_seconds']:g} s。纯直行指令持续 {config['straight_seconds']:g} s。",
             "每个案例从相同位姿和零速度开始。实时切换指令，模型使用原生观测、归一化与确定性动作。", "",
             "直行开始前一拍的实测位置和航向构成局部坐标系。航向连续解包，左转和向左偏移为正。"
             "横移取前向坐标首次到达指定距离时的插值。提前摔倒或未达到时间和距离的指标显示 N/A。",
             "均值只使用直行阶段有效样本，摔倒帧仅保存在原始轨迹。平地摔倒判据为骨盆高度低于 0.35 m "
             "或骨盆竖轴与世界竖轴的点积低于 0.35。", "",
             "训练后参考目标为 5 s 和 10 s 航向偏移绝对值分别不超过 5° 和 8°，"
             "5 m 和 10 m 横移绝对值分别不超过 0.3 m 和 0.6 m。", ""]
    for item in config["checkpoints"]:
        lines.append(f"- {item['label']}（{item['obs_dim']}D） `{item['path']}`")
    fields = [f"heading_drift_{s}s_deg" for s in HORIZONS] + [
        "lateral_deviation_5m", "lateral_deviation_10m", "mean_signed_yaw_rate", "mean_abs_yaw_rate", "vx_mae_mps"]
    for case, title in zip(CASES, ("持续直行", "左转后直行", "右转后直行"), strict=True):
        cols = ["策略", "vx (m/s)", "直行样本", *[f"{s}s (°)" for s in HORIZONS],
                "5m 横移 (m)", "10m 横移 (m)", "平均 wz", "平均绝对 wz", "vx MAE", "摔倒"]
        lines += ["", "## " + title, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            if r["case"] == case:
                values = [r["policy"], f"{r['speed_mps']:g}", str(r["straight_samples"]),
                          *(number(r[key]) for key in fields), "是" if r["fallen"] else "否"]
                lines.append("| " + " | ".join(values) + " |")
    lines += ["", "wz 的单位为 rad/s，vx MAE 的单位为 m/s。图中的 t=0 表示开始发出纯直行指令。",
              "", "![世界坐标轨迹](figures/xy.png)", "![世界航向](figures/heading.png)",
              "![偏航角速度](figures/yaw_rate.png)", "![累计偏转](figures/drift_by_speed.png)"]
    return "\n".join(lines) + "\n"


def write_report(out, rows, traces, config):
    (out / "summary.md").write_text(_markdown(rows, config), encoding="utf-8")
    import matplotlib as mpl
    from .generalization_figures import _figure, _save

    folder = out / "figures"
    folder.mkdir()
    labels = [p["label"] for p in config["checkpoints"]]
    speeds = sorted(config["speeds"])
    colors = mpl.colormaps["tab10"].colors
    metrics = {(r["policy"], r["case"], r["speed_mps"]): r for r in rows}

    for name, ylabel in (("xy", "World Y (m)"), ("heading", "World heading (deg)"),
                         ("yaw_rate", "Yaw rate (rad/s)"), ("drift_by_speed", "Heading drift (deg)")):
        cumulative = name == "drift_by_speed"
        columns = HORIZONS if cumulative else speeds
        fig = _figure(max(6., len(columns) * 3.3), 8.6)
        axes = fig.subplots(3, len(columns), squeeze=False)
        for (case, title), plots in zip(zip(CASES, _NAMES, strict=True), axes, strict=True):
            for j, (value, ax) in enumerate(zip(columns, plots, strict=True)):
                ax.grid(color="#E0E7EF", linewidth=.6)
                ax.set_axisbelow(True)
                if not j:
                    ax.set_ylabel(title + "\n" + ylabel)
                if case == "straight":
                    ax.set_title(f"{value} s" if cumulative else f"{value:g} m/s")
                if case == "right_then_straight":
                    ax.set_xlabel("Speed (m/s)" if cumulative else "World X (m)" if name == "xy" else "Time (s)")
                if cumulative:
                    ax.set_xticks(speeds)
                elif name == "xy":
                    ax.set_aspect("equal", adjustable="datalim")
                else:
                    ax.axvline(0., color="#929BA8", lw=.7)
                for i, label in enumerate(labels):
                    style = dict(color=colors[i % len(colors)], label=label, lw=1.25)
                    if cumulative:
                        y = [metrics[label, case, v][f"heading_drift_{value}s_deg"] for v in speeds]
                        ax.plot(speeds, np.asarray(y, float), marker="o", markersize=4, **style)
                        continue
                    data = traces[label, case, value]
                    t = data["straight_time_s"]
                    if name == "xy":
                        ax.plot(data["world_x_m"], data["world_y_m"], **style)
                    elif name == "heading":
                        ax.plot(t, data["heading_deg"], **style)
                    else:
                        ax.plot(t, data["actual_wz_radps"], **style)
                if cumulative and not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
                    ax.text(.5, .5, "N/A", transform=ax.transAxes, ha="center", color="#758192")
                if name == "yaw_rate":
                    # The target schedule is shared, even when every policy falls early.
                    turn = config["turn_seconds"] if CASES[case] else 0.
                    left = -config["warmup_s"] - turn
                    ax.step([left, -turn, 0., config["straight_seconds"]],
                            [0., config["turn_rate"] * CASES[case], 0., 0.], where="post",
                            color="black", label="Command", lw=1., ls="--")
        handles, names = axes[0, 0].get_legend_handles_labels()
        # Use a dedicated margin so legends do not overlap the top row or titles.
        fig.get_layout_engine().set(rect=(0., 0., 1., .925))
        fig.legend(handles, names, loc="upper center", ncol=min(4, len(handles)), frameon=False)
        _save(fig, folder, name)
