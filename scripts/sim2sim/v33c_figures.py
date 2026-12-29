"""Compact, headless paired-response and recovery charts. Grey means no denominator."""

import matplotlib as mpl
import numpy as np

from .generalization_figures import _figure, _save
from .generalization_plan import H0
from .v33c_report import summarize


def _matrix(ax, title, columns, labels, values):
    data = np.asarray(values, dtype=float)
    cmap = mpl.colormaps["viridis"].with_extremes(bad="#eff2f5")
    ax.imshow(data, aspect="auto", vmin=0., vmax=1., cmap=cmap)
    ax.set_title(title, loc="left", fontweight="bold", pad=10)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=6)
    for (i, j), rate in np.ndenumerate(data):
        ax.text(j, i, f"{rate:.1%}" if np.isfinite(rate) else "–", ha="center", va="center",
                color="white" if rate < .58 else "#162b39", fontsize=9)


def _forks(folder, groups, rows):
    joint, *branches = groups
    n, r, k = joint["n"], joint["recovered"], joint["success"]
    fig = _figure(9., 4.6)
    top, bottom = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1, 2]})
    _matrix(top, f"C1   |   {r}/{n} recovered     ·     {k}/{r} passed all four" if r else
            f"C1   |   No recovered starts among {n} attempts", ["Forward", "Stop", "Left", "Right"],
            ["Response", "90° ± 20°"], [[g.get(key) for g in branches]
                                       for key in ("success_rate", "turn_within_20_rate")])
    for side, sign, color in (("left", 1, "#157769"), ("right", -1, "#b74e29")):
        points = [(x["repetition"], sign*x["heading_change_deg"]) for x in rows
                  if x["suite"] == "c1" and x["variant"] == side and x.get("turn_error_deg") is not None]
        bottom.scatter([p[0] for p in points], [p[1] for p in points], c=color, label=side.title(), s=22)
    bottom.axhspan(70, 110, color="#e5f2ee", zorder=-1)
    bottom.axhline(90, color="#476778", lw=1, ls="--")
    bottom.set(xlabel="Paired start", ylabel="Turn in requested direction (deg)", xlim=(.5, n+.5))
    bottom.set_xticks(range(1, n+1, max(1, n//20)))
    bottom.legend(frameon=False, ncol=2)
    _save(fig, folder, "c1")


def _commitment(folder, groups):
    interventions = [g for g in groups if g["variant"] in ("stop", "left", "right")]
    early = [g for g in groups if g["variant"] == "early_stop"]
    fig = _figure(8.8, 5.3)
    a, b = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1, 3]})
    _matrix(a, "C2   |   Cancel before entry", ["All starts", "Effective switches"],
            [g["direction"] for g in early], [[g["success_rate"], g["effective_success_rate"]] for g in early])
    _matrix(b, "After contact or swing   |   Same eligible starts",
            ["Forward recovery", "Changed recovery", "Recovery + response"],
            [f"{g['direction']}  {g['variant']}  ({g['effective']}/{g['n']})" for g in interventions],
            [[g[k] for k in ("paired_baseline_rate", "effective_recovery_rate", "effective_success_rate")]
             for g in interventions])
    _save(fig, folder, "c2")


def _geometry(folder, groups):
    fig = _figure(8.6, 6.6)
    table = {(g["direction"], g["h_up"], g["angle_deg"]): g for g in groups if g["variant"] == "angle"}
    angles = (-30, -15, 0, 15, 30)
    keys = [(d, h) for d in ("UP", "DOWN") for h in (.50, H0, .65)]
    for ax, title, field in zip(fig.subplots(2, 1), ("C3   |   Physical recovery", "Recovery + stop / follow"),
                                ("recovery_rate", "success_rate")):
        _matrix(ax, title, [f"{a}°" for a in angles], [f"{d}  {h:.3f} m" for d, h in keys],
                [[table.get((d, h, a), {}).get(field) for a in angles] for d, h in keys])
    _save(fig, folder, "c3_angles")
    fig = _figure(8.6, 7.8)
    axes = fig.subplots(3, 1)
    for axis, ax in zip(("length", "width"), axes[:2]):
        table = {(g["direction"], g[axis]): g for g in groups if g["variant"] == axis}
        dims = (1., 1.5, 2., 3.)
        _matrix(ax, f"C3   |   Platform {axis}", [f"{v:g} m" for v in dims],
                ["UP recovery", "UP + stop", "DOWN recovery", "DOWN + walk"],
                [[table[d, v][key] for v in dims] for d in ("UP", "DOWN") for key in ("recovery_rate", "success_rate")])
    short = [g for g in groups if g["variant"] == "short_chain"]
    _matrix(axes[2], "Continuous short crossings", ["Top load", "Pass", "Valid exit", "Landing", "Full"],
            [f"{g['length']:g} m" for g in short],
            [[g[k + "_rate"] for k in ("top_load", "forward_pass", "valid_exit", "down_recovery", "success")]
             for g in short])
    _save(fig, folder, "c3_sizes")


def plot(folder, rows):
    groups = summarize(rows)
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.bottom": False, "axes.spines.left": False, "axes.spines.right": False}):
        for key, render in (("c1", _forks), ("c2", _commitment), ("c3", _geometry)):
            subset = [g for g in groups if g["suite"] == key]
            if subset:
                if key == "c1":
                    render(folder, subset, rows)
                else:
                    render(folder, subset)
        regressions = [s for s in ("e6", "e7") if any(g["suite"] == s for g in groups)]
        if regressions:
            fig = _figure(9., 3.1*len(regressions))
            axes = fig.subplots(len(regressions), 1, squeeze=False)
            for ax, key in zip(axes[:, 0], regressions):
                subset = [g for g in groups if g["suite"] == key]
                e6 = key == "e6"
                _matrix(ax, "E6   |   Waypoints by exit" if e6 else "E7   |   Fixed forward by ascent height",
                        ["Up", "Exit given up", "Down", "Full", "Wrong edge"],
                        [g["exit_edge"] if e6 else f"{g['h_up']:.3f} m" for g in subset],
                        [[g[m] for m in ("up_recovery_rate", "exit_given_up", "down_recovery_rate",
                                          "success_rate", "wrong_edge_rate")] for g in subset])
            _save(fig, folder, "regression")
