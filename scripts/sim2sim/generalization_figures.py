"""Headless PNG and vector PDF figures from the same counts used for the CSV tables."""

from itertools import groupby

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .generalization_results import MATRICES


COLORS = ("#11679C", "#D46624", "#208266", "#82498D")
SWEEPS = {1: ("length", "Platform length (m)"), 2: ("width", "Platform width (m)"),
          3: ("h_up", "Platform height (m)"), 4: ("angle_deg", "Approach angle (deg)")}


def _figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _save(fig, directory, name):
    for fmt in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{fmt}", dpi=220)
    fig.clear()


def _series(groups, key):
    # A missing denominator must leave a visible gap even in an interrupted run.
    rate, low, high = (np.asarray([g.get(key + suffix) for g in groups], float) * 100
                       for suffix in ("", "_low95", "_high95"))
    errors = np.maximum(0., np.array([rate-low, high-rate]))
    ns = [g.get(key + "_n", 0) for g in groups]
    counts = str(min(ns)) if min(ns) == max(ns) else f"{min(ns)}–{max(ns)}"
    return rate, errors, counts


def _rate_axis(ax, label):
    ax.set(ylim=(0., 102.), yticks=np.arange(0, 101, 20), ylabel=label + " (%)")
    ax.grid(axis="y", color="#E3E8ED")
    ax.set_axisbelow(True)


def _sweep(directory, groups, exp):
    key, label = SWEEPS[exp]
    fig = _figure(6.5, 3.7)
    ax = fig.subplots()
    for color, marker, direction in zip(COLORS[:2], ("o", "s"), ("UP", "DOWN"), strict=True):
        selected = sorted((g for g in groups if g["direction"] == direction), key=lambda g: g[key])
        if selected:
            x = [g[key] for g in selected]
            y, errors, n = _series(selected, "success_rate")
            ax.errorbar(x, y, yerr=errors, color=color, marker=marker, markersize=4.8,
                        capsize=2.7, elinewidth=1., label=f"{direction}   n={n}")
    _rate_axis(ax, "Task success")
    ax.set_xlabel(label)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0)
    _save(fig, directory, f"exp{exp}_{key}")


def _bars(ax, groups, x, width, metric, color, name):
    y, errors, n = _series(groups, metric)
    defined = np.isfinite(y)
    ax.bar(x[defined], y[defined], width, color=color, label=f"{name}   n={n}",
           yerr=errors[:, defined].tolist(), capsize=2.5, error_kw={"elinewidth": 1.})
    for pos in x[~defined]:
        ax.text(pos, 4, "N/A", ha="center", color="#586674", fontsize=8, rotation=90)


def _motion(directory, groups):
    groups = sorted(groups, key=lambda g: g["length"])
    labels = [f"{g['length']:g}×{g['width']:g}" for g in groups]
    x = np.arange(len(labels))
    fig = _figure(max(9., len(x)*2.5), 3.5)
    ax, *others = fig.subplots(1, 3)
    _rate_axis(ax, "Rate")
    _bars(ax, groups, x-.19, .36, "stable_rate", COLORS[0], "Stable after ascent")
    _bars(ax, groups, x+.19, .36, "success_rate", COLORS[1], "Full sequence")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, borderaxespad=0)
    for a, key, label in zip(others, ("xy_error_mps", "yaw_error_radps"),
                             ("Mean linear error (m/s)", "Mean yaw error (rad/s)"), strict=True):
        a.set_ylabel(label)
        values = [g[key] for g in groups]
        heights = [v if v is not None else 0 for v in values]
        a.bar(x, heights, .55, color=COLORS[0])
        a.set_ylim(0., 1.25 * (max(heights) or 1.))
        for i, (v, h) in enumerate(zip(values, heights, strict=True)):
            text = f"{v:.2f}\nn={groups[i][key + '_n']}" if v is not None else "N/A"
            a.annotate(text, (i, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for a in (ax, *others):
        a.set_xlim(-.5, len(labels) - .5)
        a.set_xticks(x, labels)
        a.set_xlabel("Platform size (m)")
    _save(fig, directory, "exp5_motion")


def _exits(directory, groups):
    edges = [e for e in ("+X", "+Y", "-Y", "-X") if any(g["exit_edge"] == e for g in groups)]
    shapes = sorted({(g["length"], g["width"]) for g in groups})
    lookup = {(g["length"], g["width"], g["exit_edge"]): g for g in groups}
    x = np.arange(len(edges))
    fig = _figure(7., 3.8)
    ax = fig.subplots()
    _rate_axis(ax, "End-to-end success")
    for i, (length, width) in enumerate(shapes):
        slots = [lookup.get((length, width, edge), {}) for edge in edges]
        centers = x + .84 * ((i + .5) / len(shapes) - .5)
        _bars(ax, slots, centers, .78 / len(shapes), "success_rate",
              COLORS[i % len(COLORS)], f"{length:g}×{width:g} m")
    ax.set_xticks(x, edges)
    ax.set_xlabel("Target exit")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=min(len(shapes), 3), frameon=False)
    _save(fig, directory, "exp6_exits")


def _heights(directory, groups, axes):
    up, down = axes
    cells = {(g["h_up"], g["h_down"]): g for g in groups}
    for metric, title in MATRICES.items():
        values = np.array([[cells.get((y, x), {}).get(metric) for x in down] for y in up], dtype=float)
        fig = _figure(max(4.1, .76 * len(down) + 1.9), max(3.1, .63 * len(up) + 1.25))
        ax = fig.subplots()
        cmap = mpl.colormaps["viridis"].with_extremes(bad="#E8EDF1")
        image = ax.imshow(values * 100, origin="lower", cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set(xticks=range(len(down)), yticks=range(len(up)), title=title,
               xlabel="Descent height (m)", ylabel="Ascent height (m)")
        ax.set_xticklabels([f"{v:.4g}" for v in down])
        ax.set_yticklabels([f"{v:.4g}" for v in up])
        for (i, j), v in np.ndenumerate(values):
            text = "N/A"
            if np.isfinite(v):
                g = cells[up[i], down[j]]
                text = f"{v:.1%}\n{g[metric + '_k']}/{g[metric + '_n']}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8.5,
                    color="white" if v < .55 else "#102737")
        fig.colorbar(image, ax=ax, label="Rate (%)", shrink=.90)
        _save(fig, directory, f"exp7_{metric}")


def plot_results(directory, summaries, axes):
    directory.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 10, "axes.labelpad": 6}):
        for exp, records in groupby(summaries, key=lambda g: g["experiment"]):
            groups = list(records)
            if exp in SWEEPS:
                _sweep(directory, groups, exp)
            elif exp == 5:
                _motion(directory, groups)
            elif exp == 6:
                _exits(directory, groups)
            elif exp == 7:
                _heights(directory, groups, axes)
