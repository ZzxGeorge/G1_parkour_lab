"""Paired Experiment 7 checkpoint comparisons, using the exported table values."""

import matplotlib as mpl
import numpy as np

from .generalization_figures import COLORS, _figure, _save
from .generalization_plan import H0


def _heatmaps(out, labels, by_height):
    heights = sorted({row["h_up"] for row in by_height})
    cells = {(row["checkpoint"], row["h_up"]): row for row in by_height}
    ticks = [f"H0\n{h:.4f}" if h == H0 else f"{h:.2f}" for h in heights]
    cmap = mpl.colormaps["viridis"].with_extremes(bad="#E8EDF1")
    for key, title in (("success_rate", "Full task success"), ("up_recovery_rate", "Ascent recovery")):
        rates = np.array([[cells[name, h][key] for h in heights] for name in labels], dtype=float)
        fig = _figure(2.6 + len(heights), max(2.4, 1.5 + .59 * len(labels)))
        ax = fig.subplots()
        image = ax.imshow(rates * 100, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(heights)), ticks)
        ax.set_yticks(range(len(labels)), labels)
        ax.set(title=title, xlabel="Ascent height (m)", ylabel="Checkpoint")
        for (i, j), value in np.ndenumerate(rates):
            ax.text(j, i, f"{value:.1%}" if np.isfinite(value) else "N/A", ha="center", va="center",
                    color="white" if value < .55 else "#102737")
        fig.colorbar(image, ax=ax, label="Rate (%)", shrink=.9)
        _save(fig, out, f"{key}_heatmap")


def _metrics(out, labels, overall):
    panels = (
        (("h0_success_rate", "H0 to H0 success"), ("regular_success_rate", "Regular height success"),
         ("exit_given_up", "Target exit given ascent recovery")),
        (("boundary_up_recovery_rate", "Boundary height ascent recovery"), ("success_rate", "Full task success"),
         ("up_recovery_rate", "Overall ascent recovery")),
        (("wrong_edge_rate", "Wrong edge"), ("fall_rate", "Fall"), ("timeout_rate", "Timeout")),
    )
    fig = _figure(12., max(4.8, 2.6 + .92 * len(labels)))
    axes = fig.subplots(3, 3, sharey=True)
    pos = np.arange(len(labels))
    for i, row in enumerate(panels):
        for ax, (key, title) in zip(axes[i], row, strict=True):
            rates = np.array([r[key] for r in overall], dtype=float)
            ax.set_yticks(pos, labels)
            ax.set(ylim=(len(labels) - .5, -.5), xlim=(0., 1.24), title=title)
            ax.set_xticks([0., .25, .5, .75, 1.], ["0%", "25%", "50%", "75%", "100%"])
            ax.grid(axis="x", color="#E3E8ED")
            ax.set_axisbelow(True)
            ax.barh(pos, rates, height=.6, color=(COLORS[0], COLORS[2], COLORS[1])[i])
            if i == 0:
                ax.axvline(.95, ls="--", lw=1., color="#334455")
            for y, value in enumerate(rates):
                defined = np.isfinite(value)
                ax.text((value if defined else 0.) + .02, y, f"{value:.1%}" if defined else "N/A",
                        fontsize=8.5, va="center", backgroundcolor="white")
    fig.suptitle("Experiment 7   /   Dashed lines mark the 95% selection thresholds", fontsize=12)
    _save(fig, out, "checkpoint_metrics")


def write_figures(out, overall, by_height):
    labels = [row["checkpoint"] for row in overall]
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 10, "axes.labelpad": 6}):
        _heatmaps(out, labels, by_height)
        _metrics(out, labels, overall)
