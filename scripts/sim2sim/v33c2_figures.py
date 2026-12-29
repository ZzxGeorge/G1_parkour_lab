"""Headless B vs C.2 comparisons. Preserve C.1 denominators and pair stop traces by trial ID."""

from collections import defaultdict

import matplotlib as mpl
import numpy as np

from .generalization_figures import COLORS, _figure, _save
from .v33c_figures import _matrix
from .v33c_report import _c1


_MODELS = ("B", "C2")
_DIRECTIONS = ("UP", "DOWN", "CHAIN")
_GROUPS = {"grid": "Train grid", "interpolation": "Interpolated",
           "held_out": "Unseen pair", "extrapolation": "Extrapolated"}


def _counts(rows, heading):
    """K/N for the C1 joint condition, K/R for its branches, K/I for C2 interventions."""
    counts = {}
    forks = [r for r in rows if r["suite"] == "c1"]
    if forks:
        for g in _c1(forks):
            name = "all four / starts" if g["variant"] == "all" else g["variant"] + " / recovered"
            counts["C1   " + name] = g["success"], g["n"]
    batches = defaultdict(list)
    for r in rows:
        suite = r["suite"]
        if suite == "c1":
            continue
        if suite == "c2":
            variant = r["variant"]
            effective = variant in ("stop", "left", "right")
            name = f'C2   {r["direction"]}   {variant.replace("_", " ")}'
            bucket = batches[name + (" / switched" if effective else "")]
            if effective and not r["intervened"]:
                continue
        elif suite == "c3":
            key = {"angle": "angle", "short_chain": "short chain"}.get(r["variant"], "size")
            bucket = batches["C3   " + key]
        elif suite == "sizes":
            bucket = batches["Sizes   " + r["direction"]]
        else:
            bucket = batches[suite.upper() + "   complete"]
        bucket.append(r["success"])
    if heading:
        batches["Flat   no fall"] = [not r["fallen"] for r in heading]
    counts.update({k: (sum(v), len(v)) for k, v in batches.items()})
    return counts


def _comparison(directory, rows, headings):
    results = [_counts(rows[k], headings.get(k, [])) for k in _MODELS]
    labels = list(dict.fromkeys(key for result in results for key in result))
    order = ("C1", "C2", "C3", "E6", "E7", "Sizes", "Flat")
    labels.sort(key=lambda k: order.index(k.split()[0]))
    fig = _figure(10., max(3., .50 * len(labels) + 1.2))
    ax = fig.subplots()
    ax.set_title("Task success   /   completed trials and eligible starts", loc="left", weight="bold")
    ax.set(xlim=(0, 137), xticks=range(0, 101, 20), yticks=range(len(labels)), yticklabels=labels,
           ylim=(len(labels)-.45, -.55))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.grid(axis="x", color="#e4eaee")
    ax.set_axisbelow(True)
    for i in range(1, len(labels)):
        if labels[i].split()[0] != labels[i-1].split()[0]:
            ax.axhline(i-.5, color="#d7e0e9", lw=.7)
    for i, result in enumerate(results):
        y = np.arange(len(labels)) + (i-.5)*.35
        counts = [result.get(key, (0, 0)) for key in labels]
        rates = [100*k/n if n else 0 for k, n in counts]
        ax.barh(y, rates, height=.28, color=COLORS[i], label=("B", "C.2")[i])
        for pos, value, (k, n) in zip(y, rates, counts):
            text = f"{value:.1f}%   {k}/{n}" if n else "N/A"
            ax.text(103, pos, text, va="center", color=COLORS[i], fontsize=8)
    ax.legend(loc="lower right", bbox_to_anchor=(1., 1.), frameon=False, ncol=2)
    _save(fig, directory, "success_comparison")


def _heatmap(directory, grouped, labels):
    fig = _figure(11., .38*len(labels) + 1.25)
    axes = fig.subplots(1, 3)
    data = []
    for panel, model in enumerate(_MODELS):
        values = np.array([[np.mean(x) if (x := group[model][d]) else np.nan for d in _DIRECTIONS]
                           for group in grouped])
        data.append(values)
        _matrix(axes[panel], ("B", "C.2")[panel] + "   /   full success", _DIRECTIONS, labels, values)
    delta = 100*(data[1]-data[0])
    ax = axes[-1]
    ax.set_title("C.2 minus B   /   pp", loc="left", weight="bold", pad=10)
    ax.imshow(delta, aspect="auto", cmap=mpl.colormaps["RdBu"].with_extremes(bad="#eff2f5"),
              vmin=-100, vmax=100)
    ax.set_xticks(range(3), _DIRECTIONS)
    ax.set_yticks(range(len(labels)))
    for (i, j), v in np.ndenumerate(delta):
        ax.text(j, i, f"{v:+.1f}" if np.isfinite(v) else "–", ha="center", va="center",
                color="white" if abs(v) > 65 else "#162b39")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Platform length × width (m)")
    _save(fig, directory, "size_success_heatmap")


def _stop_response(directory, stops, labels, order):
    fields = ("stop_signed_yaw_deg", "stop_displacement_m", "stop_lateral_m")
    means = np.full((len(labels), 2, 3), np.nan)
    ticks = []
    for i, key in enumerate(order):
        runs = stops[key]
        # A fall before the end of braking is retained in the success panel.
        # This panel compares only the same complete windows in both policies.
        common = sorted(runs["B"].keys() & runs["C2"].keys())
        ticks.append(f"{labels[i]}   (n={len(common)})")
        if common:
            for j, model in enumerate(_MODELS):
                values = [[runs[model][trial][field] for field in fields] for trial in common]
                means[i, j] = np.mean(values, axis=0) * [1., 100., 100.]
    fig = _figure(12., .39*len(labels) + 1.6)
    fig.suptitle("UP   /   paired means over 1.2 s braking windows    ·    left is positive",
                 fontsize=11, weight="bold")
    axes = fig.subplots(1, 3, sharey=True)
    y = np.arange(len(labels))
    axes[0].set_yticks(y, ticks)
    axes[0].set_ylim(len(labels)-.5, -.5)
    for ax, panel, title in zip(axes, means.transpose(2, 0, 1),
                                ("Signed yaw (deg)", "Net travel (cm)", "Signed lateral (cm)")):
        ax.set_xlabel(title)
        ax.grid(color="#e4eaee")
        ax.axvline(0, color="#71808a", lw=.8)
        ax.plot(panel.T, np.tile(y, (2, 1)), color="#8796a0", lw=1.2)
        for j, marker in enumerate(("o", "D")):
            ax.scatter(panel[:, j], y, marker=marker, s=(38, 18)[j], color=COLORS[j],
                       label=("B", "C.2")[j], zorder=3)
        for pos in y[np.isnan(panel[:, 0])]:
            ax.text(.5, pos, "N/A", transform=ax.get_yaxis_transform(), color="#71808a",
                    va="center", ha="center", fontsize=8)
        if not np.isfinite(panel).any():
            ax.set_xticks([])
        for pos, (length, width, _) in enumerate(order):
            if (length, width) == (3., 1.):
                ax.axhspan(pos-.5, pos+.5, color="#fff0d8", zorder=-1)
    axes[-1].legend(loc="lower right", bbox_to_anchor=(1., 1.), frameon=False, ncol=2)
    _save(fig, directory, "size_stop_response")


def plot(directory, rows, headings):
    """Write PNGs and PDFs, returning the PNG names for Markdown links."""
    directory.mkdir(parents=True, exist_ok=True)
    sizes, stops = {}, {}
    for model in _MODELS:
        for r in rows[model]:
            if r["suite"] != "sizes":
                continue
            key = (r["length"], r["width"], r["size_group"])
            if key not in sizes:
                sizes[key] = {m: defaultdict(list) for m in _MODELS}
                stops[key] = {m: {} for m in _MODELS}
            sizes[key][model][r["direction"]].append(r["success"])
            if (r["direction"] == "UP" and r["recovered"] and r.get("stop_signed_yaw_deg") is not None
                    and r.get("stop_displacement_m") is not None and r.get("stop_lateral_m") is not None):
                stops[key][model][r["trial_id"]] = r
    # Keep single-axis sweeps monotonic, followed by the two-axis cohorts.
    order = sorted(sizes, key=lambda k: (k[1] != 3., k[0] != 3., k[2] == "held_out", -k[0], -k[1]))
    labels = [f"{_GROUPS[k]}   {l:.4g} × {w:.4g}" for l, w, k in order]
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.bottom": False, "axes.spines.left": False, "axes.spines.right": False,
                         "xtick.major.size": 0., "ytick.major.size": 0., "axes.labelpad": 8}):
        _comparison(directory, rows, headings)
        _heatmap(directory, [sizes[k] for k in order], labels)
        _stop_response(directory, stops, labels, order)
    return ["success_comparison.png", "size_success_heatmap.png", "size_stop_response.png"]
