"""Journal figure: one panel of an OSS sweep (DIR/oss.npz from run_oss_sweep.py), every grid cell coloured
by the OSS outcome label (coop.sim.oss.classify). With several replicates a cell shows its most common label
(ties: the first in LABELS); the number of cells whose replicates disagree is printed, and --replicate K
plots one replicate. Same size and style as paper/pq_outcomes.py, with the lines q = p, q = (p + 1)/2 (and, with --extra-line, q = (3p - 1)/2) on
a (p, q) grid; the legend sits below the axes. Plots saved data only. Saves oss_outcomes_<panel>[_rK].pdf
and .png next to the results file.

Usage:  python paper/oss_outcomes.py DIR/oss.npz
        python paper/oss_outcomes.py DIR/oss.npz --panel b2=1.5 --replicate 0
        python paper/oss_outcomes.py DIR/oss.npz --extra-line            (with q = (3p - 1)/2)
"""

import argparse
import json
import os
import sys

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import MM, edges, plt, use_font
from coop.analysis import results
from pq_outcomes import (AXES_MM, DPI, FONT_SIZE, FRAME_WIDTH, LINE_LABELS, LINE_WIDTH, PATCH_EDGE,
                         PREVIEW_DPI, TICKS, WIDTH_MM)

# OSS labels in legend order, with colours (the first three as in pq_outcomes.py)
LABELS = {"generalists": "#7fb3a6",
          "division of labour": "#d9531e",
          "division of labour + generalists": "#f5c6a7",
          "division of labour + no investment": "#8f3a17",
          "division of labour + maximum investment": "#6e5a8c",
          "one good": "#5b7fa8",
          "one good + generalists": "#a9c1dd",
          "one good + no investment": "#2c4766",
          "one good + maximum investment": "#8a7fb5",
          "investors + free riders": "#e3c75f",
          "no investment": "#ffffff",
          "maximum investment": "#555555",
          "other": "#d4d4d4"}
MARGIN_MM = dict(left=13, bottom=24, top=4)         # the legend goes in the bottom margin
LEGEND_COLUMNS = 2
# extra line q = (3p - 1)/2, dash-dot, with its label (p where it sits, offset below the line in q, text)
EXTRA_LINE = lambda p: (3 * p - 1) / 2
EXTRA_STYLE = dict(color="black", lw=LINE_WIDTH, ls=(0, (5, 1.5, 1, 1.5)))
EXTRA_LABEL = (1.085, 0.035, "$q = (3p-1)/2$", EXTRA_LINE)
AXIS_LABELS = {"p": r"Benefit interaction, $p$", "q": r"Cost interaction, $q$", "b1": r"$b'_1$", "b2": r"$b'_2$"}


def most_common(labels):
    """Per cell, the index in LABELS of the most common label over the last axis (replicates)."""
    names = list(LABELS)
    counts = np.stack([(labels == n).sum(axis=-1) for n in names], axis=-1)
    return counts.argmax(axis=-1), (counts.max(axis=-1) < labels.shape[-1])


def figure(cat, x, y, names_xy, filename, extra_line=False):
    use_font(**{"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
                "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE, "axes.linewidth": FRAME_WIDTH,
                "xtick.major.width": FRAME_WIDTH, "ytick.major.width": FRAME_WIDTH, "savefig.dpi": DPI})
    names = list(LABELS)
    w = WIDTH_MM["single"]
    h = MARGIN_MM["bottom"] + AXES_MM + MARGIN_MM["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([MARGIN_MM["left"] / w, MARGIN_MM["bottom"] / h, AXES_MM / w, AXES_MM / h])

    ax.pcolormesh(edges(x), edges(y), cat, cmap=ListedColormap(list(LABELS.values())),
                  norm=BoundaryNorm(np.arange(len(names) + 1) - 0.5, len(names)), shading="flat",
                  rasterized=True, linewidth=0, antialiased=False)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1])
    if names_xy == ("p", "q"):
        line = np.linspace(x[0], x[-1], 200)
        ax.plot(line, line, color="black", lw=LINE_WIDTH, ls=(0, (4, 2)))
        ax.plot(line, (line + 1) / 2, color="black", lw=LINE_WIDTH)
        if extra_line:
            ax.plot(line, EXTRA_LINE(line), **EXTRA_STYLE)
        if (x[0], x[-1], y[0], y[-1]) == (TICKS[0], TICKS[-1], TICKS[0], TICKS[-1]):   # pq_outcomes.py's grid
            ax.set_xticks(TICKS); ax.set_yticks(TICKS)
            for p0, dq, text, f in LINE_LABELS + ([EXTRA_LABEL] if extra_line else []):                # placed for that grid
                slope = (f(p0 + 1e-3) - f(p0)) / 1e-3
                ax.text(p0, f(p0) + dq, text, fontsize=FONT_SIZE, ha="center", va="top",
                        rotation=np.degrees(np.arctan(slope)), rotation_mode="anchor")
    ax.tick_params(top=False, right=False, direction="out", length=2.5)
    ax.set_xlabel(AXIS_LABELS.get(names_xy[0], f"${names_xy[0]}$"))
    ax.set_ylabel(AXIS_LABELS.get(names_xy[1], f"${names_xy[1]}$"))

    handles = [Patch(facecolor=LABELS[n], edgecolor=PATCH_EDGE, lw=0.4, label=n)
               for c, n in enumerate(names) if np.any(cat == c)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=LEGEND_COLUMNS,
              frameon=False, handlelength=1.1, handleheight=1.1, handletextpad=0.5, labelspacing=0.45,
              columnspacing=1.2)
    fig.savefig(f"{filename}.pdf", dpi=DPI)
    fig.savefig(f"{filename}.png", dpi=PREVIEW_DPI)
    plt.close(fig)
    print(f"saved {filename}.pdf\nsaved {filename}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="oss.npz from run_oss_sweep.py")
    parser.add_argument("--panel", metavar="NAME=V[,NAME=V]", default="",
                        help="the panel to plot, e.g. b2=1.5 (needed if the file has several)")
    parser.add_argument("--replicate", type=int, help="plot this replicate only (default: most common label)")
    parser.add_argument("--extra-line", action="store_true", help="also draw q = (3p - 1)/2 on a (p, q) grid")
    args = parser.parse_args()

    r = np.load(args.results)
    sweep = json.loads(str(r["describe"]))
    i, j = results.choose_panel(sweep, args.panel)
    labels, reason = r["label"][i, j], r["reason"][i, j]          # (grid row, grid column, replicate)
    if args.replicate is not None:
        labels = labels[..., args.replicate:args.replicate + 1]
    unknown = set(np.unique(labels)) - set(LABELS)
    if unknown:
        raise SystemExit(f"labels without a colour: {unknown}")
    cat, mixed = most_common(labels)
    (y_name, x_name), (y, x) = sweep["grid_names"], [np.array(a) for a in sweep["grid_axes"]]

    (a, b), (a_values, b_values) = sweep["panel_names"], sweep["panel_values"]
    print(f"panel {a} = {a_values[i]:g}, {b} = {b_values[j]:g}; cells (of {cat.size}):")
    for c, n in enumerate(LABELS):
        if np.any(cat == c):
            print(f"  {n:34s} {int((cat == c).sum()):6d}")
    if labels.shape[-1] > 1:
        print(f"cells whose {labels.shape[-1]} replicates disagree: {int(mixed.sum())}")
    print("runs by stop reason: " + ", ".join(f"{k} {int((reason == k).sum())}" for k in np.unique(reason)))
    print(f"\nfor the caption: OSS, {r['model']}, {a} = {a_values[i]:g}, {b} = {b_values[j]:g}, start "
          f"({r['start'][0]:g}, {r['start'][1]:g}), sigma = {float(r['sigma']):g}, {x_name} from {x[0]:g} to "
          f"{x[-1]:g} and {y_name} from {y[0]:g} to {y[-1]:g} ({len(x)} x {len(y)}), {r['label'].shape[-1]} "
          f"replicates, at most {int(r['max_invasions'])} invasions, N = {int(r['n_proposals'])} proposals, "
          f"K = {int(r['max_strains'])} strains\n")

    tag = f"{a}-{a_values[i]:g}_{b}-{b_values[j]:g}" + ("" if args.replicate is None else f"_r{args.replicate}")
    figure(cat, x, y, (x_name, y_name), os.path.join(os.path.dirname(os.path.abspath(args.results)), f"oss_outcomes_{tag}"), args.extra_line)


if __name__ == "__main__":
    main()
