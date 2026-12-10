# Paper figure: the outcome of the individual-based runs over the benefit interaction p (columns) and the
# starting allocation s0 (rows), from the CSV written by classify_outcomes.py. One block per (p, s0):
# a single colour where every replicate has the same outcome; otherwise vertical stripes, one per
# replicate in seed order, with the count of the most common outcome (e.g. "3/5") printed on the block.
# A light grey band sits behind the p = 1 column. Only outcomes that occur are in the legend.
# The run parameters for the caption are read from the outcome_p*_s*.npz files next to the CSV.
# Saves outcome_grid[_double].pdf (vector, fonts embedded) and .png next to the CSV (or to --out).
#
# Usage:  python paper/make_outcome_grid.py DIR/outcome_classification.csv
#         python paper/make_outcome_grid.py DIR/outcome_classification.csv --width double

import argparse
import csv
import glob
import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle

# ---------- settings ----------
MM = 1 / 25.4
WIDTH_MM = {"single": 85, "double": 174}
MARGIN_MM = dict(left=21, right=2, top=2, bottom=7)  # around the grid (bottom: tick labels and axis label)
LEGEND_MM = 4                                       # the legend's strip, below the bottom margin
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]   # first one installed is used, for mathtext too
FONT_SIZE = 7                                       # every text in the figure (pt)
LINE_WIDTH = 0.6                                    # outlines (pt)
P_VALUES = [0.82, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
S0_VALUES = [0, 0.25, 0.5, 0.75, 1]
S0_LABELS = {0: "0 (balanced)", 1: "1 (wall)"}
BLOCK_ASPECT = 1.8                                  # block height / block width (narrow blocks keep the figure compact)
BLOCK_GAP = 0.14                                    # gap between blocks, as a fraction of a block's width
P_BAND = 1.00                                       # the column with the grey band behind it
BAND_COLOUR = "#e3e3e3"
COLOURS = {"division of labour": "#d9531e",         # L* 53
           "one good": "#27466b",                   # L* 29
           "generalists": "#7fb3a6",                # L* 69 (in the legend only if it occurs)
           "other": "#e6dcc0"}                      # L* 88 (in the legend only if it occurs)
MISSING_EDGE = "#b0b0b0"                            # outline of a (p, s0) with no runs
COUNT_HALO = [pe.withStroke(linewidth=1.6, foreground="white")]   # behind the "3/5" text on striped blocks
DPI_PREVIEW = 300


def use_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE, "axes.linewidth": LINE_WIDTH,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    return font


def key(p, s0):
    return round(float(p), 6), round(float(s0), 6)


def read(path):
    # {(p, s0): [outcome of replicate 0, 1, ...]}
    runs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            runs.setdefault(key(row["p"], row["s0"]), {})[int(row["replicate"])] = row["outcome"]
    return {k: [v[r] for r in sorted(v)] for k, v in runs.items()}


def run_parameters(folder):
    # the caption's parameters from the outcome_p*_s*.npz files, each with the set of values found
    # (one value unless files differ); None if there are no files
    fields = ["q", "b1", "b2", "replicates", "generations", "pop_size", "mutation_prob", "mutation_std",
              "selection", "update_fraction"]
    paths = glob.glob(os.path.join(folder, "outcome_p*_s*.npz"))
    if not paths:
        return None
    values, totals = {k: set() for k in fields}, set()
    for path in paths:
        with np.load(path) as d:
            for k in fields:
                values[k].add(float(d[k]))
            totals.add(round(float(np.sum(d["start"])), 4))
    return {k: sorted(v) for k, v in values.items()}, sorted(totals), len(paths)


def figure(runs, used, out, width):
    use_font()
    a = 1.0                                          # block width (data units)
    b = a * BLOCK_ASPECT                             # block height
    gap = a * BLOCK_GAP
    col_w, row_h = a + gap, b + gap
    n_cols, n_rows = len(P_VALUES), len(S0_VALUES)
    data_w, data_h = n_cols * col_w, n_rows * row_h

    w = WIDTH_MM[width]
    ax_w = w - MARGIN_MM["left"] - MARGIN_MM["right"]
    ax_h = ax_w * data_h / data_w
    h = MARGIN_MM["bottom"] + LEGEND_MM + ax_h + MARGIN_MM["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([MARGIN_MM["left"] / w, (MARGIN_MM["bottom"] + LEGEND_MM) / h, ax_w / w, ax_h / h])

    band = P_VALUES.index(P_BAND) * col_w
    ax.add_patch(Rectangle((band, 0), col_w, data_h, facecolor=BAND_COLOUR, edgecolor="none", zorder=0))

    for i, p in enumerate(P_VALUES):
        for j, s0 in enumerate(S0_VALUES):
            x0, y0 = i * col_w + gap / 2, j * row_h + gap / 2
            outcomes = runs.get(key(p, s0), [])
            if not outcomes:
                ax.add_patch(Rectangle((x0, y0), a, b, facecolor="none", edgecolor=MISSING_EDGE, lw=LINE_WIDTH))
                continue
            if len(set(outcomes)) == 1:
                ax.add_patch(Rectangle((x0, y0), a, b, facecolor=COLOURS[outcomes[0]], edgecolor="none"))
                continue
            stripe = a / len(outcomes)
            for r, o in enumerate(outcomes):
                ax.add_patch(Rectangle((x0 + r * stripe, y0), stripe, b, facecolor=COLOURS[o], edgecolor="none"))
            top = Counter(outcomes).most_common(1)[0][1]
            ax.text(x0 + a / 2, y0 + b / 2, f"{top}/{len(outcomes)}", ha="center", va="center",
                    fontsize=FONT_SIZE, path_effects=COUNT_HALO)

    ax.set_xlim(0, data_w); ax.set_ylim(0, data_h)
    ax.set_xticks([(i + 0.5) * col_w for i in range(n_cols)], [f"{p:.2f}" for p in P_VALUES])
    ax.set_yticks([(j + 0.5) * row_h for j in range(n_rows)], [S0_LABELS.get(s, f"{s:g}") for s in S0_VALUES])
    ax.tick_params(length=0, pad=2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel(r"Benefit interaction, $p$", labelpad=2)
    ax.set_ylabel("Starting allocation", labelpad=3)

    handles = [Patch(facecolor=COLOURS[o], edgecolor="none", label=o) for o in used]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
               handlelength=1.0, handleheight=1.0, handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=DPI_PREVIEW)
    plt.close(fig)
    print(f"figure: {w} x {h:.0f} mm")
    print(f"saved {out}.pdf\nsaved {out}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="outcome grid figure from classify_outcomes.py's CSV")
    ap.add_argument("csv", help="outcome_classification.csv")
    ap.add_argument("--width", choices=list(WIDTH_MM), default="single", help="single: 85 mm, double: 174 mm")
    ap.add_argument("--out", help="output path without extension (default: outcome_grid next to the CSV)")
    args = ap.parse_args()

    runs = read(args.csv)
    unknown = {o for v in runs.values() for o in v} - set(COLOURS)
    if unknown:
        raise SystemExit(f"outcomes not in COLOURS: {sorted(unknown)}")

    occurring = {o for v in runs.values() for o in v}
    used = [o for o in COLOURS if o in occurring]
    dropped = [o for o in COLOURS if o not in occurring]
    print("legend: " + ", ".join(used))
    print("dropped from the legend (no runs): " + (", ".join(dropped) if dropped else "none"))

    mixed = [(p, s0, runs[key(p, s0)]) for s0 in S0_VALUES for p in P_VALUES
             if key(p, s0) in runs and len(set(runs[key(p, s0)])) > 1]
    print(f"cells where the replicates disagree: {len(mixed)}")
    for p, s0, outcomes in mixed:
        print(f"  p = {p:.2f}, s0 = {s0:g}: " + ", ".join(outcomes))
    missing = [(p, s0) for s0 in S0_VALUES for p in P_VALUES if key(p, s0) not in runs]
    if missing:
        print("cells with no runs (drawn as outlines): " + ", ".join(f"({p:.2f}, {s0:g})" for p, s0 in missing))

    folder = os.path.dirname(os.path.abspath(args.csv))
    params = run_parameters(folder)
    print("\nfor the caption:")
    if params is None:
        print(f"  no outcome_p*_s*.npz files in {folder}: the run parameters aren't in the CSV, so they can't "
              f"be printed (keep the CSV next to the run files)")
    else:
        values, totals, n = params
        def fmt(k):
            return ", ".join(f"{v:g}" for v in values[k]) + ("  (DIFFERS BETWEEN FILES)" if len(values[k]) > 1 else "")
        print(f"  q = {fmt('q')}, b1' = {fmt('b1')}, b2' = {fmt('b2')}")
        print("  starting total x1 + x2 = " + ", ".join(f"{t:g}" for t in totals)
              + ("  (DIFFERS BETWEEN FILES)" if len(totals) > 1 else ""))
        print(f"  replicates per (p, s0) = {fmt('replicates')}; run length = {fmt('generations')} generations")
        print(f"  population size = {fmt('pop_size')}; mutation probability = {fmt('mutation_prob')}, "
              f"mutation sd = {fmt('mutation_std')}; selection strength = {fmt('selection')}; "
              f"update fraction = {fmt('update_fraction')}")
        print(f"  ({n} run files)")
    print()

    out = args.out or os.path.join(folder, "outcome_grid" + ("_double" if args.width == "double" else ""))
    figure(runs, used, out, args.width)
