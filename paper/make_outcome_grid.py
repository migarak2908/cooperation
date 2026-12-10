# Figure: the outcome of every individual-based run over the benefit interaction p (columns) and the
# starting allocation s0 (rows), from the CSV written by classify_outcomes.py. Each cell holds one small
# square per replicate, in seed order, coloured by that run's outcome; a (p, s0) with no runs yet is
# drawn as empty outlines. The p = 1 column has a light grey band behind it, labelled p = 1.
# Saves outcome_grid.pdf (vector, fonts embedded) and outcome_grid.png next to the CSV (or to --out).
#
# Usage:  python paper/make_outcome_grid.py DIR/outcome_classification.csv
#         python paper/make_outcome_grid.py DIR/outcome_classification.csv --width double

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle

# ---------- settings ----------
MM = 1 / 25.4
WIDTH_MM = {"single": 85, "double": 174}
MARGIN_MM = dict(left=21, right=2, top=5, bottom=7)  # around the grid (bottom: tick labels and axis label)
LEGEND_MM = 4                                       # the legend's strip, below the bottom margin
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]   # first one installed is used, for mathtext too
FONT_SIZE = 7
LINE_WIDTH = 0.8
P_VALUES = [0.82, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
S0_VALUES = [0, 0.25, 0.5, 0.75, 1]
S0_LABELS = {0: "0 (balanced)", 1: "1 (wall)"}
REPLICATES = 5
P_BAND = 1.00                                       # the column with the grey band behind it
BAND_COLOUR = "#e9e9e9"
SQUARE_GAP = 0.06                                   # gap between squares in a cell, as a fraction of a square
CELL_GAP = 0.9                                      # gap between cells (columns and rows), as a fraction of a square
COLOURS = {"division of labour": "#d9531e",         # L* 53
           "one good": "#27466b",                   # L* 29
           "generalists": "#7fb3a6",                # L* 69
           "other": "#e6dcc0"}                      # L* 88; all pairs >= dE 20 under protan/deutan/tritan simulation
MISSING_EDGE = "#b0b0b0"                            # outline of the squares of runs not done yet
SQUARE_EDGE = "#7a7a7a"                             # thin outline so the light "other" squares stay visible
DPI_PREVIEW = 300


def use_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE, "axes.linewidth": LINE_WIDTH,
        "xtick.major.width": LINE_WIDTH, "ytick.major.width": LINE_WIDTH, "pdf.fonttype": 42, "ps.fonttype": 42})
    return font


def read(path):
    runs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (round(float(row["p"]), 6), round(float(row["s0"]), 6))
            runs.setdefault(key, {})[int(row["replicate"])] = row["outcome"]
    return runs


def figure(runs, out, width):
    use_font()
    a = 1.0                                          # side of one square (data units)
    step = a * (1 + SQUARE_GAP)
    cell_w = REPLICATES * step - a * SQUARE_GAP      # width of one cell's squares
    col_w, row_h = cell_w + a * CELL_GAP, a + a * CELL_GAP
    n_cols, n_rows = len(P_VALUES), len(S0_VALUES)
    data_w, data_h = n_cols * col_w, n_rows * row_h

    w = WIDTH_MM[width]
    ax_w = w - MARGIN_MM["left"] - MARGIN_MM["right"]
    ax_h = ax_w * data_h / data_w
    h = MARGIN_MM["bottom"] + LEGEND_MM + ax_h + MARGIN_MM["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([MARGIN_MM["left"] / w, (MARGIN_MM["bottom"] + LEGEND_MM) / h, ax_w / w, ax_h / h])

    for i, p in enumerate(P_VALUES):
        for j, s0 in enumerate(S0_VALUES):
            cell = runs.get((round(p, 6), round(s0, 6)), {})
            x0, y0 = i * col_w + a * CELL_GAP / 2, j * row_h + a * CELL_GAP / 2
            for r in range(REPLICATES):
                outcome = cell.get(r)
                face = COLOURS.get(outcome, "none")
                edge = SQUARE_EDGE if outcome else MISSING_EDGE
                ax.add_patch(Rectangle((x0 + r * step, y0), a, a, facecolor=face, edgecolor=edge, lw=0.3))

    band = P_VALUES.index(P_BAND) * col_w
    ax.add_patch(Rectangle((band, 0), col_w, data_h, facecolor=BAND_COLOUR, edgecolor="none", zorder=0))
    ax.text(band + col_w / 2, data_h + a * 0.25, "$p = 1$", ha="center", va="bottom", fontsize=FONT_SIZE)

    ax.set_xlim(0, data_w); ax.set_ylim(0, data_h)
    ax.set_xticks([(i + 0.5) * col_w for i in range(n_cols)], [f"{p:.2f}" for p in P_VALUES])
    ax.set_yticks([(j + 0.5) * row_h for j in range(n_rows)], [S0_LABELS.get(s, f"{s:g}") for s in S0_VALUES])
    ax.tick_params(length=0, pad=2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel(r"Benefit interaction, $p$", labelpad=2)
    ax.set_ylabel("Starting allocation", labelpad=3)

    handles = [Patch(facecolor=c, edgecolor=SQUARE_EDGE, lw=0.3, label=n) for n, c in COLOURS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
               handlelength=1.0, handleheight=1.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=DPI_PREVIEW)
    plt.close(fig)
    print(f"saved {out}.pdf\nsaved {out}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="outcome grid figure from classify_outcomes.py's CSV")
    ap.add_argument("csv", help="outcome_classification.csv")
    ap.add_argument("--width", choices=list(WIDTH_MM), default="single", help="single: 85 mm, double: 174 mm")
    ap.add_argument("--out", help="output path without extension (default: outcome_grid next to the CSV)")
    args = ap.parse_args()

    runs = read(args.csv)
    print("count of each outcome per (p, s0):")
    print(f"  {'p':>5s} {'s0':>5s}  " + "  ".join(f"{o:>18s}" for o in COLOURS) + f"  {'not run':>8s}")
    for s0 in S0_VALUES:
        for p in P_VALUES:
            cell = runs.get((round(p, 6), round(s0, 6)), {})
            counts = [list(cell.values()).count(o) for o in COLOURS]
            print(f"  {p:5g} {s0:5g}  " + "  ".join(f"{c:18d}" for c in counts) + f"  {REPLICATES - len(cell):8d}")
    unknown = {o for cell in runs.values() for o in cell.values()} - set(COLOURS)
    if unknown:
        print(f"WARNING: outcomes not in COLOURS, drawn as missing: {sorted(unknown)}")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.csv)),
                                   "outcome_grid" + ("_double" if args.width == "double" else ""))
    figure(runs, out, args.width)
