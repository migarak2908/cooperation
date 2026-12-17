"""Paper figure: the OSS start grid (paper/run_oss_start_grid.py), p as columns and the starting allocation s0 as
rows (equal heights, s0 = 0 at the bottom), each block coloured by the percentage of runs ending in division
of labour ("division of labour" and "division of labour + generalists" together), on a sequential scale from
light (0%) to dark (100%) with a colour bar. The control column p = 1.05 stands apart. Dashed line at
p = (2q + 1)/3, where q = (3p - 1)/2; dotted line at p = 1. A (p, s0) with no runs is drawn as an outline.
Same style and size as paper/make_outcome_grid.py. Plots the CSV only. Saves oss_start_grid[_double].pdf
(vector, fonts embedded) and .png next to the CSV.

Usage:  python paper/plot_oss_start_grid.py DIR/oss_start_grid.csv
        python paper/plot_oss_start_grid.py DIR/oss_start_grid.csv --width double
"""

import argparse
import csv
import os

import matplotlib as mpl
from matplotlib.patches import Rectangle

from run_oss_start_grid import P_VALUES, Q, S0_VALUES
from style import MM, plt, use_font

# ---------- settings ----------
WIDTH_MM = {"single": 85, "double": 174}
MARGIN_MM = dict(left=21, right=16, top=2, bottom=7)  # around the grid (right: the colour bar and its label)
COLOURBAR_MM = dict(gap=2.5, width=2.5)             # the colour bar's distance from the grid and its width
FONT_SIZE = 7                                       # every text in the figure (pt)
LINE_WIDTH = 0.6                                    # outlines and lines (pt)
S0_LABELS = {0: "0 (balanced)", 1: "1 (wall)"}
P_TICKS = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05]
BLOCK_ASPECT = 1.8                                  # block height / block width
BLOCK_GAP = 0.14                                    # gap between blocks, as a fraction of a block's width
CONTROL_GAP = 1.8                                   # extra space before the control column, in block widths
CMAP = "Oranges"                                    # sequential, light to dark (ColorBrewer, colour-blind safe)
MISSING_EDGE = "#b0b0b0"                            # outline of a (p, s0) with no runs
P_HALF = (2 * Q + 1) / 3                            # dashed line: q = (3p - 1)/2
P_ONE = 1.0                                         # dotted line
DPI_PREVIEW = 300


def read(path):
    """{(p, s0): % of runs ending in division of labour}."""
    with open(path) as fh:
        return {(round(float(r["p"]), 6), round(float(r["s0"]), 6)):
                100 * int(r["division_of_labour_all"]) / int(r["runs"]) for r in csv.DictReader(fh)}


def figure(pct, out, width):
    use_font(**{"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
                "ytick.labelsize": FONT_SIZE, "axes.linewidth": LINE_WIDTH})
    a, gap = 1.0, BLOCK_GAP
    b = a * BLOCK_ASPECT
    col_w, row_h = a + gap, b + gap
    main = [p for p in P_VALUES if p <= 1.0 + 1e-9]
    x_of = {p: (i + 0.5) * col_w for i, p in enumerate(main)}                       # column centres
    for i, p in enumerate(p for p in P_VALUES if p > 1.0 + 1e-9):
        x_of[p] = (len(main) + CONTROL_GAP + i + 0.5) * col_w
    data_w = max(x_of.values()) + col_w / 2
    data_h = len(S0_VALUES) * row_h

    w = WIDTH_MM[width]
    ax_w = w - MARGIN_MM["left"] - MARGIN_MM["right"]
    ax_h = ax_w * data_h / data_w
    h = MARGIN_MM["bottom"] + ax_h + MARGIN_MM["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([MARGIN_MM["left"] / w, MARGIN_MM["bottom"] / h, ax_w / w, ax_h / h])
    cmap, norm = mpl.colormaps[CMAP], mpl.colors.Normalize(0, 100)

    for p in P_VALUES:
        for j, s0 in enumerate(S0_VALUES):
            x0, y0 = x_of[p] - a / 2, j * row_h + gap / 2
            v = pct.get((round(p, 6), round(s0, 6)))
            if v is None:
                ax.add_patch(Rectangle((x0, y0), a, b, facecolor="none", edgecolor=MISSING_EDGE, lw=LINE_WIDTH))
            else:
                ax.add_patch(Rectangle((x0, y0), a, b, facecolor=cmap(norm(v)), edgecolor="none"))

    def x_at(p):                                     # position of any p in [0.80, 1.00] along the columns
        return x_of[main[0]] + (p - main[0]) / (main[1] - main[0]) * col_w
    ax.axvline(x_at(P_HALF), color="black", lw=LINE_WIDTH, ls=(0, (3, 2)))
    ax.axvline(x_at(P_ONE), color="black", lw=LINE_WIDTH, ls=(0, (1, 1.5)))

    ax.set_xlim(0, data_w); ax.set_ylim(0, data_h)
    ax.set_xticks([x_of[p] for p in P_TICKS], [f"{p:.2f}" for p in P_TICKS])
    ax.set_yticks([(j + 0.5) * row_h for j in range(len(S0_VALUES))],
                  [S0_LABELS.get(s, f"{s:g}") for s in S0_VALUES])
    ax.tick_params(length=0, pad=2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel(r"Benefit interaction, $p$", labelpad=2)
    ax.set_ylabel("Starting allocation", labelpad=3)

    left = (MARGIN_MM["left"] + ax_w + COLOURBAR_MM["gap"]) / w
    cax = fig.add_axes([left, MARGIN_MM["bottom"] / h, COLOURBAR_MM["width"] / w, ax_h / h])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 25, 50, 75, 100])
    bar.set_label("Division of labour (% of runs)", labelpad=3)
    bar.outline.set_linewidth(LINE_WIDTH)
    cax.tick_params(length=2, width=LINE_WIDTH, pad=1.5)

    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=DPI_PREVIEW)
    plt.close(fig)
    print(f"figure: {w} x {h:.0f} mm")
    print(f"saved {out}.pdf\nsaved {out}.png")


def main():
    ap = argparse.ArgumentParser(description="OSS start-grid figure from run_oss_start_grid.py's CSV")
    ap.add_argument("csv", help="oss_start_grid.csv")
    ap.add_argument("--width", choices=list(WIDTH_MM), default="single", help="single: 85 mm, double: 174 mm")
    args = ap.parse_args()

    pct = read(args.csv)
    missing = [(p, s0) for s0 in S0_VALUES for p in P_VALUES if (round(p, 6), round(s0, 6)) not in pct]
    print(f"{len(pct)} cells with runs, {len(missing)} without (drawn as outlines)")
    print(f"dashed line at p = (2q + 1)/3 = {P_HALF:.4f}; dotted line at p = {P_ONE:g}")
    folder = os.path.dirname(os.path.abspath(args.csv))
    figure(pct, os.path.join(folder, "oss_start_grid" + ("_double" if args.width == "double" else "")), args.width)


if __name__ == "__main__":
    main()
