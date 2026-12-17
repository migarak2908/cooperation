"""Paper figure: the OSS start grid (paper/run_oss_start_grid.py), p as columns and the starting allocation s0 as
rows (equal heights, s0 = 0 at the bottom), each block coloured by the percentage of runs ending in division
of labour ("division of labour" and "division of labour + generalists" together), on a sequential scale from
light (0%) to dark (100%) with a colour bar. The control column p = 1.05 stands apart. Dashed line at
p = (2q + 1)/3, where q = (3p - 1)/2; dotted line at p = 1. A (p, s0) with no runs is drawn as an outline.
Same style and size as paper/make_outcome_grid.py. Plots the CSV only. Saves oss_start_grid[_double].pdf
(vector, fonts embedded) and .png next to the CSV.

With --fine (the CSV of run_oss_start_grid.py --fine): drawn like paper/pq_outcomes.py instead, a continuous
image (colour grid rasterised inside the vector PDF) with s0 on a linear axis from 0 to 1, the same colour
scale, the colour bar below; 85 mm wide with pq_outcomes.py's fonts. Cells with no runs are left blank.
Saves oss_start_grid_fine.pdf and .png.

Usage:  python paper/plot_oss_start_grid.py DIR/oss_start_grid.csv
        python paper/plot_oss_start_grid.py DIR/oss_start_grid.csv --width double
        python paper/plot_oss_start_grid.py DIR/oss_start_grid_fine.csv --fine
        python paper/plot_oss_start_grid.py DIR/oss_start_grid_fine.csv --fine --p-range 0.84 0.92 --s0-range 0 0.1
                (zoomed in on part of the grid: saves oss_start_grid_fine_p0.84-0.92_s0-0.1.pdf/.png)
"""

import argparse
import csv
import os

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Rectangle

import pq_outcomes
from run_oss_start_grid import GRIDS, P_VALUES, Q, S0_VALUES
from style import MM, edges, plt, use_font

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

# --fine: continuous image, sizes and fonts from pq_outcomes.py; the colour bar runs along the bottom
FINE_WIDTH_MM = 85
FINE_AXES_MM = 59                                   # side of the square axes
FINE_MARGIN_MM = dict(left=23, bottom=25, top=4)    # bottom: tick labels, axis label and the colour bar
FINE_COLOURBAR_MM = dict(below=14, height=2.2)      # the colour bar's top, below the axes; its height
FINE_P_TICKS = [0.80, 0.85, 0.90, 0.95, 1.00]
FINE_S0_TICKS = [0, 0.25, 0.5, 0.75, 1]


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


def fine_figure(pct, grid, out, p_range=None, s0_range=None):
    fs, lw = pq_outcomes.FONT_SIZE, pq_outcomes.FRAME_WIDTH
    use_font(**{"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs,
                "axes.linewidth": lw, "xtick.major.width": lw, "ytick.major.width": lw,
                "savefig.dpi": pq_outcomes.DPI})
    inside = lambda v, r: r is None or r[0] - 1e-9 <= v <= r[1] + 1e-9
    p = np.array([x for x in grid.p if inside(x, p_range)])
    s0 = np.array([v for v in grid.s0 if inside(v, s0_range)])
    if len(p) < 2 or len(s0) < 2:
        raise SystemExit("--p-range / --s0-range: need at least two grid values along each axis")
    values = np.full((len(s0), len(p)), np.nan)                     # rows s0, columns p; NaN: no runs (blank)
    for i, v in enumerate(s0):
        for j, x in enumerate(p):
            values[i, j] = pct.get((round(x, 6), round(v, 6)), np.nan)

    w, m, a = FINE_WIDTH_MM, FINE_MARGIN_MM, FINE_AXES_MM
    h = m["bottom"] + a + m["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([m["left"] / w, m["bottom"] / h, a / w, a / h])
    cmap, norm = mpl.colormaps[CMAP], mpl.colors.Normalize(0, 100)
    ax.pcolormesh(edges(p), edges(s0), np.ma.masked_invalid(values), cmap=cmap, norm=norm, shading="flat",
                  rasterized=True, linewidth=0, antialiased=False)
    ax.axvline(P_HALF, color="black", lw=pq_outcomes.LINE_WIDTH, ls=(0, (4, 2)))
    ax.axvline(P_ONE, color="black", lw=pq_outcomes.LINE_WIDTH, ls=(0, (1, 1.5)))

    # limits at the first and last grid values, as in pq_outcomes.py (the corner ticks sit on the corners)
    ax.set_xlim(p[0], p[-1]); ax.set_ylim(s0[0], s0[-1])
    if p_range is None:
        ax.set_xticks(FINE_P_TICKS, [f"{x:.2f}" for x in FINE_P_TICKS])
    if s0_range is None:
        ax.set_yticks(FINE_S0_TICKS, [S0_LABELS.get(v, f"{v:g}") for v in FINE_S0_TICKS])
    else:                                            # automatic ticks; 0 and 1 keep their names
        ticks = [t for t in ax.get_yticks() if s0[0] - 1e-9 <= t <= s0[-1] + 1e-9]
        ax.set_yticks(ticks, [S0_LABELS.get(round(t, 9), f"{t:g}") for t in ticks])
    ax.tick_params(top=False, right=False, direction="out", length=2.5)
    ax.set_xlabel(r"Benefit interaction, $p$")
    ax.set_ylabel("Starting allocation")

    cb = FINE_COLOURBAR_MM
    cax = fig.add_axes([m["left"] / w, (m["bottom"] - cb["below"] - cb["height"]) / h, a / w, cb["height"] / h])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                       ticks=[0, 25, 50, 75, 100])
    bar.set_label("Division of labour (% of runs)", labelpad=2)
    bar.outline.set_linewidth(lw)
    cax.tick_params(length=2, width=lw, pad=1.5)

    fig.savefig(f"{out}.pdf", dpi=pq_outcomes.DPI)
    fig.savefig(f"{out}.png", dpi=pq_outcomes.PREVIEW_DPI)
    plt.close(fig)
    print(f"figure: {w} x {h:.0f} mm")
    print(f"saved {out}.pdf\nsaved {out}.png")


def main():
    ap = argparse.ArgumentParser(description="OSS start-grid figure from run_oss_start_grid.py's CSV")
    ap.add_argument("csv", help="oss_start_grid.csv")
    ap.add_argument("--width", choices=list(WIDTH_MM), default="single", help="single: 85 mm, double: 174 mm")
    ap.add_argument("--fine", action="store_true", help="the fine grid's CSV, drawn as a continuous image")
    ap.add_argument("--p-range", type=float, nargs=2, metavar=("LO", "HI"), help="--fine: show only these p")
    ap.add_argument("--s0-range", type=float, nargs=2, metavar=("LO", "HI"), help="--fine: show only these s0")
    args = ap.parse_args()

    pct = read(args.csv)
    folder = os.path.dirname(os.path.abspath(args.csv))
    if args.fine:
        grid = GRIDS["fine"]
        n_cells = len(grid.p) * len(grid.s0)
        print(f"{len(pct)} cells with runs, {n_cells - len(pct)} without (left blank)")
        print(f"dashed line at p = (2q + 1)/3 = {P_HALF:.4f}; dotted line at p = {P_ONE:g}")
        name = grid.name
        if args.p_range or args.s0_range:
            p_lo, p_hi = args.p_range or (grid.p[0], grid.p[-1])
            s_lo, s_hi = args.s0_range or (grid.s0[0], grid.s0[-1])
            name += f"_p{p_lo:g}-{p_hi:g}_s{s_lo:g}-{s_hi:g}"
        fine_figure(pct, grid, os.path.join(folder, name), args.p_range, args.s0_range)
        return
    missing = [(p, s0) for s0 in S0_VALUES for p in P_VALUES if (round(p, 6), round(s0, 6)) not in pct]
    print(f"{len(pct)} cells with runs, {len(missing)} without (drawn as outlines)")
    print(f"dashed line at p = (2q + 1)/3 = {P_HALF:.4f}; dotted line at p = {P_ONE:g}")
    figure(pct, os.path.join(folder, "oss_start_grid" + ("_double" if args.width == "double" else "")), args.width)


if __name__ == "__main__":
    main()
