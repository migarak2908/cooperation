# Journal figure: the (p, q) plane of a p_q_near_one results file, every cell coloured by the engine's
# outcome (coop.analysis.specialisation.pq_outcome), exactly as classified: nothing masked or smoothed.
# Lines q = p (dashed) and q = (p + 1)/2 (solid). Categories no cell uses are left out of the legend.
# Drawn at printed size: 85 mm (single column) or, with --width double, 174 mm with this as panel a on
# the left and the right half left empty for panel b. Plots saved data only; runs no simulation.
# Needs a results file made after the engine started recording first_branch.
# Saves pq_outcomes_<tag>[_double].pdf (vector, fonts embedded, colour grid rasterised) and a .png
# preview next to the results file. Prints the parameters for the caption.
#
# Usage:  python paper/pq_outcomes.py RESULTS.npz
#         python paper/pq_outcomes.py RESULTS.npz --width double --slice          (slice line at p = 0.85)
#         python paper/pq_outcomes.py RESULTS.npz --slice 0.9 --letter --panel b2=1.5 --start 0

import argparse
import os
import sys

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import plt
from pq_specialisation import choose_panel
from coop.analysis import results, specialisation

# ---------- settings ----------
MM = 1 / 25.4                                       # inches per mm
WIDTH_MM = {"single": 85, "double": 174}
AXES_MM = 66                                        # side of the (square) axes
MARGIN_MM = dict(left=13, bottom=10, top=4)         # around the axes; the rest of the width is to the right
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]   # first one installed is used, for mathtext too
FONT_SIZE = 7                                       # ticks, axis labels, legend, line labels (pt)
LETTER_SIZE = 8                                     # bold panel letter (pt)
LINE_WIDTH = 0.8                                    # q = p, q = (p + 1)/2, slice line (pt)
FRAME_WIDTH = 0.75                                  # axes frame and ticks (pt)
TICKS = [0.8, 0.9, 1.0, 1.1, 1.2]
DPI = 600                                           # the rasterised colour grid in the PDF
PREVIEW_DPI = 300
SLICE_P = 0.85                                      # default p of panel b's slice (--slice)
SLICE_STYLE = dict(color="black", lw=LINE_WIDTH, ls=(0, (1, 1.5)))

# one colour per category of specialisation.PQ_OUTCOMES; the light orange is lightened from #f2b48c
# (same hue) so it stays apart from generalists and "not reached" in greyscale (L* 69 / 83 / 95)
COLOURS = {"generalists": "#7fb3a6",
           "division of labour": "#d9531e",
           "division of labour + generalist": "#f5c6a7",
           "other": "#d4d4d4",
           "x* not reached": "#f4f1e8"}
LEGEND_NAMES = {"division of labour + generalist": "division of labour + generalists",
                "x* not reached": "balanced singular strategy\nnot reached"}
PATCH_EDGE = "#7a7a7a"                              # outline of the legend swatches

# line labels: (p where the label sits, offset below the line in q, text)
LINE_LABELS = [(1.135, -0.012, "$q = p$", lambda p: p),
               (1.120, -0.012, "$q = (p+1)/2$", lambda p: (p + 1) / 2)]


def use_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE,
        "axes.linewidth": FRAME_WIDTH, "xtick.major.width": FRAME_WIDTH, "ytick.major.width": FRAME_WIDTH,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI})
    return font


def edges(v):
    # cell edges of an evenly spaced axis: halfway between neighbours, half a step beyond the ends
    v = np.asarray(v, float)
    mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def draw(ax, cat, p, q, used, slice_p=None):
    names = specialisation.PQ_OUTCOMES
    k = len(names)
    cmap = ListedColormap([COLOURS[n] for n in names])
    pe, qe = edges(p), edges(q)
    ax.pcolormesh(pe, qe, cat, cmap=cmap, norm=BoundaryNorm(np.arange(k + 1) - 0.5, k), shading="flat",
                  rasterized=True, linewidth=0, antialiased=False)

    line = np.linspace(pe[0], pe[-1], 200)
    ax.plot(line, line, color="black", lw=LINE_WIDTH, ls=(0, (4, 2)))
    ax.plot(line, (line + 1) / 2, color="black", lw=LINE_WIDTH)
    for p0, dq, text, f in LINE_LABELS:
        slope = (f(p0 + 1e-3) - f(p0)) / 1e-3
        ax.text(p0, f(p0) + dq, text, fontsize=FONT_SIZE, ha="center", va="top",
                rotation=np.degrees(np.arctan(slope)), rotation_mode="anchor")
    if slice_p is not None:
        ax.axvline(slice_p, **SLICE_STYLE)

    # limits at the first and last grid values, so the corner ticks sit on the corners; the outermost
    # cells (centred on those values) show half their width, every cell still at its (p, q)
    ax.set_xlim(p[0], p[-1]); ax.set_ylim(q[0], q[-1])
    ax.set_xticks(TICKS); ax.set_yticks(TICKS)
    # ticks on the bottom and left only, pointing out: inward ticks at 0.8 sit half a cell from the
    # corner and form a small arrowhead with the end of the q = p line
    ax.tick_params(top=False, right=False, direction="out", length=2.5)
    ax.set_xlabel(r"Benefit interaction, $p$")
    ax.set_ylabel(r"Cost interaction, $q$")

    handles = [Patch(facecolor=COLOURS[names[c]], edgecolor=PATCH_EDGE, lw=0.4,
                     label=LEGEND_NAMES.get(names[c], names[c])) for c in used]
    return ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 0), borderaxespad=0.6,
                     frameon=False, handlelength=1.1, handleheight=1.1, handletextpad=0.5, labelspacing=0.45)


def check_overlaps(fig, ax, legend, cat, p, q):
    # warn if the legend covers any cell that isn't "x* not reached", or a line or line label
    fig.canvas.draw()
    to_data = ax.transData.inverted()
    (p0, q0), (p1, q1) = to_data.transform(legend.get_window_extent().get_points())
    pe, qe = edges(p), edges(q)
    cols = (pe[1:] > p0) & (pe[:-1] < p1)
    rows = (qe[1:] > q0) & (qe[:-1] < q1)
    under = cat[np.ix_(rows, cols)]
    problems = []
    if np.any(under != specialisation.PQ_OUTCOMES.index("x* not reached")):
        problems.append("the legend covers cells of other categories")
    if q1 > p0 or q1 > (p0 + 1) / 2:
        problems.append("the legend reaches above q = p or q = (p+1)/2")
    box = legend.get_window_extent()
    for t in ax.texts:
        if box.overlaps(t.get_window_extent()):
            problems.append(f"the legend overlaps the label {t.get_text()}")
    for msg in problems:
        print(f"WARNING: {msg}: move it (LINE_LABELS / legend placement at the top of the script)")


def figure(cat, p, q, used, filename, width, slice_p, letter):
    use_font()
    w = WIDTH_MM[width]
    h = MARGIN_MM["bottom"] + AXES_MM + MARGIN_MM["top"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([MARGIN_MM["left"] / w, MARGIN_MM["bottom"] / h, AXES_MM / w, AXES_MM / h])
    legend = draw(ax, cat, p, q, used, slice_p)
    if letter:
        fig.text(1 / w, 1 - 1 / h, "a", fontsize=LETTER_SIZE, fontweight="bold", ha="left", va="top")
    check_overlaps(fig, ax, legend, cat, p, q)
    fig.savefig(f"{filename}.pdf", dpi=DPI)
    fig.savefig(f"{filename}.png", dpi=PREVIEW_DPI)
    plt.close(fig)
    print(f"saved {filename}.pdf\nsaved {filename}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="results file from run_simulation.py (p_q_near_one sweep)")
    parser.add_argument("--panel", metavar="NAME=V[,NAME=V]", default="",
                        help="the (b1', b2') panel to plot, e.g. b2=1.5 (needed if the file has several)")
    parser.add_argument("--start", type=int, default=0, help="which start's runs to plot (index into the starts)")
    parser.add_argument("--width", choices=list(WIDTH_MM), default="single",
                        help="single: 85 mm; double: 174 mm with this as panel a and room for panel b")
    parser.add_argument("--slice", nargs="?", type=float, const=SLICE_P, default=None, metavar="P",
                        help=f"dotted vertical line at p (default {SLICE_P}) marking panel b's slice")
    parser.add_argument("--letter", action="store_true", help="panel letter a (always on with --width double)")
    args = parser.parse_args()

    r = results.load(args.results)
    if r["grid_names"] != ["q", "p"]:
        raise SystemExit(f"needs a (p, q) grid; this file's grid is {r['grid_names']}")
    r = results.keep_starts(r, [args.start]) if len(r["starts"]) > 1 else r
    wanted = {k: float(v) for k, v in (item.split("=") for item in args.panel.split(",") if item)}
    i, j = choose_panel(r, wanted)
    cat = specialisation.pq_outcome(r)[0, i, j]
    capped = r["status"][0, i, j] == 2
    q, p = (np.asarray(a, float) for a in r["grid_axes"])

    names = specialisation.PQ_OUTCOMES
    used = [c for c in range(len(names)) if np.any(cat == c)]
    removed = [names[c] for c in range(len(names)) if c not in used]
    print("categories (cells, of which capped at max_steps):")
    for c in used:
        print(f"  {names[c]:32s} {int((cat == c).sum()):6d}  ({int((capped & (cat == c)).sum())})")
    print("removed from the legend (no cells): " + (", ".join(removed) if removed else "none"))

    (a, b), (a_values, b_values) = r["panel_names"], r["panel_values"]
    params = {a: a_values[i], b: b_values[j]}
    x_star = specialisation.x_star(r)[i, j].flat[0]
    print("\nfor the caption:")
    print(f"  b1' = {params.get('b1', float('nan')):g}, b2' = {params.get('b2', float('nan')):g}, "
          f"x* = {x_star:.4g}")
    print(f"  start ({r['starts'][0][0]:g}, {r['starts'][0][1]:g}); p and q from {p[0]:g} to {p[-1]:g}, "
          f"{len(p)} x {len(q)} grid")
    print(f"  x_max = {r['x_max']:g}, x_min = {r['x_min']:g}, tol = {r['settings']['tol']}, "
          f"max_steps = {r['max_steps']}; {int(capped.sum())} runs capped")
    if args.slice is not None:
        print(f"  dotted line: p = {args.slice:g} (panel b)")
    print()

    tag = r["tag"] + ("_double" if args.width == "double" else "")
    out = os.path.join(os.path.dirname(os.path.abspath(args.results)), f"pq_outcomes_{tag}")
    figure(cat, p, q, used, out, args.width, args.slice, args.letter or args.width == "double")
