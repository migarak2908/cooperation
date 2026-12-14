# Paper figure of the basin-of-attraction maps, drawn from what paper/basin_maps.py saves:
# basin_maps_settings.json and one basin_maps_<panel>.csv per panel. Computes nothing new.
#   2 x 2 panels (rows b1', b2'; columns p, q), each start a cell coloured by its end-point label, the
#   diagonal as a thin dashed line; no markers.
# Also writes basin_maps_caption.txt (facts only, with every distinct end point per panel) and prints a
# colour-vision check of the palette
# (greyscale lightness and Machado et al. 2009 protan/deutan/tritan simulations, CIELAB distances).
#
# Usage:  python paper/plot_basin_maps.py                      (reads and writes paper/figures)
#         python paper/plot_basin_maps.py --dir DIR [--out-dir OUT]

import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# ---------- settings ----------
MM = 1 / 25.4
WIDTH_MM = 180
MARGIN_MM = dict(left=39, right=3, top=7, row_gap=7, col_gap=5, bottom=11, legend=11)    # left: one-line row labels
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]   # first one installed is used, for mathtext too
FONT_SIZE = 8
TICK_SIZE = 7
FRAME_WIDTH = 0.6
TICKS = [0, 0.25, 0.5]
LABELS = ["x*", "one good", "zero", "full investment", "other"]     # as paper/basin_maps.py's labels
COLOURS = {"x*": "#8cc0b2",                         # teal,   L* 74
           "one good": "#d9531e",                   # orange, L* 53
           "zero": "#f3eee2",                       # cream,  L* 94
           "full investment": "#1d3557",            # navy,   L* 22
           "other": "#b39ddb"}                      # lilac (only if it occurs)
LEGEND_TITLE = "Converges to"
LEGEND_NAMES = {"x*": "Balanced singular point", "one good": "One good", "zero": "No investment",
                "full investment": "Maximum investment", "other": "Other"}
PRIME = r"\mathrm{′}"                          # the font's own prime glyph: mathtext's ' is a tiny raised tick
DIAGONAL_STYLE = dict(color="#808080", lw=0.5, ls=(0, (3, 2)))
MERGE = 0.005                                       # caption: end points closer than this are one end point
LETTERS = "abcd"


# ---------- colour check ----------

def _lin(c):
    c = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(rgb):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    X, Y, Z = M @ rgb / np.array([0.95047, 1, 1.08883])
    f = lambda t: np.cbrt(t) if t > 0.008856 else 7.787 * t + 16 / 116
    return np.array([116 * f(Y) - 16, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z))])


CVD = {"protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
       "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
       "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}


def lightness(c):
    return _lab(_lin(c))[0]


def colour_check(labels):
    print("colour check (CIELAB; Machado et al. 2009 simulations, severity 1):")
    for l in labels:
        print(f"  {l:16s} {COLOURS[l]}  L* {lightness(COLOURS[l]):5.1f}")
    worst = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ca, cb = _lin(COLOURS[a]), _lin(COLOURS[b])
            d = {"greyscale dL*": abs(_lab(ca)[0] - _lab(cb)[0])}
            for n, M in CVD.items():
                d[f"{n} dE"] = np.linalg.norm(_lab(np.clip(np.array(M) @ ca, 0, 1)) - _lab(np.clip(np.array(M) @ cb, 0, 1)))
            print(f"  {a:16s} vs {b:16s} " + "  ".join(f"{k} {v:5.1f}" for k, v in d.items()))
            for k, v in d.items():
                worst[k] = min(worst.get(k, np.inf), v)
    print("  smallest: " + ", ".join(f"{k} {v:.1f}" for k, v in worst.items()))


# ---------- data ----------

def read_panel(path):
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) for r in rows])
    return dict(start=np.c_[f("start_x1"), f("start_x2")], end=np.c_[f("end_x1"), f("end_x2")],
                label=np.array([r["label"] for r in rows]), stopped=f("stopped").astype(bool),
                diagonal=f("on_diagonal").astype(bool))


def end_points(ends, labels, diagonal):
    # distinct end points: ends merged within MERGE (greedy); [(mean position, label, count, count from
    # diagonal starts)] in order of first appearance
    groups = []
    for e, l, d in zip(ends, labels, diagonal):
        for g in groups:
            if g["label"] == l and np.abs(np.mean(g["ends"], axis=0) - e).max() < MERGE:
                g["ends"].append(e); g["diagonal"] += int(d)
                break
        else:
            groups.append(dict(ends=[e], label=l, diagonal=int(d)))
    return [(np.mean(g["ends"], axis=0), g["label"], len(g["ends"]), g["diagonal"]) for g in groups]


# ---------- figure ----------

def use_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE, "legend.fontsize": FONT_SIZE,
        "axes.linewidth": FRAME_WIDTH, "xtick.major.width": FRAME_WIDTH, "ytick.major.width": FRAME_WIDTH,
        "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "ps.fonttype": 42})


def edges(v):
    mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def draw_panel(ax, d, x_star, x_max, used_labels):
    axis = np.unique(d["start"][:, 0])
    n = len(axis)
    idx = {v: k for k, v in enumerate(axis)}
    grid = np.full((n, n), -1)
    for (x1, x2), l in zip(d["start"], d["label"]):
        grid[idx[x2], idx[x1]] = LABELS.index(l)
    cmap = ListedColormap([COLOURS[l] for l in LABELS])
    e = edges(axis)
    ax.pcolormesh(e, e, np.ma.masked_less(grid, 0), cmap=cmap,
                  norm=BoundaryNorm(np.arange(len(LABELS) + 1) - 0.5, len(LABELS)),
                  shading="flat", rasterized=True, antialiased=False, linewidth=0)
    ax.plot([0, x_max], [0, x_max], zorder=3, **DIAGONAL_STYLE)

    ax.set_xlim(0, x_max); ax.set_ylim(0, x_max); ax.set_aspect("equal")
    ax.set_xticks(TICKS); ax.set_yticks(TICKS)
    ax.set_xticklabels([f"{t:g}" for t in TICKS]); ax.set_yticklabels([f"{t:g}" for t in TICKS])
    ax.tick_params(length=2.5, pad=1.5)
    for side in ax.spines.values():
        side.set_color("black")
    used_labels.update(d["label"])


def figure(settings, data, out):
    use_font()
    rows, cols = settings["rows"], settings["columns"]
    x_star, x_max = settings["x_star"], settings["engine"]["x_max"]
    m = MARGIN_MM
    side = (WIDTH_MM - m["left"] - m["right"] - m["col_gap"]) / 2
    height = m["top"] + 2 * side + m["row_gap"] + m["bottom"] + m["legend"]
    fig = plt.figure(figsize=(WIDTH_MM * MM, height * MM))

    used = set()
    axes = {}
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            x0 = m["left"] + j * (side + m["col_gap"])
            y0 = m["bottom"] + m["legend"] + (1 - i) * (side + m["row_gap"])
            ax = fig.add_axes([x0 / WIDTH_MM, y0 / height, side / WIDTH_MM, side / height])
            axes[i, j] = ax
            d = data[i, j]
            draw_panel(ax, d, x_star, x_max, used)
            if i == 0:
                ax.set_title(rf"$p = {col['p']:g},\ q = {col['q']:g}$", pad=4)
            if i == 1:
                ax.set_xlabel(r"Initial investment in good 1, $x_1$", labelpad=2)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(r"Initial investment in good 2, $x_2$", labelpad=2)
            else:
                ax.tick_params(labelleft=False)
            ax.text(-0.07, 1.015, f"({LETTERS[2 * i + j]})", transform=ax.transAxes, ha="right", va="bottom",
                    fontweight="bold")
        # row label: horizontal, left of the row
        y_mid = (m["bottom"] + m["legend"] + (1 - i) * (side + m["row_gap"]) + side / 2) / height
        fig.text(1.5 / WIDTH_MM, y_mid, rf"$b{PRIME}_1 = {row['b1']:g},\ b{PRIME}_2 = {row['b2']:g}$", ha="left", va="center")

    labels = [l for l in LABELS if l in used]
    handles = [Patch(facecolor=COLOURS[l], edgecolor="#7a7a7a", lw=0.3, label=LEGEND_NAMES[l]) for l in labels]
    fig.legend(handles=handles, title=LEGEND_TITLE, title_fontsize=FONT_SIZE, ncol=len(handles), loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False, handlelength=1.3, handleheight=1.1, handletextpad=0.4,
               columnspacing=1.5, borderaxespad=0.2)

    fig.savefig(f"{out}.pdf", dpi=600)
    fig.savefig(f"{out}.png", dpi=300)
    plt.close(fig)
    print(f"figure: {WIDTH_MM} x {height:.0f} mm")
    print(f"saved {out}.pdf\nsaved {out}.png")
    return labels


# ---------- caption ----------

def caption(settings, data):
    eng, rows, cols = settings["engine"], settings["rows"], settings["columns"]
    n = settings["n"]
    dt = eng["time_step"]
    lines = [
        "Model: quadratic two-good snowdrift payoff P(y, x) = B(F(x1 + y1, x2 + y2)) - C(G(y1, y2)), with "
        "B(z) = b1' z - b2' z^2 held at its maximum beyond its peak (flat benefit), C(z) = z - z^2, F and G "
        "generalised means with exponents p and q, and investment in each good between 0 and "
        f"z_max = {eng['x_max']:g}. The balanced singular point x* = (b1' - 1) / (2 (2 b2' - 1)) = "
        f"{settings['x_star']:g} in all panels.",
        "Panels: " + "; ".join(f"({LETTERS[2 * i + j]}) b1' = {r['b1']:g}, b2' = {r['b2']:g}, p = {c['p']:g}, "
                               f"q = {c['q']:g}" for i, r in enumerate(rows) for j, c in enumerate(cols)) + ".",
        f"Starts: a {n} x {n} grid of initial strategies (x1, x2), each coordinate evenly spaced from "
        f"{settings['start_lo']:g} to {settings['start_hi']:g}; one deterministic run per start.",
        "Dynamics: monomorphic gradient dynamics of a single group on the adaptive-dynamics engine, with "
        f"splitting and saddle pushes switched off (lam_min = {eng['lam_min']:g}, saddle_tol = {eng['saddle_tol']:g}); "
        f"fixed time step {dt:g}; investments kept within [x_min, z_max] with x_min = {eng['x_min']:g}; a run "
        f"stops when its selection gradient (ignoring goods pushed against a bound) is below {eng['tol']:g}, or "
        f"after {eng['max_steps']} steps.",
        "Runs that reached the step limit: " + "; ".join(
            f"({LETTERS[2 * i + j]}) {int((~data[i, j]['stopped']).sum())}" for i in range(len(rows)) for j in range(len(cols))) + ".",
        "Colours show where the monomorphic dynamics converge from each start, without branching. "
        "Starts exactly on the diagonal remain on it by symmetry. The dashed line is the diagonal x1 = x2.",
        "Distinct end points (merged within " + f"{MERGE:g}" + "; number of starts reaching each, of which on the diagonal):",
    ]
    for i in range(len(rows)):
        for j in range(len(cols)):
            d = data[i, j]
            pts = end_points(d["end"], d["label"], d["diagonal"])
            lines.append(f"({LETTERS[2 * i + j]}) " + "; ".join(
                f"({e[0]:.3f}, {e[1]:.3f}) {l}, {n} starts ({k} on the diagonal)" for e, l, n, k in pts) + ".")
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="draw the basin maps from paper/basin_maps.py's CSVs")
    ap.add_argument("--dir", default=os.path.join(here, "figures"), help="folder with basin_maps_settings.json and the CSVs")
    ap.add_argument("--out-dir", default=None, help="where to save the figure and caption (default: --dir)")
    args = ap.parse_args()
    out_dir = args.out_dir or args.dir
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(args.dir, "basin_maps_settings.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run paper/basin_maps.py first (it writes the settings and the CSVs)")
    settings = json.load(open(path))
    data = {}
    for k, panel in enumerate(settings["panels"]):
        i, j = divmod(k, len(settings["columns"]))
        data[i, j] = read_panel(os.path.join(args.dir, panel["csv"]))
        unknown = set(data[i, j]["label"]) - set(LABELS)
        if unknown:
            raise SystemExit(f"{panel['csv']}: labels not in LABELS: {sorted(unknown)}")

    labels = figure(settings, data, os.path.join(out_dir, "basin_maps"))
    print("legend labels: " + ", ".join(labels))
    colour_check(labels)
    cap = os.path.join(out_dir, "basin_maps_caption.txt")
    open(cap, "w").write(caption(settings, data))
    print(f"saved {cap}")
