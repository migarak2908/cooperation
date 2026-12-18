"""Paper figure (Section 3.3): the OSS outcomes on the (theta, b2') grid of paper/run_oss_glyphs.py, for one
start. Each grid point gets a small rectangle split left to right by the share of its runs ending in each
label, in the order and colours of LABELS in paper/oss_outcomes.py. theta runs from 45 to 405 degrees
(a full circle, both ends on q = p). Grey guide lines mark the inner allocation boundaries (theta = 206.57,
225, 386.57) and the total-investment boundaries (b2' = 0.5, 1); a strip
above shows the allocation stability type of each theta interval, a strip to the right the total-investment
type of each b2' interval. Below: a key for the strips, then a key for the outcomes that occur.
Plots saved data only. Saves oss_glyphs_s{s0}.pdf and .png next to the CSV.

Usage:  python paper/plot_oss_glyphs.py DIR/oss_glyphs_s0.csv
"""

import argparse
import csv
import os
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_outcomes import LABELS
from plot_basin_maps import PRIME
from run_oss_glyphs import B2_INTERVALS, THETA_HALF, THETA_HALF_2, THETA_INTERVALS
from style import MM, journal, plt, use_font

# ---------- settings ----------
WIDTH_MM = 174                                      # double column
AXES_MM = dict(left=11, width=150, height=62)       # main axes: left edge, width, height
STRIP_MM = 2.8                                      # thickness of the top and right strips
TOP_MM = 4                                          # above the top strip ("Allocation")
BELOW_MM = 9                                        # below the main axes: tick labels and axis label
KEY_ROW_MM = 3.2                                    # one row of either key
KEY_GAP_MM = 2                                      # between the two keys
FONT_SIZE = 7
SMALL_SIZE = 6                                      # "Allocation"
LINE_WIDTH = 0.6
GLYPH_WIDTH = 0.6                                   # of the smallest column spacing
GLYPH_HEIGHT = 0.55                                 # of the smallest row spacing
GLYPH_EDGE = dict(edgecolor="#333333", lw=0.4)
GUIDE = dict(color="#a6a6a6", lw=0.5, zorder=0)
STABILITY = {1: ("#E3DDEF", "Convergence stable, evolutionarily stable"),
             2: ("#F5E1B0", "Convergence stable, not evolutionarily stable"),
             3: ("#E4E4E4", "Neither convergence nor evolutionarily stable"),
             4: ("#CFE3F2", "Not convergence stable, evolutionarily stable")}
ALLOCATION_TYPES = [(45, THETA_HALF, 1), (THETA_HALF, 225, 2), (225, THETA_HALF_2, 3),
                    (THETA_HALF_2, 405, 4)]                                     # (theta lo, hi, type)
THETA_TICKS = {45: "45", 135: "135", 225: "225", 315: "315", 405: "45"}         # the axis is a circle
TOTAL_TYPES = [(1, 1.6, 1), (0.5, 1, 2), (0, 0.5, 3)]                           # (b2' lo, hi, type)
OUTCOME_COLUMNS = 2                                 # columns of the outcome key (3 overlap)


def read(path):
    """{(theta, b2'): {label: count}}."""
    points = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            counts = points.setdefault((float(r["theta"]), float(r["b2"])), {})
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    return points


def spacing(intervals):
    """Point spacing in the narrowest interval."""
    return min((hi - lo) / n for lo, hi, n in intervals)


def figure(points, used, out):
    journal()                                        # inward ticks on all sides; fonts as pq_outcomes.py:
    use_font(**{"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE,
                "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE, "axes.linewidth": LINE_WIDTH,
                "xtick.major.width": LINE_WIDTH, "ytick.major.width": LINE_WIDTH})
    n_key = len(STABILITY) + -(-len(used) // OUTCOME_COLUMNS)
    key_h = n_key * KEY_ROW_MM + KEY_GAP_MM
    bottom = key_h + BELOW_MM
    w, a = WIDTH_MM, AXES_MM
    h = bottom + a["height"] + STRIP_MM + TOP_MM
    fig = plt.figure(figsize=(w * MM, h * MM))
    box = lambda x, y, dx, dy: [x / w, y / h, dx / w, dy / h]
    ax = fig.add_axes(box(a["left"], bottom, a["width"], a["height"]))
    top = fig.add_axes(box(a["left"], bottom + a["height"], a["width"], STRIP_MM), sharex=ax)
    right = fig.add_axes(box(a["left"] + a["width"], bottom, STRIP_MM, a["height"]), sharey=ax)

    # glyphs: one rectangle per point, split by the share of each label (LABELS order)
    gw = GLYPH_WIDTH * spacing(THETA_INTERVALS)
    gh = GLYPH_HEIGHT * spacing(B2_INTERVALS)
    for (theta, b2), counts in points.items():
        total, x = sum(counts.values()), theta - gw / 2
        for label, colour in LABELS.items():
            if counts.get(label):
                dx = gw * counts[label] / total
                ax.add_patch(Rectangle((x, b2 - gh / 2), dx, gh, facecolor=colour, edgecolor="none"))
                x += dx
        ax.add_patch(Rectangle((theta - gw / 2, b2 - gh / 2), gw, gh, facecolor="none", **GLYPH_EDGE))
    for t in (THETA_HALF, 225, THETA_HALF_2):
        ax.axvline(t, **GUIDE)
    for b in (0.5, 1):
        ax.axhline(b, **GUIDE)
    ax.set_xlim(45, 405); ax.set_ylim(0, 1.6)
    ax.set_xticks(list(THETA_TICKS), list(THETA_TICKS.values()))
    ax.set_xlabel(r"Angle around $p = q = 1$, $\theta$ (degrees)")
    ax.set_ylabel(rf"$b{PRIME}_2$")                   # the font's own prime, as plot_basin_maps.py

    # stability strips
    for lo, hi, k in ALLOCATION_TYPES:
        top.axvspan(lo, hi, color=STABILITY[k][0], lw=0)
        top.text((lo + hi) / 2, 0.5, str(k), ha="center", va="center", fontweight="bold",
                 transform=top.get_xaxis_transform())
    top.text(0, 1.15, "Allocation", transform=top.transAxes, ha="left", va="bottom", fontsize=SMALL_SIZE)
    for lo, hi, k in TOTAL_TYPES:
        right.axhspan(lo, hi, color=STABILITY[k][0], lw=0)
        right.text(0.5, (lo + hi) / 2, str(k), ha="center", va="center", fontweight="bold",
                   transform=right.get_yaxis_transform())
    right.text(1.6, 0.5, "Total investment", transform=right.transAxes, rotation=270, ha="left", va="center")
    for strip in (top, right):
        strip.tick_params(which="both", length=0, labelbottom=False, labelleft=False, labeltop=False,
                          labelright=False)

    # keys below the axes, drawn in mm
    key = fig.add_axes(box(0, 0, w, key_h))
    key.set_xlim(0, w); key.set_ylim(0, key_h); key.axis("off")
    sw = 2.4                                         # swatch side (mm)
    y = key_h - KEY_ROW_MM / 2
    for k, (colour, text) in STABILITY.items():
        key.text(a["left"], y, str(k), ha="center", va="center", fontweight="bold")
        key.add_patch(Rectangle((a["left"] + 2, y - sw / 2), sw, sw, facecolor=colour, edgecolor="none"))
        key.text(a["left"] + 2 + sw + 1.2, y, text, va="center")
        y -= KEY_ROW_MM
    y -= KEY_GAP_MM
    col_w = (w - a["left"]) / OUTCOME_COLUMNS
    for i, label in enumerate(used):
        x, yy = a["left"] + 2 + (i % OUTCOME_COLUMNS) * col_w, y - (i // OUTCOME_COLUMNS) * KEY_ROW_MM
        key.add_patch(Rectangle((x, yy - sw / 2), sw, sw, facecolor=LABELS[label], **GLYPH_EDGE))
        key.text(x + sw + 1.2, yy, label, va="center")

    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=300)
    plt.close(fig)
    print(f"figure: {w} x {h:.0f} mm")
    print(f"saved {out}.pdf\nsaved {out}.png")


def main():
    ap = argparse.ArgumentParser(description="glyph figure from run_oss_glyphs.py's CSV")
    ap.add_argument("csv", help="oss_glyphs_s{s0}.csv")
    args = ap.parse_args()

    points = read(args.csv)
    found = {label for counts in points.values() for label in counts}
    unknown = found - set(LABELS)
    if unknown:
        raise SystemExit(f"labels missing from LABELS in paper/oss_outcomes.py: {', '.join(sorted(unknown))}")
    used = [label for label in LABELS if label in found]
    runs = sorted({sum(c.values()) for c in points.values()})
    print(f"{len(points)} points; runs per glyph: {', '.join(map(str, runs))}")
    print("outcomes in this figure: " + ", ".join(used))
    figure(points, used, os.path.splitext(os.path.abspath(args.csv))[0])


if __name__ == "__main__":
    main()
