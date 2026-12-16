"""Paper figure: outcomes where the balanced singular point x* is reached. Left: the (q, b2') plane
coloured by what the engine's runs split into (specialisation.outcome), from a results file of the
reached sweep run with --start-x-star, with the analytic lines q = (p + 1)/2 and b2' = 1 in black and a
numbered star at each example point. Right: a 2 x 2 grid, one panel per example point, placed as on
the map (1 top left, 2 top right, 4 bottom left, 3 bottom right): the final individual-based
populations (run_individual_sim.py --record full) of every replicate as dots, one shade per replicate,
the engine's final groups at that point as crosses, and the diagonal dashed.
Saves paper/figures/reached_region.pdf.

Usage:  python paper/reached_region.py RESULTS.npz [--ibs A.npz B.npz C.npz D.npz]
"""

import argparse
import os
import sys

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DOUBLE, edges, journal, letter, plt
from coop.analysis import individual, results, specialisation

IBS = [f"ibs_reached_{k}.npz" for k in (1, 2, 3, 4)]       # example points 1-4
SLOT = {1: (0, 0), 2: (0, 1), 4: (1, 0), 3: (1, 1)}         # (row, column) of each point's panel
OUTCOME_COLOURS = ["#ece8dc", "#7fb3a6", "#e3c58a", "#b9a6cf", "#d4d4d4"]   # as specialisation.OUTCOMES
REPLICATE_SHADES = ["#c4c4c4", "#8c8c8c", "#4a4a4a"]
ENGINE = "#d9531e"                                          # the engine's groups (crosses)
LIM_STEP = 0.05                                             # the small panels' common limit is rounded up to this
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "reached_region.pdf")


def nearest(axis, value, name):
    """Index of the grid value nearest to value (warns if it isn't on the grid)."""
    i = np.abs(axis - value).argmin()
    if not np.isclose(axis[i], value, atol=1e-6):
        print(f"warning: {name} = {value:g} is not on the grid; using {axis[i]:g}")
    return i


def main():
    journal()
    ap = argparse.ArgumentParser(description="figure of the outcomes where x* is reached")
    ap.add_argument("results", help="results file of the reached sweep (run_simulation.py --start-x-star)")
    ap.add_argument("--ibs", nargs=4, default=IBS, help="the four example points' files, in the order 1 2 3 4")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    r = results.load(args.results)
    if r["grid_names"] != ["b2", "q"] or len(r["starts"]) != 1:
        raise SystemExit("needs a results file of the reached sweep, run with --start-x-star")
    xs, fs, status = r["xs"][0, 0, 0], r["fs"][0, 0, 0], r["status"][0, 0, 0]      # (b2', q, ...)
    outcome = specialisation.outcome(xs, fs, r)
    b2s, qs = r["grid_axes"]
    p = r["panel_values"][0][0]
    print(f"thresholds: groups with share > {specialisation.LABEL_SHARE_MIN} count; balanced: |x1 - x2| < "
          f"{specialisation.BALANCED_TOL}; equal totals: differing by < {specialisation.EQUAL_TOTAL_TOL}")
    for k, name in enumerate(specialisation.OUTCOMES):
        print(f"  {name:20s} {int((outcome == k).sum()):5d} cells")
    unfinished = status != 1
    print(f"runs not finished (stopped at max_steps): {int(unfinished.sum())} of {unfinished.size}"
          + (" (marked with a dot)" if unfinished.any() else ""))

    points = []
    for k, name in enumerate(args.ibs, 1):
        d = individual.load(name, record="full")
        q, b2 = float(d["q"]), float(d["b2"])
        i, j = nearest(b2s, b2, "b2'"), nearest(qs, q, "q")
        alive = fs[i, j] > 0
        points.append(dict(q=q, b2=b2, final=d["final"], groups=xs[i, j][alive]))
        print(f"point {k}: q = {q:g}, b2' = {b2:g}: engine {specialisation.OUTCOMES[outcome[i, j]]}, groups "
              + "; ".join(f"({x1:.3f}, {x2:.3f}) share {f:.2f}" for (x1, x2), f in zip(xs[i, j][alive], fs[i, j][alive])))

    fig = plt.figure(figsize=(DOUBLE, DOUBLE * 0.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.28)

    # left: the map
    ax = fig.add_subplot(outer[0])
    n = len(specialisation.OUTCOMES)
    ax.pcolormesh(edges(qs), edges(b2s), outcome, cmap=ListedColormap(OUTCOME_COLOURS), vmin=-0.5, vmax=n - 0.5,
                  rasterized=True)
    if unfinished.any():
        i, j = np.nonzero(unfinished)
        ax.plot(qs[j], b2s[i], ".", ms=1.5, color="k")
    ax.axvline((p + 1) / 2, color="k", lw=0.8)
    ax.axhline(1.0, color="k", lw=0.8)
    for k, d in enumerate(points, 1):
        ax.plot(d["q"], d["b2"], "*", ms=9, mfc="white", mec="k", mew=0.6, zorder=4)
        ax.text(d["q"], d["b2"] + 0.035, str(k), ha="center", va="bottom", fontsize=7, fontweight="bold", zorder=4)
    ax.set(xlim=edges(qs)[[0, -1]], ylim=edges(b2s)[[0, -1]], xlabel="$q$", ylabel="$b_2'$")
    ax.legend(handles=[Patch(facecolor=OUTCOME_COLOURS[k], edgecolor="0.6", lw=0.4, label=specialisation.OUTCOMES[k])
                       for k in sorted(set(outcome.ravel().tolist()))],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handlelength=1.2, columnspacing=1.0)
    letter(ax, "a")

    # right: the four example points, with the same limits
    top = max(max(d["final"].max(), d["groups"].max(initial=0)) for d in points)
    lim = np.ceil(top * 1.02 / LIM_STEP) * LIM_STEP
    inner = outer[1].subgridspec(2, 2, wspace=0.12, hspace=0.22)
    for k, d in enumerate(points, 1):
        row, col = SLOT[k]
        a = fig.add_subplot(inner[row, col])
        a.plot([0, lim], [0, lim], ls="--", lw=0.6, color="k", zorder=1)
        for rep, pop in enumerate(d["final"]):
            a.scatter(pop[:, 0], pop[:, 1], s=0.6, lw=0, color=REPLICATE_SHADES[rep % len(REPLICATE_SHADES)],
                      rasterized=True, zorder=2)
        a.plot(d["groups"][:, 0], d["groups"][:, 1], "x", ms=5, mew=1.2, color=ENGINE, zorder=3)
        a.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
        a.set_title(str(k), pad=2, fontsize=8, fontweight="bold")
        if row == 1:
            a.set_xlabel("$z_1$")
        else:
            a.set_xticklabels([])
        if col == 0:
            a.set_ylabel("$z_2$")
        else:
            a.set_yticklabels([])
        if (row, col) == (0, 0):
            letter(a, "b")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
