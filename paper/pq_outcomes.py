# Figure: the (p, q) plane of a p_q_near_one results file coloured by outcome category
# (coop.analysis.specialisation.pq_outcome): generalists, division of labour, division of labour with a
# generalist group, other, and x* not reached. Lines q = p (dashed) and q = (p + 1)/2 (solid).
# Needs a results file made after the engine started recording first_branch.
# Saves pq_outcomes_<tag>.pdf/.png next to the results file.
#
# Usage:  python paper/pq_outcomes.py RESULTS.npz
#         python paper/pq_outcomes.py RESULTS.npz --panel b2=1.5 --start 0

import argparse
import os
import sys

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import SINGLE, plt
from pq_specialisation import TICKS, choose_panel
from coop.analysis import results, specialisation

COLOURS = ["#7fb3a6", "#d9531e", "#f2b48c", "#d4d4d4", "#f4f1e8"]      # as specialisation.PQ_OUTCOMES


def figure(cat, p, q, title, filename):
    fig, ax = plt.subplots(figsize=(SINGLE * 1.15, SINGLE * 1.3))
    k = len(COLOURS)
    ax.pcolormesh(p, q, cat, cmap=ListedColormap(COLOURS), norm=BoundaryNorm(np.arange(k + 1) - 0.5, k),
                  shading="nearest", rasterized=True)
    x0, x1 = p[0] - (p[1] - p[0]) / 2, p[-1] + (p[1] - p[0]) / 2
    y0, y1 = q[0] - (q[1] - q[0]) / 2, q[-1] + (q[1] - q[0]) / 2
    line = np.linspace(x0, x1, 100)
    ax.plot(line, line, color="black", lw=0.8, ls=(0, (4, 2)))
    ax.plot(line, (line + 1) / 2, color="black", lw=0.8)
    ax.text(x1 - 0.005, x1 - 0.035, r"$q = p$", fontsize=7, ha="right", va="top")
    ax.text(x1 - 0.005, (x1 + 1) / 2 + 0.01, r"$q = (p+1)/2$", fontsize=7, ha="right", va="bottom")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xticks(TICKS); ax.set_yticks(TICKS)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Benefit interaction, $p$")
    ax.set_ylabel(r"Cost interaction, $q$")
    ax.set_title(title, loc="left", pad=4, fontsize=7)
    handles = [Patch(facecolor=c, edgecolor="#8c8c8c", lw=0.4, label=name)
               for c, name in zip(COLOURS, specialisation.PQ_OUTCOMES)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=6.5,
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{filename}.{ext}", bbox_inches="tight")
        print(f"saved {filename}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="results file from run_simulation.py (p_q_near_one sweep)")
    parser.add_argument("--panel", metavar="NAME=V[,NAME=V]", default="",
                        help="the (b1', b2') panel to plot, e.g. b2=1.5 (needed if the file has several)")
    parser.add_argument("--start", type=int, default=0, help="which start's runs to plot (index into the starts)")
    args = parser.parse_args()

    r = results.load(args.results)
    if r["grid_names"] != ["q", "p"]:
        raise SystemExit(f"needs a (p, q) grid; this file's grid is {r['grid_names']}")
    r = results.keep_starts(r, [args.start]) if len(r["starts"]) > 1 else r
    wanted = {k: float(v) for k, v in (item.split("=") for item in args.panel.split(",") if item)}
    i, j = choose_panel(r, wanted)
    cat = specialisation.pq_outcome(r)[0, i, j]
    capped = r["status"][0, i, j] == 2

    (a, b), (a_values, b_values) = r["panel_names"], r["panel_values"]
    title = (f"{r['labels'][a]} = {a_values[i]:g}, {r['labels'][b]} = {b_values[j]:g}, "
             f"start ({r['starts'][0][0]:g}, {r['starts'][0][1]:g})")
    print(title)
    for c, name in enumerate(specialisation.PQ_OUTCOMES):
        print(f"  {name:32s} {int((cat == c).sum()):6d} cells  ({int((capped & (cat == c)).sum())} capped at max_steps)")
    q, p = r["grid_axes"]
    figure(cat, p, q, title, os.path.join(os.path.dirname(os.path.abspath(args.results)), f"pq_outcomes_{r['tag']}"))
