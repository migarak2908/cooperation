# Paper figures: a transect in q from run_individual_sim.py --record summary --replicates R files
# (transect/q*.npz, compared with pilot/q*.npz). Per file and replicate it prints q, the mean
# individual lean (mean of |z1 - z2| / (z1 + z2), leaving out individuals with z1 + z2 = 0), the
# population lean |m1 - m2| / (m1 + m2) and the number of individuals at 0 in each good (last record).
# Then, for COMPARE_Q, the transect and pilot leans side by side, averaged over replicates.
# Saves paper/figures/transect.pdf (both leans against q, transect files only, one dot per replicate),
# transect_scatter.pdf (replicate 0's final population for SCATTER_Q) and transect_settling.pdf
# (var_v against generation, replicate 0, one line per q, to check the runs have settled).
#
# Usage:  python paper/transect.py
#         python paper/transect.py --transect DIR --pilot DIR

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import DOUBLE, GREY, letter, plt

VLINES = (0.6, 0.8)                # dashed vertical lines on the lean figure
SCATTER_Q = (0.5, 0.7, 0.9)
COMPARE_Q = (0.5, 0.7, 0.9)
LIM = 0.5
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def load(name):
    f = np.load(name)
    if str(f["record"]) != "summary":
        raise SystemExit(f"{name}: not a --record summary file")
    d = {k: f[k] for k in ("final", "n_zero", "var_v")}
    if d["final"].ndim == 2:                   # one replicate: no replicate axis, add it
        d = {k: a[None] for k, a in d.items()}
    d.update(name=name, q=float(f["q"]), record_every=int(f["record_every"]))
    return d


def load_dir(folder):
    files = sorted(glob.glob(os.path.join(folder, "q*.npz")))
    if not files:
        raise SystemExit(f"no q*.npz in {folder}/")
    return sorted((load(name) for name in files), key=lambda d: d["q"])


def leans(pop):
    # (mean individual lean, population lean, individuals left out of the first because z1 + z2 = 0)
    s, d = pop.sum(axis=1), np.abs(pop[:, 0] - pop[:, 1])
    keep = s > 0
    individual = np.mean(d[keep] / s[keep]) if keep.any() else np.nan
    m1, m2 = pop.mean(axis=0)
    population = abs(m1 - m2) / (m1 + m2) if m1 + m2 > 0 else np.nan
    return individual, population, int((~keep).sum())


def add_leans(runs):
    for d in runs:
        d["leans"] = np.array([leans(pop)[:2] for pop in d["final"]])        # (replicates, 2)
        d["left_out"] = [leans(pop)[2] for pop in d["final"]]


def table(label, runs):
    print(f"\n{label}")
    print(f"  {'file':24s} {'rep':>3s} {'q':>6s} {'indiv lean':>10s} {'pop lean':>9s} "
          f"{'zero z1':>8s} {'zero z2':>8s} {'left out':>8s}")
    for d in runs:
        for r, ((ind, pop), out) in enumerate(zip(d["leans"], d["left_out"])):
            z1, z2 = d["n_zero"][r, -1]
            print(f"  {os.path.basename(d['name']):24s} {r:3d} {d['q']:6.3f} {ind:10.4f} {pop:9.4f} "
                  f"{z1:8d} {z2:8d} {out:8d}")


def at_q(runs, q):
    hits = [d for d in runs if np.isclose(d["q"], q)]
    return hits[0] if hits else None


def compare(transect, pilot):
    print(f"\nmean over replicates   {'transect':>19s}   {'pilot':>19s}")
    print(f"  {'q':>6s}   {'indiv':>9s} {'pop':>9s}   {'indiv':>9s} {'pop':>9s}")
    for q in COMPARE_Q:
        cols = []
        for runs in (transect, pilot):
            d = at_q(runs, q)
            cols.append("      (no file)    " if d is None else
                        " ".join(f"{v:9.4f}" for v in np.nanmean(d["leans"], axis=0)))
        print(f"  {q:6.3f}   {cols[0]}   {cols[1]}")


def lean_figure(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, DOUBLE * 0.38))
    for k, (ax, ylabel) in enumerate(zip(axes, ("Mean individual lean", "Population lean"))):
        for d in runs:
            ax.plot(np.full(len(d["leans"]), d["q"]), d["leans"][:, k], "o", ms=2.5, color=GREY, mec="none")
        for x in VLINES:
            ax.axvline(x, ls="--", lw=0.6, color="k")
        ax.set(ylim=(0, 1), xlabel="$q$", ylabel=ylabel)
        letter(ax, "ab"[k])
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def scatter_figure(runs, out):
    fig, axes = plt.subplots(1, len(SCATTER_Q), figsize=(DOUBLE, DOUBLE / len(SCATTER_Q) + 0.25))
    for i, (ax, q) in enumerate(zip(axes, SCATTER_Q)):
        d = at_q(runs, q)
        if d is None:
            print(f"warning: no transect file with q = {q:g}; panel left empty")
        else:
            pop = d["final"][0]
            ax.scatter(pop[:, 0], pop[:, 1], s=1, color=GREY, lw=0, rasterized=True)
        ax.set(xlim=(0, LIM), ylim=(0, LIM), aspect="equal", xlabel="$z_1$", title=f"$q = {q:g}$")
        ax.set_xticks([0, 0.25, 0.5])
        ax.set_yticks([0, 0.25, 0.5])
        if i == 0:
            ax.set_ylabel("$z_2$")
        else:
            ax.set_yticklabels([])
        letter(ax, "abc"[i])
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def settling_figure(runs, out):
    fig, ax = plt.subplots(figsize=(DOUBLE / 2, DOUBLE * 0.33))
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(runs)))
    for d, c in zip(runs, colours):
        var_v = d["var_v"][0]
        gen = d["record_every"] * np.arange(1, len(var_v) + 1)
        ax.plot(gen, var_v, lw=0.8, color=c, label=f"{d['q']:g}")
    ax.set(xlabel="Generation", ylabel="var $v$")
    ax.legend(title="$q$", loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="transect in q: leans, scatter and settling figures")
    ap.add_argument("--transect", default="transect", help="folder of the transect q*.npz files")
    ap.add_argument("--pilot", default="pilot", help="folder of the pilot q*.npz files")
    ap.add_argument("--out-dir", default=FIG_DIR)
    args = ap.parse_args()

    transect, pilot = load_dir(args.transect), load_dir(args.pilot)
    add_leans(transect)
    add_leans(pilot)
    table(f"transect ({args.transect}/)", transect)
    table(f"pilot ({args.pilot}/)", pilot)
    compare(transect, pilot)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, draw in (("transect", lean_figure), ("transect_scatter", scatter_figure),
                       ("transect_settling", settling_figure)):
        out = os.path.join(args.out_dir, f"{name}.pdf")
        draw(transect, out)
        print(f"saved {out}")
