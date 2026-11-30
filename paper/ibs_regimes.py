# Paper figure: final population of replicate 0 in the (z1, z2) plane for three values of q, one panel
# each (q < p, p < q < (p+1)/2, q > (p+1)/2), from run_individual_sim.py --record full files. Prints
# every file's keys and shapes, then per replicate the final means of z1 and z2 and the share of
# individuals with |z1 - z2| / (z1 + z2) > SPEC (specialists).
# Saves paper/figures/ibs_regimes.pdf.
#
# Usage:  python paper/ibs_regimes.py
#         python paper/ibs_regimes.py ibs_regime_q0.65.npz ibs_regime_q0.75.npz ibs_regime_q0.9.npz

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import DOUBLE, GREY, letter, plt

FILES = ["ibs_regime_q0.65.npz", "ibs_regime_q0.75.npz", "ibs_regime_q0.9.npz"]
TITLES = ["$q < p$", "$p < q < (p+1)/2$", "$q > (p+1)/2$"]
X_STAR = (0.125, 0.125)            # balanced point
LIM = 0.5
SPEC = 0.8                         # |z1 - z2| / (z1 + z2) above this: a specialist
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "ibs_regimes.pdf")


def load(name):
    f = np.load(name)
    print(f"{name}:")
    for k in f.files:
        print(f"  {k:16s} {str(f[k].shape):22s} {f[k].dtype}")
    if str(f["record"]) != "full":
        raise SystemExit(f"{name}: not a --record full file")
    final = f["final"]
    if int(f["replicates"]) == 1:              # one replicate: no replicate axis, add it
        final = final[None]
    return final, float(f["p"]), float(f["q"])


def regime(p, q):
    return 0 if q < p else (1 if q < (p + 1) / 2 else 2)


def specialist_share(pop):
    s, d = pop.sum(axis=1), np.abs(pop[:, 0] - pop[:, 1])
    ratio = np.divide(d, s, out=np.zeros_like(s), where=s > 0)     # nobody invests: not a specialist
    return np.mean(ratio > SPEC)


def report(name, final, p, q):
    print(f"\n{name}  (p = {p:g}, q = {q:g})")
    print(f"  {'rep':>3s} {'mean z1':>8s} {'mean z2':>8s} {'spec share':>10s}")
    for r, pop in enumerate(final):
        m1, m2 = pop.mean(axis=0)
        print(f"  {r:3d} {m1:8.4f} {m2:8.4f} {specialist_share(pop):10.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", default=FILES, help="three files, in the order of the panel titles")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if len(args.files) != 3:
        raise SystemExit(f"need three files, got {len(args.files)}")

    data = [load(name) for name in args.files]
    for i, (name, (_, p, q)) in enumerate(zip(args.files, data)):
        if regime(p, q) != i:
            print(f"warning: {name} has p = {p:g}, q = {q:g}, which is not the regime '{TITLES[i]}'")
    for name, (final, p, q) in zip(args.files, data):
        report(name, final, p, q)

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, DOUBLE / 3 + 0.25))
    for i, (ax, (final, _, _)) in enumerate(zip(axes, data)):
        pop = final[0]
        ax.plot([0, LIM], [0, LIM], ls=":", lw=0.6, color="k", zorder=1)
        ax.scatter(pop[:, 0], pop[:, 1], s=1, color=GREY, lw=0, rasterized=True, zorder=2)
        ax.plot(*X_STAR, "o", ms=5, mfc="none", mec="k", mew=0.8, zorder=3)
        ax.set(xlim=(0, LIM), ylim=(0, LIM), aspect="equal", xlabel="$z_1$", title=TITLES[i])
        ax.set_xticks([0, 0.25, 0.5])
        ax.set_yticks([0, 0.25, 0.5])
        if i == 0:
            ax.set_ylabel("$z_2$")
        else:
            ax.set_yticklabels([])
        letter(ax, "abc"[i])
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"\nsaved {args.out}")
