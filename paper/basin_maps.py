# Deterministic basin-of-attraction maps for the monomorphic adaptive dynamics of the quadratic model
# with the flat benefit (coop/sim/models.py), run on the engine (coop/sim/engine.simulate) with splits and
# saddle pushes switched off (lam_min = saddle_tol = 1e9), so every run is one group following its
# selection gradient from its start until the engine's own stopping rule (or max_steps).
#
# Four panels (2 x 2): rows b2' = 1.2, b1' = 1.35 (top) and b2' = 0.3, b1' = 0.9 (bottom), both with
# x* = (b1' - 1) / (2 (2 b2' - 1)) = 0.125; columns p = 0.7, q = 0.75 (p < q) and p = 0.7, q = 0.65 (q < p).
# The code's b1, b2 are b1', b2' (payoff b1 Mp - b2 Mp^2 - Mq + Mq^2), checked against the formula below.
#
# Starts: an n x n grid, linspace(START_LO, START_HI) in each coordinate (n = 50 for the paper; diagonal
# starts flagged). End points are clustered (rounded to ROUND) and each cluster labelled x*, zero, full
# investment, one good, or other. Checks printed: one-good end points against the root of D1(a, 0);
# D2 at (a, eps) for eps = 1e-4, 1e-3, 1e-2; runs that hit max_steps; one group per run and no pushes.
# With --compare-x-min the grid is run again with x_min / 1e6 and changed end points are reported.
#
# Saves OUT_DIR/basin_maps.pdf (+ .png) and OUT_DIR/basin_maps_<panel>.csv
# (start x1, x2, end x1, x2, label, stopped, on_diagonal).
#
# Usage:  python paper/basin_maps.py                       (50 x 50, into paper/figures)
#         python paper/basin_maps.py --n 10 --out-dir DIR --compare-x-min

import argparse
import csv
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from coop.sim import engine, models, sweeps

# ---------- settings ----------
ROWS = [dict(b2=1.2, b1=1.35), dict(b2=0.3, b1=0.9)]          # top, bottom
COLUMNS = [dict(p=0.7, q=0.75), dict(p=0.7, q=0.65)]          # left (p < q), right (q < p)
X_STAR = 0.125
N = 50
START_LO, START_HI = 0.005, 0.495
NO_SPLITS = dict(lam_min=1e9, saddle_tol=1e9)
ROUND = 1e-3                                                  # end points are clustered after rounding to this
NEAR = 1e-3                                                   # "x*", "~0", "z_max" within this
ONE_GOOD_MIN = 0.01                                           # one good: the other coordinate above this
EPS = [1e-4, 1e-3, 1e-2]                                      # check 2: D2 at (a, eps)
X_MIN_FACTOR = 1e-6                                           # --compare-x-min: x_min times this
LABELS = ["x*", "zero", "full investment", "one good", "other"]
COLOURS = ["#7fb3a6", "#e4e4e4", "#5a5a5a", "#d9531e", "#c9b6e4"]
END_MARKER = dict(marker="o", ms=4, mfc="white", mec="black", mew=0.8, ls="none")
XSTAR_MARKER = dict(marker="x", ms=5, color="black", mew=1.0, ls="none")
MM = 1 / 25.4
WIDTH_MM = 174
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
FONT_SIZE = 7

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = models.quadratic(flat_benefit=True)


def panel_name(row, col):
    return f"b2-{row['b2']:g}_b1-{row['b1']:g}_p-{col['p']:g}_q-{col['q']:g}"


# ---------- the model, as written in the task, to check the mapping ----------

def gen_mean(e, a, b):
    return ((a ** e + b ** e) / 2) ** (1 / e)


def payoff_formula(y, x, b1, b2, p, q):
    # P(y, x) = B(F(x1 + y1, x2 + y2)) - C(G(y1, y2)), B flat beyond its peak
    z = min(gen_mean(p, x[0] + y[0], x[1] + y[1]), b1 / (2 * b2))
    g = gen_mean(q, y[0], y[1])
    return b1 * z - b2 * z ** 2 - (g - g ** 2)


def check_mapping():
    rng = np.random.default_rng(0)
    worst = 0.0
    for row in ROWS:
        for col in COLUMNS:
            prm = {**row, **col}
            for _ in range(20):
                y, x = rng.uniform(0.01, 0.5, 2), rng.uniform(0.01, 0.5, 2)
                code = float(MODEL.payoff(jnp.array(y), jnp.array(x), prm))
                worst = max(worst, abs(code - payoff_formula(y, x, **prm)))
    print(f"code payoff vs B(F) - C(G) at 80 random points: largest difference {worst:.2e} "
          f"(code's b1, b2 are b1', b2')")
    assert worst < 1e-5


def selection_gradient(prm, z):
    # d/dy P(y, z) at y = z (the monomorphic selection gradient), from the model's payoff
    z = jnp.asarray(z, jnp.float32)
    return np.asarray(jax.grad(lambda y: MODEL.payoff(y, z, prm))(z))


def check_x_star():
    for row in ROWS:
        x_star = (row["b1"] - 1) / (2 * (2 * row["b2"] - 1))
        assert abs(x_star - X_STAR) < 1e-12, f"x* = {x_star} for {row}"
        for col in COLUMNS:
            g = selection_gradient({**row, **col}, [X_STAR, X_STAR])
            print(f"  b1' = {row['b1']:g}, b2' = {row['b2']:g}, p = {col['p']:g}, q = {col['q']:g}: "
                  f"x* = {x_star:.6f}, gradient at (x*, x*) = ({g[0]:+.1e}, {g[1]:+.1e})")
            assert np.abs(g).max() < 1e-5


# ---------- running the engine ----------

def run_panel(prm, starts, s):
    # one engine run per start (one group, no splits or pushes); returns end points (n, 2), status (n,),
    # pushes (n,) and the largest number of groups any run ever had
    sweep = sweeps.Sweep("basin", panels=(("p", [prm["p"]]), ("q", [prm["q"]])),
                         grid=(("b1", sweeps.Axis(prm["b1"], prm["b1"])), ("b2", sweeps.Axis(prm["b2"], prm["b2"]))),
                         panel_rows="p")
    most_groups = [0]

    def record(runs):
        most_groups[0] = max(most_groups[0], int((runs.fs > 0).sum(axis=1).max()))

    s = replace(s, start=tuple(map(tuple, starts)))
    r = engine.simulate(MODEL, sweep, s, n=1, record=record)
    xs, fs = r["xs"][:, 0, 0, 0, 0], r["fs"][:, 0, 0, 0, 0]               # (start, slot, 2), (start, slot)
    alive = fs > 0
    ends = np.array([x[a][0] for x, a in zip(xs, alive)])
    return ends, r["status"][:, 0, 0, 0, 0], r["pushes"][:, 0, 0, 0, 0], most_groups[0]


# ---------- classifying end points ----------

def label_of(e, x_max):
    lo = e <= NEAR
    if np.all(np.abs(e - X_STAR) <= NEAR):
        return "x*"
    if lo.all():
        return "zero"
    if np.all(e >= x_max - NEAR):
        return "full investment"
    if lo.any() and e.max() > ONE_GOOD_MIN:
        return "one good"
    return "other"


def clusters(ends):
    keys = np.round(ends / ROUND) * ROUND
    uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return uniq, inverse.ravel(), counts


# ---------- checks ----------

def d1_root(prm):
    # root of D1(a, 0) = 2^(-1/p) B'(2^(1-1/p) a) - 2^(-1/q) C'(2^(-1/q) a) on (0, 1/2], B' = 0 past the peak
    b1, b2, p, q = prm["b1"], prm["b2"], prm["p"], prm["q"]
    B1 = lambda z: b1 - 2 * b2 * z if z < b1 / (2 * b2) else 0.0
    C1 = lambda z: 1 - 2 * z
    D1 = lambda a: 2 ** (-1 / p) * B1(2 ** (1 - 1 / p) * a) - 2 ** (-1 / q) * C1(2 ** (-1 / q) * a)
    lo, hi = 1e-9, 0.5
    if D1(lo) * D1(hi) > 0:
        return None, D1(lo), D1(hi)
    return brentq(D1, lo, hi, xtol=1e-12), D1(lo), D1(hi)


def report_one_good(prm, ends, labels, s):
    # check 1: one-good end points against the root of D1(a, 0); check 2: D2 at (a, eps)
    root, d_lo, d_hi = d1_root(prm)
    if root is None:
        print(f"  check 1: D1(a, 0) has no root in (0, 0.5] (D1 = {d_lo:+.3g} near 0, {d_hi:+.3g} at 0.5)")
    else:
        kind = "stable along the edge (D1 + to -)" if d_lo > 0 else "unstable along the edge (D1 - to +)"
        print(f"  check 1: root of D1(a, 0) = {root:.6f}, {kind}; D1 = {d_lo:+.3g} near 0, {d_hi:+.3g} at 0.5")
    one = [e for e, l in zip(ends, labels) if l == "one good"]
    points = []
    if one:
        big = np.array([e.max() for e in one])
        small = np.array([e.min() for e in one])
        at_max = int(np.sum(big >= s.x_max - NEAR))
        print(f"  one-good end points: {len(one)}; large coordinate {big.min():.6f} ... {big.max():.6f}; "
              f"at x_max: {at_max}" + (f"; largest difference from the root {np.abs(big - root).max():.2e}"
                                       if root is not None and at_max < len(one) else ""))
        vals, counts = np.unique(small, return_counts=True)
        print("  small coordinate (exact): " + ", ".join(f"{v:.3e} x{c}" for v, c in zip(vals, counts))
              + f"; on x_min = {s.x_min:g}: {int(np.sum(np.isclose(small, s.x_min, rtol=1e-6, atol=0)))} of {len(one)}")
        points.append(("median one-good end point", float(np.median(big))))
    else:
        print("  no one-good end points")
    if root is not None:
        points.append(("root of D1", root))
    predicted = "D2 < 0" if prm["q"] < prm["p"] else "D2 > 0 where B' > 0"
    for what, a in points:
        b_prime = prm["b1"] - 2 * prm["b2"] * 2 ** (1 - 1 / prm["p"]) * a
        print(f"  check 2 at the {what}, a = {a:.6f} (B'(F) = {b_prime:+.3f}); prediction: {predicted}")
        for eps in EPS:
            g = selection_gradient(prm, [a, eps])
            print(f"    eps = {eps:g}: D2 = {g[1]:+.6e}  (D1 = {g[0]:+.3e})")


# ---------- figure ----------

def use_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
                         "mathtext.rm": font, "mathtext.it": f"{font}:italic", "font.size": FONT_SIZE,
                         "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE,
                         "legend.fontsize": FONT_SIZE, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def edges(v):
    mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def figure(results, axis, out, x_max):
    use_font()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM * MM, WIDTH_MM * MM * 0.95), sharex=True, sharey=True)
    cmap = ListedColormap(COLOURS)
    norm = BoundaryNorm(np.arange(len(LABELS) + 1) - 0.5, len(LABELS))
    e = edges(axis)
    for i, row in enumerate(ROWS):
        for j, col in enumerate(COLUMNS):
            ax = axes[i, j]
            res = results[(i, j)]
            grid = np.array([LABELS.index(l) for l in res["labels"]]).reshape(len(axis), len(axis))  # [x2, x1]
            ax.pcolormesh(e, e, grid, cmap=cmap, norm=norm, shading="flat", rasterized=True)
            ax.plot([0, x_max], [0, x_max], color="black", lw=0.5, ls=(0, (3, 2)))
            uniq = res["clusters"]
            ax.plot(uniq[:, 0], uniq[:, 1], clip_on=False, zorder=5, **END_MARKER)
            ax.plot([X_STAR], [X_STAR], zorder=6, **XSTAR_MARKER)
            ax.set_xlim(0, x_max); ax.set_ylim(0, x_max); ax.set_aspect("equal")
            ax.set_xticks([0, 0.25, 0.5]); ax.set_yticks([0, 0.25, 0.5])
            if i == 0:
                ax.set_title(f"$p = {col['p']:g}$, $q = {col['q']:g}$ (" + ("$p < q$" if col["p"] < col["q"] else "$q < p$") + ")",
                             fontsize=FONT_SIZE)
            if j == 1:
                ax.text(1.04, 0.5, f"$b'_1 = {row['b1']:g}$, $b'_2 = {row['b2']:g}$", transform=ax.transAxes,
                        rotation=-90, va="center", ha="left")
            if i == 1:
                ax.set_xlabel("Start and end, $x_1$")
            if j == 0:
                ax.set_ylabel("Start and end, $x_2$")
    used = sorted({l for res in results.values() for l in res["labels"]}, key=LABELS.index)
    handles = [Patch(facecolor=COLOURS[LABELS.index(l)], edgecolor="#7a7a7a", lw=0.3, label=l) for l in used]
    handles += [plt.Line2D([], [], label="end point", **END_MARKER), plt.Line2D([], [], label="$x^*$", **XSTAR_MARKER)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 0.97, 1))
    fig.savefig(f"{out}.pdf", dpi=600)
    fig.savefig(f"{out}.png", dpi=200)
    plt.close(fig)
    print(f"saved {out}.pdf\nsaved {out}.png")


# ---------- main ----------

def run_all(starts, s):
    results = {}
    for i, row in enumerate(ROWS):
        for j, col in enumerate(COLUMNS):
            prm = {**row, **col}
            ends, status, pushes, most = run_panel(prm, starts, s)
            labels = [label_of(e, s.x_max) for e in ends]
            uniq, inverse, counts = clusters(ends)
            results[(i, j)] = dict(prm=prm, ends=ends, status=status, pushes=pushes, most_groups=most,
                                   labels=labels, clusters=uniq, cluster_of=inverse, counts=counts)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="basin-of-attraction maps of the monomorphic gradient dynamics")
    ap.add_argument("--n", type=int, default=N, help=f"starts per axis (default {N})")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "paper", "figures"))
    ap.add_argument("--dt", type=float, default=None,
                    help="fixed time step (the engine's time_step and max_dt; default: the engine's, 0.01). "
                         "Near the axes the gradient is infinite for p, q < 1, so large steps can jump")
    ap.add_argument("--compare-x-min", action="store_true",
                    help=f"also run with x_min x {X_MIN_FACTOR:g} and report end points that change")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    check_mapping()
    print("x* checks:")
    check_x_star()

    s = replace(engine.Settings(**MODEL.settings), **NO_SPLITS)
    if args.dt is not None:
        s = replace(s, time_step=args.dt, max_dt=args.dt, max_steps=int(s.max_steps * 0.01 / args.dt))
    print(f"engine settings: x_min = {s.x_min:g}, x_max = {s.x_max:g}, tol = {s.tol:g}, max_steps = {s.max_steps}, "
          f"time step = {s.time_step:g} (max {s.max_dt:g}), lam_min = {s.lam_min:g}, saddle_tol = {s.saddle_tol:g}")

    axis = np.linspace(START_LO, START_HI, args.n)
    X1, X2 = np.meshgrid(axis, axis)                          # row-major over x2, then x1
    starts = np.stack([X1.ravel(), X2.ravel()], axis=1)
    diagonal = starts[:, 0] == starts[:, 1]
    print(f"starts: {args.n} x {args.n} = {len(starts)}, {START_LO:g} to {START_HI:g}; on the diagonal: {int(diagonal.sum())}")

    results = run_all(starts, s)

    print("\n================ summary ================")
    for (i, j), res in results.items():
        prm = res["prm"]
        print(f"\npanel b1' = {prm['b1']:g}, b2' = {prm['b2']:g}, p = {prm['p']:g}, q = {prm['q']:g}")
        print(f"  pushes: {int(res['pushes'].sum())} (all runs); most groups any run had: {res['most_groups']}")
        assert res["pushes"].sum() == 0 and res["most_groups"] <= 1
        print(f"  stopped: {int((res['status'] == 1).sum())}; hit max_steps: {int((res['status'] == 2).sum())}")
        print(f"  {'end point (rounded)':>22s} {'count':>6s}  label")
        for c, (u, n) in enumerate(zip(res["clusters"], res["counts"])):
            print(f"  ({u[0]:.3f}, {u[1]:.3f})       {n:6d}  {label_of(res['ends'][res['cluster_of'] == c][0], s.x_max)}")
        diag = [(st, e, l) for st, e, l, d in zip(starts, res["ends"], res["labels"], diagonal) if d]
        diag_labels = {}
        for _, _, l in diag:
            diag_labels[l] = diag_labels.get(l, 0) + 1
        print("  diagonal starts: " + ", ".join(f"{l} x{n}" for l, n in diag_labels.items()))
        report_one_good(prm, res["ends"], res["labels"], s)
        capped = np.flatnonzero(res["status"] == 2)
        print(f"  check 3: runs at max_steps: {len(capped)}")
        for k in capped:
            print(f"    start ({starts[k, 0]:.4f}, {starts[k, 1]:.4f}) -> ({res['ends'][k, 0]:.6f}, {res['ends'][k, 1]:.6f})")

        out = os.path.join(args.out_dir, f"basin_maps_{panel_name(ROWS[i], COLUMNS[j])}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_x1", "start_x2", "end_x1", "end_x2", "label", "stopped", "on_diagonal"])
            for st, e, l, status, d in zip(starts, res["ends"], res["labels"], res["status"], diagonal):
                w.writerow([f"{st[0]:.6f}", f"{st[1]:.6f}", f"{e[0]:.8g}", f"{e[1]:.8g}", l, int(status == 1), int(d)])
        print(f"  saved {out}")

    if args.compare_x_min:
        s2 = replace(s, x_min=s.x_min * X_MIN_FACTOR)
        print(f"\n================ x_min = {s2.x_min:g} (x {X_MIN_FACTOR:g}) ================")
        again = run_all(starts, s2)
        for key, res in results.items():
            res2 = again[key]
            prm = res["prm"]
            moved = np.flatnonzero(np.abs(np.round(res["ends"] / ROUND) - np.round(res2["ends"] / ROUND)).max(axis=1) > 0)
            relabelled = [k for k in range(len(starts)) if res["labels"][k] != res2["labels"][k]]
            print(f"panel b1' = {prm['b1']:g}, b2' = {prm['b2']:g}, p = {prm['p']:g}, q = {prm['q']:g}: "
                  f"end points changed (at {ROUND:g}): {len(moved)}, labels changed: {len(relabelled)}; "
                  f"hit max_steps: {int((res2['status'] == 2).sum())}")
            for k in moved[:10]:
                print(f"    start ({starts[k, 0]:.4f}, {starts[k, 1]:.4f}): ({res['ends'][k, 0]:.6f}, {res['ends'][k, 1]:.6f})"
                      f" -> ({res2['ends'][k, 0]:.6f}, {res2['ends'][k, 1]:.6f})")
            one2 = [e.min() for e, l in zip(res2["ends"], res2["labels"]) if l == "one good"]
            if one2:
                print(f"    one-good small coordinates now {min(one2):.3e} ... {max(one2):.3e}")

    figure(results, axis, os.path.join(args.out_dir, "basin_maps"), s.x_max)
