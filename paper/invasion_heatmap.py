"""Test: can a single-specialist population be invaded by nearby mutants when p < 1? For each (p, q) with
q < p, the engine (one group, splitting switched off) is run from a start leaning to good 1 until it
converges to a specialist resident z = (z1, z2). The invasion fitness of every mutant y = (y1, y2),
s(y) = P(y, z) - P(z, z), is then drawn as a heatmap over [0, x_max]^2 (top row) and zoomed in around the
resident (bottom row), with s = 0 as a black contour, the resident as a white dot and the opposite
specialist (z2, z1) as a white cross.

Prints, per point, the resident and, for the region where s > 0: whether it touches the resident (a cell
within --touch of it), whether the part that touches it reaches the opposite specialist, and how many
separate islands there are, and the gap: the distance from the resident to the nearest invading mutant.
Expected (the hypothesis): for p < 1 the region touches the resident and extends towards (x_min, z1); for
p > 1 there is no region at all.

--path K: instead, the same map at K resident states along the engine's path from --start to the
specialist (one row per (p, q), one column per state, the path drawn in grey), to see where on the way a
route to the opposite specialist exists. Per state it prints the gradient, the largest curvature lam of the
mutant payoff and its direction (lam > 0: disruptive selection, so a population there can split, along
that direction), and whether the invading region next to the resident reaches the opposite specialist.

Quadratic model with the flat benefit, as in run_individual_sim.py. Needs jax and scipy.
Saves paper/figures/invasion_heatmap.pdf.

Usage:  python paper/invasion_heatmap.py
        python paper/invasion_heatmap.py --points 0.5,0.4 0.9,0.8 1.25,1.1 --b1 2 --b2 1.5
        python paper/invasion_heatmap.py --b1 1.522 --points 0.7,0.65 0.9,0.85 --start 0.11 0.05 --path 6
"""

import argparse
import os
import sys
from dataclasses import asdict

import numpy as np
import jax
import jax.numpy as jnp
from matplotlib.colors import TwoSlopeNorm
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DOUBLE, journal, letter, plt
from coop.sim import engine, models, sweeps
jax.config.update("jax_enable_x64", engine.Settings().x64)   # before any array: the engine's default is 64-bit

POINTS = ["0.5,0.4", "0.8,0.7", "0.9,0.85", "1.1,1.0", "1.25,1.1", "1.5,1.0"]    # (p, q), q < p
START = (0.4, 0.01)          # engine start, leaning to good 1
GRID = 501                   # mutants per axis, full domain
ZOOM = 0.03                  # half-width of the zoomed panels
TOUCH = 0.01                 # the region touches the resident if a cell within this distance has s > 0
EPS = 1e-5                  # s counts as positive above this fraction of the largest |s|
PATH_CHUNK = 100             # --path: engine steps between recorded states
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "invasion_heatmap.pdf")


def residents(model, points, b1, b2, s, path=False):
    """Converged single-group state of the engine at every (p, q): (z (n, 2), status (n,)); with path,
    also every point's recorded states from the start on, (n, records, 2)."""
    ps, qs = sorted({p for p, _ in points}), sorted({q for _, q in points})
    sweep = sweeps.Sweep("invasion", panels=(("p", ps), ("q", qs)),
                         grid=(("b1", sweeps.Axis(b1, b1)), ("b2", sweeps.Axis(b2, b2))), panel_rows="p")
    states = []
    record = (lambda runs: states.append(runs.xs[:, 0].copy())) if path else None     # slot 0: the only group
    r = engine.simulate(model, sweep, s, n=1, record=record)
    xs, fs, status = r["xs"][0, :, :, 0, 0], r["fs"][0, :, :, 0, 0], r["status"][0, :, :, 0, 0]
    z, st, runs = [], [], []
    for p, q in points:
        i, j = ps.index(p), qs.index(q)
        alive = fs[i, j] > 0
        if alive.sum() != 1:
            raise SystemExit(f"p = {p:g}, q = {q:g}: the engine ended with {alive.sum()} groups, expected 1")
        z.append(xs[i, j][alive][0])
        st.append(status[i, j])
        runs.append(i * len(qs) + j)                    # the run's index (start 0, panel i, panel j, 1 x 1 grid)
    if path:
        return np.array(z), np.array(st), np.stack(states)[:, runs].transpose(1, 0, 2)
    return np.array(z), np.array(st)


def along(path, k):
    """k states evenly spaced by distance along path (records, 2), the first and last included."""
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return path[[int(np.abs(dist - d).argmin()) for d in np.linspace(0, dist[-1], k)]]


def local_selection(model, prm, z):
    """(gradient of the mutant payoff at the resident, largest curvature lam, its direction)."""
    P = lambda y: model.payoff(y, jnp.asarray(z), prm)
    g = np.asarray(jax.grad(P)(jnp.asarray(z)))
    lam, vec = np.linalg.eigh(np.asarray(jax.hessian(P)(jnp.asarray(z))))
    return g, lam[-1], vec[:, -1] * np.sign(vec[0, -1] or 1)


def fitness_map(model, prm, z, y1, y2):
    """s(y) = P(y, z) - P(z, z) on the grid y1 (columns) x y2 (rows)."""
    Y = jnp.stack(jnp.meshgrid(y1, y2), axis=-1)
    z = jnp.asarray(z)
    P = lambda y: model.payoff(y, z, prm)
    return np.asarray(jax.vmap(jax.vmap(P))(Y) - P(z))


def describe_region(S, y1, y2, z, touch):
    """(touches the resident, its component reaches the opposite specialist, islands, largest s, distance
    from the resident to the nearest mutant with s > 0)."""
    pos = S > EPS * np.abs(S).max()          # ignore float32 rounding around s = 0
    labels, n = ndimage.label(pos)
    Y1, Y2 = np.meshgrid(y1, y2)
    near = lambda a, b: np.hypot(Y1 - a, Y2 - b) <= touch
    touching = set(np.unique(labels[near(*z) & pos])) - {0}
    reaches = bool(touching & set(np.unique(labels[near(z[1], z[0]) & pos])))
    gap = float(np.hypot(Y1 - z[0], Y2 - z[1])[pos].min()) if pos.any() else np.inf
    return bool(touching), reaches, n, float(S.max()), gap


def panel(ax, S, extent, z, title=None):
    vmax = max(abs(S.min()), abs(S.max()), 1e-12)
    norm = TwoSlopeNorm(0, -vmax, vmax) if S.max() > 0 else TwoSlopeNorm(0, -vmax, vmax / 1e3)
    im = ax.imshow(S, origin="lower", extent=extent, cmap="RdBu_r", norm=norm, interpolation="nearest",
                   aspect="equal", rasterized=True)
    if S.max() > 0 > S.min():
        ax.contour(np.linspace(extent[0], extent[1], S.shape[1]), np.linspace(extent[2], extent[3], S.shape[0]),
                   S, [0], colors="k", linewidths=0.6)
    ax.plot(*z, "o", ms=4, mfc="white", mec="k", mew=0.6, zorder=4)
    ax.plot(z[1], z[0], "x", ms=5, mew=1.2, color="white", zorder=4)
    ax.set(xlim=extent[:2], ylim=extent[2:])
    if title:
        ax.set_title(title, pad=3)
    return im


def parse_args():
    ap = argparse.ArgumentParser(description="invasion fitness around a converged specialist")
    ap.add_argument("--points", nargs="+", default=POINTS, help="(p, q) pairs as p,q")
    ap.add_argument("--b1", type=float, default=2.0)
    ap.add_argument("--b2", type=float, default=1.5)
    ap.add_argument("--start", type=float, nargs=2, default=START, metavar=("X1", "X2"))
    ap.add_argument("--x-min", type=float, default=1e-3, help="engine x_min (also the mutant grid's lower edge)")
    ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--zoom", type=float, default=ZOOM)
    ap.add_argument("--touch", type=float, default=TOUCH)
    ap.add_argument("--path", type=int, metavar="K", help="maps at K states along the path to the specialist")
    ap.add_argument("--out", default=OUT)
    return ap.parse_args()


def save(fig, out):
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")


def path_figure(args, model, s, points, y_full):
    """Maps at args.path states along each point's path to the specialist, one row per point."""
    x_max = s.x_max
    s = engine.Settings(**{**asdict(s), "chunk": PATH_CHUNK})
    z, status, paths = residents(model, points, args.b1, args.b2, s, path=True)
    K = args.path
    fig, axes = plt.subplots(len(points), K, figsize=(DOUBLE, DOUBLE * len(points) / K + 0.4), squeeze=False)
    print(f"b1' = {args.b1:g}, b2' = {args.b2:g}, start ({args.start[0]:g}, {args.start[1]:g}); lam > 0: "
          f"disruptive selection along (dir); 'reaches opp.': the invading region next to the resident "
          f"connects to the opposite specialist")
    for row, ((p, q), path) in enumerate(zip(points, paths)):
        prm = dict(b1=args.b1, b2=args.b2, p=p, q=q)
        print(f"\np = {p:g}, q = {q:g} ({'converged' if status[row] == 1 else 'NOT converged'}, "
              f"{len(path)} records)")
        print(f"  {'state':>5} {'resident':>18} {'|grad|':>8} {'lam':>9} {'dir':>16} {'reaches opp.':>12}")
        for col, zk in enumerate(along(path, K)):
            S = fitness_map(model, prm, zk, y_full, y_full)
            _, reaches, _, _, _ = describe_region(S, y_full, y_full, zk, args.touch)
            g, lam, v = local_selection(model, prm, zk)
            print(f"  {col:5d}   ({zk[0]:.4f}, {zk[1]:.4f}) {np.linalg.norm(g):8.3g} {lam:9.3g} "
                  f"  ({v[0]:+.2f}, {v[1]:+.2f}) {'yes' if reaches else 'no':>12}")
            ax = axes[row, col]
            panel(ax, S, [args.x_min, x_max, args.x_min, x_max], zk,
                  f"$p$ = {p:g}, $q$ = {q:g}" if col == 0 else None)
            ax.plot(*path.T, color="0.45", lw=0.6, zorder=3)
            ax.text(0.97, 0.97, f"{col}\n$\\lambda$ = {lam:.2g}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6)
            ax.set(xticks=[0, 0.25, 0.5], yticks=[0, 0.25, 0.5])
            if row < len(points) - 1:
                ax.set_xticklabels([])
            if col:
                ax.set_yticklabels([])
    for ax in axes[-1]:
        ax.set_xlabel("$y_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$y_2$")
    save(fig, args.out)


def heatmap_figure(args, model, s, points, y_full):
    """The full map (top row) and a zoom around the resident (bottom row) for every point."""
    x_max = s.x_max
    z, status = residents(model, points, args.b1, args.b2, s)

    n = len(points)
    fig, axes = plt.subplots(2, n, figsize=(DOUBLE, DOUBLE * 2.25 / n + 0.5), squeeze=False)
    print(f"b1' = {args.b1:g}, b2' = {args.b2:g}, x_min = {args.x_min:g}; s > 0 touches the resident if within "
          f"{args.touch:g}")
    print(f"{'p':>5} {'q':>5} {'resident z':>18} {'conv':>5} {'max s':>10} {'touches':>8} {'reaches opp.':>12} "
          f"{'islands':>8} {'gap':>7}")
    for k, ((p, q), zk) in enumerate(zip(points, z)):
        prm = dict(b1=args.b1, b2=args.b2, p=p, q=q)
        S = fitness_map(model, prm, zk, y_full, y_full)
        touches, reaches, islands, smax, gap = describe_region(S, y_full, y_full, zk, args.touch)
        print(f"{p:5g} {q:5g}   ({zk[0]:.4f}, {zk[1]:.4f}) {'yes' if status[k] == 1 else 'NO':>5} {smax:10.3g} "
              f"{'yes' if touches else 'no':>8} {'yes' if reaches else 'no':>12} {islands:8d} {gap:7.3f}")
        panel(axes[0, k], S, [args.x_min, x_max, args.x_min, x_max], zk, f"$p$ = {p:g}, $q$ = {q:g}")

        lo1, hi1 = max(args.x_min, zk[0] - args.zoom), min(x_max, zk[0] + args.zoom)
        lo2, hi2 = max(args.x_min, zk[1] - args.zoom), min(x_max, zk[1] + args.zoom)
        y1z, y2z = np.linspace(lo1, hi1, 301), np.linspace(lo2, hi2, 301)
        panel(axes[1, k], fitness_map(model, prm, zk, y1z, y2z), [lo1, hi1, lo2, hi2], zk)
        axes[1, k].set_aspect("auto")

    for ax in axes[1]:
        ax.set_xlabel("$y_1$")
    for row in axes:
        row[0].set_ylabel("$y_2$")
    letter(axes[0, 0], "a")
    letter(axes[1, 0], "b")
    save(fig, args.out)


def main():
    journal()
    args = parse_args()
    points = [tuple(float(v) for v in pt.split(",")) for pt in args.points]
    for p, q in points:
        if not q < p:
            print(f"warning: p = {p:g}, q = {q:g} does not have q < p")
    model = models.quadratic(flat_benefit=True)
    s = engine.Settings(**{**model.settings, "x_min": args.x_min, "start": (tuple(args.start),),
                           "lam_min": 1e9, "max_steps": 400_000})        # lam_min huge: never split
    y_full = np.linspace(args.x_min, s.x_max, args.grid)
    (path_figure if args.path else heatmap_figure)(args, model, s, points, y_full)


if __name__ == "__main__":
    main()
