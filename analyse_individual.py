"""Figures from run_individual_sim.py files, saved in --out-dir under the file's name.

  --record full:     each good's investment distribution across generations (<name>.png, replicate
                     --replicate), and with --video every individual in the (x1, x2) plane (<name>.mp4);
                     prints, per replicate, whether the population has settled (settled_table)
  --record summary:  one row per replicate: u and v histograms, var u and var v, the fractions at 0 and
                     x_max (<name>.pdf), and a table of the direction in which each replicate split first
u = (x1 + x2)/sqrt(2) is total investment, v = (x1 - x2)/sqrt(2) allocation between the goods.

Usage:  python analyse_individual.py individual_sim.npz [--video]
        python analyse_individual.py pilot_*.npz --out-dir pilot_figs
"""

import argparse
import os

import numpy as np

from coop.analysis import individual, regimes
from coop.analysis.individual import plt

SPLIT_SD = 0.05            # a direction has split once its sd exceeds this
BEFORE = 10                # records averaged for var_u / var_v
SETTLE_WINDOW = 0.1        # settled_table: the last 10% of records
LEAN_TOL = 0.05            # settled_table: |x1 - x2| above this leans to one good


def split(var_u, var_v, gen, threshold):
    """(direction, generation, mean var_u/var_v over the BEFORE records before the split, or the last BEFORE)."""
    sd_u, sd_v = np.sqrt(var_u), np.sqrt(var_v)
    over = (sd_u > threshold) | (sd_v > threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = var_u / var_v
    if not over.any():
        return "none", None, np.nanmean(ratio[-BEFORE:])
    k = np.argmax(over)
    direction = "total" if sd_u[k] >= sd_v[k] else "allocation"        # both in the same record: the larger
    return direction, gen[k], (np.nanmean(ratio[max(0, k - BEFORE):k]) if k else np.nan)


def settled_table(history, record_every):
    """Has each replicate settled? history: (replicate, record, individual, 2). Individuals grouped by lean
    (good 1: x1 - x2 > LEAN_TOL, good 2: < -LEAN_TOL, else balanced); each group's share and mean (x1, x2),
    and the 10/50/90% quantiles of x1 + x2, in the first and second half of the last SETTLE_WINDOW of
    records. Settled: the changes are small next to the differences between groups."""
    T = history.shape[1]
    w = max(2, round(SETTLE_WINDOW * T))
    halves = history[:, T - w:T - w // 2], history[:, T - w // 2:]
    print(f"settled? generations {(T - w + 1) * record_every}-{(T - w // 2) * record_every} -> "
          f"{(T - w // 2 + 1) * record_every}-{T * record_every}")
    for r in range(len(history)):
        print(f"  replicate {r}      {'share':>15s} {'mean x1':>15s} {'mean x2':>15s}")
        a, b = (h[r] for h in halves)
        for group, test in [("good 1", lambda d: d > LEAN_TOL), ("balanced", lambda d: np.abs(d) <= LEAN_TOL),
                            ("good 2", lambda d: d < -LEAN_TOL)]:
            cells = []
            for h in (a, b):
                inside = test(h[..., 0] - h[..., 1])
                mean = h[inside].mean(axis=0) if inside.any() else np.full(2, np.nan)
                cells.append((inside.mean(), *mean))
            print(f"    {group:13s}" + "".join(f" {x:6.3f} -> {y:6.3f}" for x, y in zip(*cells)))
        quantiles = [np.percentile(h.sum(axis=-1), [10, 50, 90]) for h in (a, b)]
        print("    total 10/50/90%:" + "".join(f" {x:.3f} -> {y:.3f}" for x, y in zip(*quantiles)))


def summary_figure(d, gen, filename, threshold):
    R, N, x_max, step = d["var_u"].shape[0], int(d["pop_size"]), float(d["x_max"]), int(d["record_every"])
    gen_edges = np.append(gen - step / 2, gen[-1] + step / 2)
    fig, axes = plt.subplots(R, 4, figsize=(16, 2.2 * R + 0.6), squeeze=False, sharex=True)
    for r in range(R):
        for c, (h, edges, label) in enumerate([(d["hist_u"], d["u_edges"], "u (total)"),
                                               (d["hist_v"], d["v_edges"], "v (allocation)")]):
            m = axes[r, c].pcolormesh(gen_edges, edges, np.log1p(h[r].T.astype(float)), cmap="viridis", rasterized=True)
            axes[r, c].set_ylabel(label)
            fig.colorbar(m, ax=axes[r, c], label="log(1 + count)")
        ax = axes[r, 2]
        ax.plot(gen, d["var_u"][r], label="var u (total)")
        ax.plot(gen, d["var_v"][r], label="var v (allocation)")
        ax.axhline(threshold**2, color="grey", ls=":", lw=1, label=f"sd = {threshold:g}")
        ax.set_yscale("log")
        ax = axes[r, 3]
        for g in range(2):
            ax.plot(gen, d["n_zero"][r, :, g] / N, label=f"good {g + 1} at 0")
            ax.plot(gen, d["n_max"][r, :, g] / N, ls="--", label=f"good {g + 1} at {x_max:g}")
        ax.set_ylim(-0.02, 1.02)
        axes[r, 0].set_title(f"replicate {r}", loc="left", fontsize=9)
    axes[0, 2].legend(fontsize=7)
    axes[0, 3].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time (updates / N)")
    fig.suptitle(f"{os.path.basename(filename)}: b1' = {float(d['b1']):.3g}, b2' = {float(d['b2']):.3g}, "
                 f"p = {float(d['p']):g}, q = {float(d['q']):g}, rho = {float(d['rho']):g}, {regimes.rule(d)}")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def split_table(d, gen, threshold):
    x_max = float(d["x_max"])
    print(f"{'rep':>4} {'split':>10} {'generation':>11} {'var_u/var_v':>12} {'final at boundary':>18}")
    for r in range(d["var_u"].shape[0]):
        direction, g, ratio = split(d["var_u"][r], d["var_v"][r], gen, threshold)
        boundary = ((d["final"][r] == 0) | (d["final"][r] == x_max)).any(1).mean()   # at 0 or x_max in either good
        print(f"{r:>4} {direction:>10} {'-' if g is None else g:>11} {ratio:>12.3g} {boundary:>18.3f}")


def full_figures(d, name, out, args):
    every, x_max = int(d["record_every"]), float(d["x_max"])
    if not 0 <= args.replicate < len(d["final"]):
        raise SystemExit(f"{name}: --replicate {args.replicate}, but it has {len(d['final'])} replicate(s)")
    history = np.concatenate([d["pop0"][args.replicate][None], d["history"][args.replicate]])   # generation 0 first
    lines, e = regimes.caption(d, os.path.basename(name).removesuffix(".npz"), args.replicate)
    individual.plot_population(history, every, x_max, out + ".png", caption=lines, x_star=e["x_star"])
    if args.video:
        individual.population_video(history, every, x_max, out + ".mp4", args.fps, caption=lines, x_star=e["x_star"])
    print(f"\n{name}:\n  " + "\n  ".join(lines))
    settled_table(d["history"], every)


def summary_figures(d, name, out, args):
    gen = int(d["record_every"]) * np.arange(1, d["var_u"].shape[1] + 1)
    summary_figure(d, gen, out + ".pdf", args.sd_threshold)
    print(f"\n{name} (rho = {float(d['rho']):g}, split at sd > {args.sd_threshold:g}) -> {out}.pdf")
    split_table(d, gen, args.sd_threshold)


def main():
    ap = argparse.ArgumentParser(description="figures from run_individual_sim.py files")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--replicate", type=int, default=0, help="--record full: the replicate to plot")
    ap.add_argument("--video", action="store_true", help="--record full: also an .mp4 of every individual")
    ap.add_argument("--fps", type=int, default=25, help="--video: frames (records) per second")
    ap.add_argument("--sd-threshold", type=float, default=SPLIT_SD, help="--record summary: sd at which a "
                                                                          "direction counts as split")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.files:
        d = individual.load(name)
        out = os.path.join(args.out_dir, os.path.basename(name).removesuffix(".npz"))
        figures = full_figures if str(d["record"]) == "full" else summary_figures
        figures(d, name, out, args)


if __name__ == "__main__":
    main()
