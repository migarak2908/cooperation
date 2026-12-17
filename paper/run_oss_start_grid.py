"""OSS runs (coop/sim/oss.py) over the benefit interaction p and the starting allocation s0 = (x1 - x2)/(x1 + x2),
at q = 0.8 where the balanced allocation is not convergence stable (q < p). Same b1', b2', flat benefit and
starting total 2x* as the individual-based outcome grid (paper/run_outcome_grid.py): every run starts as one
strain at (x*(1 + s0), x*(1 - s0)). float64, REPLICATES runs per (p, s0), advanced together in batches of
whole cells (--batch runs at most; 17,600 at once needs about 14 GB of GPU memory).

Saves OUT_DIR/oss_start_grid.npz (one row per finished run: p, s0, replicate, label, reason, invasions) after
every chunk of invasions; a (p, s0) whose replicates have all stopped is skipped on a rerun. At the end writes
OUT_DIR/oss_start_grid.csv, one row per (p, s0) with the counts, and OUT_DIR/oss_start_grid_caption.txt.
Replicate r of (p, s0) has random key fold_in(fold_in(seed, cell), r), cell being its place in the full grid,
so a cell's runs are the same whichever cells run with it.

With --fine: p from 0.80 to 1.00 in steps of 0.002 and s0 from 0 to 1 in steps of 0.02, 10 replicates, no
p = 1.05 control (51,510 runs); files oss_start_grid_fine.* instead, so both grids can share a folder.

Usage:  python paper/run_oss_start_grid.py --out-dir DIR
        python paper/run_oss_start_grid.py --out-dir DIR --p 0.85 0.9 --s0 0 0.05 --replicates 10   (test)
        python paper/run_oss_start_grid.py --out-dir DIR --fine
        python paper/run_oss_start_grid.py --out-dir DIR2 --fine --mutation-std 0.01 --p 0.84 0.842 --s0 0 0.02
"""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop.sim import oss
from coop.sim.models import make_model
from run_outcome_grid import B1, B2, X_STAR

# ---------- settings ----------
Q = 0.8
P_VALUES = [round(0.80 + 0.01 * i, 2) for i in range(21)] + [1.05]      # 0.80 ... 1.00, and 1.05 as a control
S0_VALUES = [0, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1]
REPLICATES = 100
SIGMA = 0.005
SEED = 0
BATCH = 4000                                        # runs per batch (about 3 GB of GPU memory in float64)
DOL = ("division of labour", "division of labour + generalists")


@dataclass(frozen=True)
class Grid:
    name: str                  # file prefix
    p: list
    s0: list
    replicates: int
    digits: int                # decimals of p in the caption and printout


GRIDS = {"coarse": Grid("oss_start_grid", P_VALUES, S0_VALUES, REPLICATES, 2),
         "fine": Grid("oss_start_grid_fine", [round(0.80 + 0.002 * i, 3) for i in range(101)],
                      [round(0.02 * i, 2) for i in range(51)], 10, 3)}


def start(s0):
    return X_STAR * (1 + s0), X_STAR * (1 - s0)


def pick(values, allowed, flag):
    out = [next((a for a in allowed if abs(a - v) < 1e-9), None) for v in values]
    if None in out:
        raise SystemExit(f"{flag}: {values} not all in {allowed}")
    return out


def load(path):
    """Rows of finished runs saved so far (empty arrays if none)."""
    if not os.path.exists(path):
        return dict(p=np.zeros(0), s0=np.zeros(0), replicate=np.zeros(0, int), label=np.zeros(0, "U40"),
                    reason=np.zeros(0, "U20"), invasions=np.zeros(0, int))
    with np.load(path) as d:
        return {k: d[k] for k in ("p", "s0", "replicate", "label", "reason", "invasions")}


def done_cells(rows, R):
    """(p, s0) whose R replicates have all finished."""
    cells = {}
    for p, s0 in zip(rows["p"], rows["s0"]):
        cells[(float(p), float(s0))] = cells.get((float(p), float(s0)), 0) + 1
    return {c for c, n in cells.items() if n >= R}


def check_settings(folder, grid, settings):
    path = os.path.join(folder, f"{grid.name}_settings.json")
    if os.path.exists(path):
        with open(path) as fh:
            saved = json.load(fh)
        if saved != settings:
            raise SystemExit(f"{folder} holds runs made with {saved}; use those settings or another --out-dir")
    else:
        with open(path, "w") as fh:
            json.dump(settings, fh)


def write_csv(rows, path, grid, R):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["p", "s0", "runs", "division_of_labour_all", "division_of_labour", "division_of_labour_generalists",
                    "one_good", "other", "capped"])
        for p in grid.p:
            for s0 in grid.s0:
                m = (np.abs(rows["p"] - p) < 1e-9) & (np.abs(rows["s0"] - s0) < 1e-9)
                if m.sum() < R:
                    continue
                lab = rows["label"][m]
                dol = [int((lab == d).sum()) for d in DOL]
                one = int((lab == "one good").sum())
                w.writerow([p, s0, int(m.sum()), sum(dol), *dol, one, int(m.sum()) - sum(dol) - one,
                            int((rows["reason"][m] == "capped").sum())])


def write_caption(path, grid, s, R):
    n_runs = len(grid.p) * len(grid.s0) * R
    with open(path, "w") as fh:
        fh.write(f"OSS (coop/sim/oss.py), quadratic model with flat benefit, b1' = {B1}, b2' = {B2}, q = {Q}; "
                 f"x* = {X_STAR:.4f}.\n"
                 f"Each run starts as one strain at (x*(1 + s0), x*(1 - s0)), total 2x* = {2 * X_STAR:.4f}.\n"
                 + p_and_s0(grid) +
                 f"{R} replicates per (p, s0) ({n_runs} runs). Mutation sd {s.sigma} in each good, investments in "
                 f"[0, {s.z_max}]; {s.n_proposals} candidate mutants per invasion; at most {s.max_strains} strains; "
                 f"invasion fitness at or below {s.s_min:g} counts as 0; at most {s.max_invasions} invasions; "
                 f"float64.\n"
                 f"A run stops when no candidate can invade, when its groups (strains within {s.group_dist:g} sd, "
                 f"single linkage) stay the same over {oss.SETTLE_WINDOW} invasions, or at the invasion cap.\n"
                 f"Division of labour counts runs labelled 'division of labour' and 'division of labour + "
                 f"generalists'.\n")


def p_and_s0(grid):
    if grid.name == "oss_start_grid":
        return (f"p = {', '.join(f'{p:.2f}' for p in grid.p)}; "
                f"s0 = {', '.join(f'{v:g}' for v in grid.s0)}.\n")
    return (f"p from {grid.p[0]:g} to {grid.p[-1]:g} in steps of {grid.p[1] - grid.p[0]:.3g} ({len(grid.p)} values); "
            f"s0 from {grid.s0[0]:g} to {grid.s0[-1]:g} in steps of {grid.s0[1] - grid.s0[0]:.3g} "
            f"({len(grid.s0)} values).\n")


def run_batch(cells, grid, R, saved, path, model, s, t0):
    """Runs R replicates of each (p, s0) in cells, saving after every chunk; returns the saved rows."""
    p_run = np.repeat([c[0] for c in cells], R)
    s0_run = np.repeat([c[1] for c in cells], R)
    rep = np.tile(np.arange(R), len(cells))
    cell_id = np.repeat([grid.p.index(p) * len(grid.s0) + grid.s0.index(v) for p, v in cells], R)
    root = jax.random.key(SEED)
    keys = jax.vmap(lambda c, r: jax.random.fold_in(jax.random.fold_in(root, c), r))(cell_id, rep)
    starts = np.array([start(v) for v in s0_run])
    prm = dict(b1=np.full(len(rep), B1), b2=np.full(len(rep), B2), p=p_run, q=np.full(len(rep), Q))
    rows = saved

    def save(out):
        nonlocal rows
        fin = out["reason"] != "running"
        new = dict(p=p_run[fin], s0=s0_run[fin], replicate=rep[fin], label=out["label"][fin],
                   reason=out["reason"][fin], invasions=out["invasions"][fin])
        rows = {k: np.concatenate([saved[k], new[k]]) for k in new}
        part = path.removesuffix(".npz") + ".part.npz"
        np.savez(part, **rows)
        os.replace(part, path)
        print(f"  {time.time() - t0:6.0f} s: {int(fin.sum())} of {len(fin)} runs in this batch finished", flush=True)

    oss.simulate(model.payoff, prm, starts, keys, s, on_chunk=save)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fine", action="store_true", help="the fine grid (see above)")
    ap.add_argument("--p", type=float, nargs="+", help="columns to run (default all)")
    ap.add_argument("--s0", type=float, nargs="+", help="rows to run (default all)")
    ap.add_argument("--replicates", type=int, help="default 100, with --fine 10")
    ap.add_argument("--mutation-std", type=float, default=SIGMA,
                    help=f"mutation sd in each good (default {SIGMA}); a different value needs its own --out-dir")
    ap.add_argument("--batch", type=int, default=BATCH,
                    help=f"runs advanced together, rounded down to whole cells (default {BATCH}; lower it if memory runs out)")
    args = ap.parse_args()
    grid = GRIDS["fine" if args.fine else "coarse"]
    ps = pick(args.p, grid.p, "--p") if args.p else grid.p
    s0s = pick(args.s0, grid.s0, "--s0") if args.s0 else grid.s0
    R = args.replicates or grid.replicates

    os.makedirs(args.out_dir, exist_ok=True)
    model = make_model("quadratic", flat_benefit=True)
    s = oss.Settings(sigma=args.mutation_std, z_max=model.settings["x_max"], s_min=oss.S_MIN_X64)
    check_settings(args.out_dir, grid, dict(q=Q, b1=B1, b2=B2, replicates=R, sigma=args.mutation_std, seed=SEED))
    path = os.path.join(args.out_dir, f"{grid.name}.npz")
    saved = load(path)
    done = done_cells(saved, R)
    cells = [(p, s0) for p in ps for s0 in s0s if (p, s0) not in done]
    print("running on:", jax.devices())
    print(f"q = {Q}, b1' = {B1}, b2' = {B2}, x* = {X_STAR:.4f}; {len(ps) * len(s0s)} cells, {len(done & set((p, v) for p in ps for v in s0s))} "
          f"already done, {len(cells)} to run x {R} replicates = {len(cells) * R} runs")

    # earlier rows of the cells about to run are dropped (they rerun in full, with the same keys)
    rerun = np.array([(float(p), float(v)) in set(cells) for p, v in zip(saved["p"], saved["s0"])], bool)
    saved = {k: v[~rerun] for k, v in saved.items()}
    per_batch = max(1, args.batch // R)
    t0 = time.time()
    for k in range(0, len(cells), per_batch):
        saved = run_batch(cells[k:k + per_batch], grid, R, saved, path, model, s, t0)
        print(f"batch {k // per_batch + 1}/{-(-len(cells) // per_batch)} done; {time.time() - t0:.0f} s so far",
              flush=True)

    rows = load(path)
    write_csv(rows, os.path.join(args.out_dir, f"{grid.name}.csv"), grid, R)
    write_caption(os.path.join(args.out_dir, f"{grid.name}_caption.txt"), grid, s, R)
    print("\n    p     s0  runs  DoL(all)  DoL  DoL+gen  one good  other  capped")
    with open(os.path.join(args.out_dir, f"{grid.name}.csv")) as fh:
        for r in csv.DictReader(fh):
            print(f"  {float(r['p']):.{grid.digits}f}  {float(r['s0']):5g}  {r['runs']:>4}  {r['division_of_labour_all']:>8}  "
                  f"{r['division_of_labour']:>3}  {r['division_of_labour_generalists']:>7}  {r['one_good']:>8}  "
                  f"{r['other']:>5}  {r['capped']:>6}")
    print(f"saved {path}, {grid.name}.csv and {grid.name}_caption.txt in {args.out_dir}")


if __name__ == "__main__":
    main()
