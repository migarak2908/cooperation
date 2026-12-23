"""Compare the OSS after Ito & Dieckmann 2007 (coop/sim/oss_id.py) with the current OSS (coop/sim/oss.py)
at a few points of the glyph grid (paper/run_oss_glyphs.py): theta columns 17 to 22 of the grid and
b2' = 0.75 and 1.075, from both starts (s0 = 0 and 0.5), REPLICATES runs each, quadratic model with flat
benefit, float64.

Runs go in batches of one algorithm and one start; after every batch OUT_DIR/compare_oss.csv is rewritten
(one row per run) and a finished batch is skipped on a rerun. Replicate r of point i has random key
fold_in(fold_in(seed, i), r) under both algorithms. At the end it prints, per point and start, the count of
each label under both algorithms (* where the shares differ by more than MARK), the count of each stopping
reason per point and algorithm, and each algorithm's wall time in this session; and writes a caption file.

Usage:  python paper/compare_oss.py --out-dir DIR
        python paper/compare_oss.py --out-dir DIR --smoke      (1 point, s0 = 0, 2 replicates)
"""

import argparse
import csv
import json
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coop.sim import oss_id
from archive import oss
from coop.sim.models import make_model
from run_oss_glyphs import B2_INTERVALS, R, SIGMA, THETA_INTERVALS, X_STAR, centres, point, start

# ---------- settings ----------
THETA_COLUMNS = range(17, 23)                       # indices into centres(THETA_INTERVALS)
B2_VALUES = [0.75, 1.075]
S0_VALUES = [0, 0.5]
REPLICATES = 50
SEED = 0
MARK = 0.2                                          # label shares differing by more: marked *
ALGORITHMS = ["oss", "oss_id"]
FIELDS = ["algorithm", "theta", "b2", "p", "q", "b1", "s0", "replicate", "label", "reason", "groups", "invasions",
          "t", "attempts", "overshoots", "coexistence", "most_strains"]


def points():
    thetas = [centres(THETA_INTERVALS)[i] for i in THETA_COLUMNS]
    b2s = [b for b in centres(B2_INTERVALS) if any(abs(b - v) < 1e-9 for v in B2_VALUES)]
    return [(t, b) for t in thetas for b in b2s]


def progress(algorithm, s0):
    """Prints, after every settled test: runs stopped and why, invasions of the runs still going, time."""
    t0 = time.time()

    def show(res):
        reasons = res["reason"]
        going = reasons == "running"
        stopped = ", ".join(f"{r} {int((reasons == r).sum())}" for r in sorted(set(reasons[~going])))
        inv = res["invasions"][going]
        print(f"  {algorithm}, s0 = {s0:g}: {int((~going).sum())}/{len(reasons)} stopped ({stopped or 'none'}); "
              + (f"still going: invasions median {int(np.median(inv))}, max {int(inv.max())}; " if going.any() else "")
              + f"{time.time() - t0:.0f} s", flush=True)

    return show


def run_batch(algorithm, pts, s0, replicates, model):
    """Every replicate of the points pts from start s0; returns the CSV rows."""
    idx = np.repeat(np.arange(len(pts)), replicates)
    rep = np.tile(np.arange(replicates), len(pts))
    thetas, b2s = np.array(pts)[idx].T
    p, q, b1 = np.array([point(t, b) for t, b in zip(thetas, b2s)]).T
    root = jax.random.key(SEED)
    keys = jax.vmap(lambda i, r: jax.random.fold_in(jax.random.fold_in(root, i), r))(idx, rep)
    prm = dict(b1=b1, b2=b2s, p=p, q=q)
    starts = np.tile(start(s0), (len(idx), 1))
    if algorithm == "oss":
        s = oss.Settings(sigma=SIGMA, z_max=model.settings["x_max"], s_min=oss.S_MIN_X64)
        res = oss.simulate(model.payoff, prm, starts, keys, s, on_chunk=progress(algorithm, s0))
    else:
        res = oss_id.simulate(model.payoff, prm, starts, keys, oss_id.Settings(sigma=SIGMA, z_max=model.settings["x_max"]),
                              on_chunk=progress(algorithm, s0))
    rows = []
    for j in range(len(idx)):
        n = res["n_groups"][j]
        groups = [[float(m[0]), float(m[1]), float(sh)] for m, sh in zip(res["group_mean"][j, :n], res["group_share"][j, :n])]
        row = dict(algorithm=algorithm, theta=repr(float(thetas[j])), b2=repr(float(b2s[j])), p=repr(float(p[j])),
                   q=repr(float(q[j])), b1=repr(float(b1[j])), s0=s0, replicate=int(rep[j]), label=res["label"][j],
                   reason=res["reason"][j], groups=json.dumps(groups), invasions=int(res["invasions"][j]))
        if algorithm == "oss_id":
            row.update(t=float(res["t"][j]), attempts=int(res["attempts"][j]), overshoots=int(res["overshoots"][j]),
                       coexistence=int(res["coexistence"][j]),
                       most_strains=int(res["most_strains"][j]))
        rows.append(row)
    return rows


def save(rows, path):
    part = path + ".part"
    with open(part, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(part, path)


def write_caption(path, replicates):
    a, b = oss.Settings(sigma=SIGMA, s_min=oss.S_MIN_X64), oss_id.Settings(sigma=SIGMA)
    with open(path, "w") as fh:
        fh.write(
            f"Quadratic model with flat benefit, float64. Points at angle theta around p = q = 1: p = 1 + {R} cos(theta), "
            f"q = 1 + {R} sin(theta), theta = {', '.join(f'{t:.2f}' for t in sorted({t for t, _ in points()}))} degrees "
            f"(glyph grid columns {THETA_COLUMNS.start} to {THETA_COLUMNS.stop - 1}); b2' = "
            f"{', '.join(f'{b:g}' for b in B2_VALUES)}; b1' = 1 + 2 x* (2 b2' - 1) with x* = {X_STAR}. Starts: one strain "
            f"at (x*(1 + s0), x*(1 - s0)), s0 = {', '.join(f'{s:g}' for s in S0_VALUES)}. {replicates} replicates per "
            f"point, start and algorithm; mutation sd {SIGMA} in each good, investments in [0, 0.5].\n"
            f"oss (coop/sim/oss.py, after Ito & Dieckmann 2014): {a.n_proposals} candidate mutants per invasion, one "
            f"chosen with probability proportional to its invasion fitness (at or below {a.s_min:g} counts as 0); the "
            f"new population is the smallest subset of strains plus mutant at equal payoffs that no left-out strain can "
            f"invade; at most {a.max_strains} strains (the two closest merged); settled when the groups are unchanged "
            f"over {oss.SETTLE_WINDOW} invasions; at most {a.max_invasions} invasions.\n"
            f"oss_id (coop/sim/oss_id.py, after Ito & Dieckmann 2007, Appendix, asexual model): per-capita growth is the "
            f"replicator equation, df_i/dt = f_i (W(z_i) - Wbar), with birth rate 1 for every strain, so death rate = "
            f"1 - (W - Wbar) and a mutant invades with probability max(0, W(mutant) - Wbar). Mutation probability mu = "
            f"{b.mu}, population size n = {b.n}. Attempts are scaled for speed without changing the process: with c = "
            f"min(1, {oss_id.SCALE_MARGIN:g} x the largest invasion fitness on a grid of offsets 0, "
            f"{', '.join(f'+-{x:g}' for x in oss_id.GRID_STEPS[1:])} sigma in each good around every strain), a "
            f"mutant is accepted with "
            f"probability max(0, W(mutant) - Wbar)/c and each attempt takes a waiting time -ln(rho)/(mu n c); a run "
            f"with c <= {oss_id.C_MIN:g} has no invader. An accepted "
            f"mutant replaces its parent if, with the mutant in the parent's place, every share at equal payoffs is "
            f"above eps = 1/n = {b.eps:g} and the parent's payoff is below the population average; otherwise it joins "
            f"at share eps and the replicator equation is run until it settles, deleting strains below eps. At most "
            f"{oss_id.MAX_STRAINS} strains (no merging). A run stops when its groups are unchanged over "
            f"{oss_id.SETTLE_EVERY} of its invasions, after {oss_id.MAX_FAILS:,} failed (scaled) attempts in a row, after "
            f"{oss_id.MAX_INVASIONS} invasions, or when it would need more strains.\n"
            f"Groups (both): strains within {oss.GROUP_DIST:g} sigma of each other, single linkage; labelled by "
            f"coop.sim.oss.classify.\n")


def report(rows, pts, s0_values, replicates):
    key = lambda r: (r["theta"], r["b2"])
    print("\nlabels per point and start (count under oss | oss_id; * share differs by more than "
          f"{MARK:g})")
    for t, b in pts:
        p, q, _ = point(t, b)
        for s0 in s0_values:
            mine = [r for r in rows if key(r) == (repr(t), repr(b)) and float(r["s0"]) == s0]
            labels = sorted({r["label"] for r in mine})
            cells = []
            for lab in labels:
                n = {a: sum(r["label"] == lab for r in mine if r["algorithm"] == a) for a in ALGORITHMS}
                mark = "*" if abs(n["oss"] - n["oss_id"]) / replicates > MARK else ""
                cells.append(f"{lab} {n['oss']} | {n['oss_id']}{mark}")
            print(f"  theta {t:6.2f}  b2' {b:5.3f}  (p {p:.3f}, q {q:.3f})  s0 {s0:g}: " + "; ".join(cells))

    print("\nstopping reasons per point (both starts)")
    for t, b in pts:
        for a in ALGORITHMS:
            mine = [r["reason"] for r in rows if key(r) == (repr(t), repr(b)) and r["algorithm"] == a]
            print(f"  theta {t:6.2f}  b2' {b:5.3f}  {a:7s}: " + ", ".join(f"{x} {mine.count(x)}" for x in sorted(set(mine))))
    ours = [r for r in rows if r["algorithm"] == "oss_id"]
    print(f"\noss_id attempts with W - Wbar above the scale c: {sum(int(r['overshoots']) for r in ours)} "
          f"(of {sum(int(r['attempts']) for r in ours)} attempts)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true", help="1 point, s0 = 0, 2 replicates")
    args = ap.parse_args()

    pts, s0_values, replicates = points(), S0_VALUES, REPLICATES
    if args.smoke:
        pts, s0_values, replicates = pts[:1], [0], 2
    os.makedirs(args.out_dir, exist_ok=True)
    name = os.path.join(args.out_dir, "compare_oss" + ("_smoke" if args.smoke else ""))
    settings = dict(points=pts, s0=s0_values, replicates=replicates, sigma=SIGMA, seed=SEED)
    if os.path.exists(f"{name}_settings.json"):
        with open(f"{name}_settings.json") as fh:
            if json.load(fh) != json.loads(json.dumps(settings)):
                raise SystemExit(f"{name}_settings.json holds other settings; use another --out-dir")
    else:
        with open(f"{name}_settings.json", "w") as fh:
            json.dump(settings, fh)

    model = make_model("quadratic", flat_benefit=True)
    rows = []
    if os.path.exists(f"{name}.csv"):
        with open(f"{name}.csv") as fh:
            rows = list(csv.DictReader(fh))
    print("running on:", jax.devices())
    wall = {}
    for a in ALGORITHMS:
        for s0 in s0_values:
            if sum(r["algorithm"] == a and float(r["s0"]) == s0 for r in rows) == len(pts) * replicates:
                print(f"{a}, s0 = {s0:g}: done")
                continue
            rows = [r for r in rows if not (r["algorithm"] == a and float(r["s0"]) == s0)]
            t = time.time()
            rows += run_batch(a, pts, s0, replicates, model)
            wall[a] = wall.get(a, 0) + time.time() - t
            save(rows, f"{name}.csv")
            print(f"{a}, s0 = {s0:g}: {len(pts) * replicates} runs in {time.time() - t:.0f} s", flush=True)

    write_caption(f"{name}_caption.txt", replicates)
    report(rows, pts, s0_values, replicates)
    print("\nwall time this session: " + (", ".join(f"{a} {t:.0f} s" for a, t in wall.items()) or "nothing run"))
    print(f"saved {name}.csv and {name}_caption.txt")


if __name__ == "__main__":
    main()
