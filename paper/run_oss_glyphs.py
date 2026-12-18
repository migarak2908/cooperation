"""OSS runs (coop/sim/oss.py) on a (theta, b2') grid for the glyph figure (paper/plot_oss_glyphs.py).

Points sit at angle theta around p = q = 1 and at b2':
    p = 1 + R cos(theta),  q = 1 + R sin(theta),  b1' = 1 + 2 X_STAR (2 b2' - 1)
so the balanced singular point x* = (b1' - 1)/(4 b2' - 2) is X_STAR at every point. theta covers the full
circle from 45 to 405 degrees, both ends on the line q = p (p > 1). The allocation boundaries theta = 206.57
(q = (p + 1)/2), 225 (q = p) and 386.57 (q = (p + 1)/2 again), and the total-investment boundaries b2' = 0.5
and 1, split the grid into intervals; points sit evenly inside each interval, at lo + (i + 0.5)(hi - lo)/n,
so none is on a boundary.

Quadratic model with flat benefit, float64, REPLICATES runs per point, each starting as one strain at
(X_STAR (1 + s0), X_STAR (1 - s0)); s0 = 0 (balanced) and s0 = 0.5 are separate grids (--s0). Runs go in
batches of whole points; after every batch OUT_DIR/oss_glyphs_s{s0}.csv is rewritten (one row per run:
theta, b2, p, q, b1, s0, replicate, label, reason, and groups: the final groups as a JSON list of
[x1, x2, share], so runs can be relabelled without re-simulating), and a point whose runs are all saved is skipped on a
rerun. Replicate r of a point has random key fold_in(fold_in(seed, point), r).

Usage:  python paper/run_oss_glyphs.py --out-dir DIR --s0 0
        python paper/run_oss_glyphs.py --out-dir DIR --s0 0.5
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coop.sim import oss
from coop.sim.models import make_model

# ---------- settings ----------
R = 0.2                                             # distance of every point from p = q = 1
X_STAR = 0.1305                                     # balanced singular point, the same at every point
THETA_HALF = 180 + math.degrees(math.atan(0.5))     # 206.57: q = (p + 1)/2 ...
THETA_HALF_2 = THETA_HALF + 180                     # ... and 386.57 (26.57 + 360)
THETA_INTERVALS = [(45, THETA_HALF, 18), (THETA_HALF, 225, 2), (225, THETA_HALF_2, 18),
                   (THETA_HALF_2, 405, 2)]                                     # (lo, hi, columns)
B2_INTERVALS = [(0, 0.5, 3), (0.5, 1, 3), (1, 1.6, 4)]                         # (lo, hi, rows)
S0_VALUES = [0, 0.5]
REPLICATES = 50
SIGMA = 0.005
SEED = 0
BATCH = 4000                                        # runs per batch (whole points)
EXAMPLES = 3                                        # runs printed per label at the end
FIELDS = ["theta", "b2", "p", "q", "b1", "s0", "replicate", "label", "reason", "groups"]


def centres(intervals):
    return [lo + (i + 0.5) * (hi - lo) / n for lo, hi, n in intervals for i in range(n)]


def point(theta, b2):
    """(p, q, b1') at (theta, b2')."""
    t = math.radians(theta)
    return 1 + R * math.cos(t), 1 + R * math.sin(t), 1 + 2 * X_STAR * (2 * b2 - 1)


def start(s0):
    return X_STAR * (1 + s0), X_STAR * (1 - s0)


def check_settings(path, settings):
    if os.path.exists(path):
        with open(path) as fh:
            saved = json.load(fh)
        if saved != settings:
            raise SystemExit(f"{path} holds runs made with {saved}; use those settings or another --out-dir")
    else:
        with open(path, "w") as fh:
            json.dump(settings, fh)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def save(rows, path):
    part = path + ".part"
    with open(part, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(part, path)


def write_caption(path, s0, s):
    with open(path, "w") as fh:
        fh.write(f"OSS (coop/sim/oss.py), quadratic model with flat benefit. Points at angle theta around "
                 f"p = q = 1: p = 1 + {R} cos(theta), q = 1 + {R} sin(theta), theta from 45 to 405 degrees; "
                 f"b1' = 1 + 2 x* (2 b2' - 1) with x* = {X_STAR}, so the balanced singular point is x* at every "
                 f"point.\n"
                 f"Columns: {', '.join(f'{n} evenly inside [{lo:.2f}, {hi:.2f}]' for lo, hi, n in THETA_INTERVALS)} "
                 f"degrees; rows: {', '.join(f'{n} evenly inside [{lo:g}, {hi:g}]' for lo, hi, n in B2_INTERVALS)} "
                 f"in b2' (at lo + (i + 0.5)(hi - lo)/n, none on a boundary).\n"
                 f"Each run starts as one strain at (x*(1 + s0), x*(1 - s0)) with s0 = {s0:g}: "
                 f"({start(s0)[0]:.4f}, {start(s0)[1]:.4f}).\n"
                 f"{REPLICATES} replicates per point. Mutation sd {s.sigma} in each good, investments in [0, {s.z_max}]; "
                 f"{s.n_proposals} candidate mutants per invasion; at most {s.max_strains} strains; invasion fitness "
                 f"at or below {s.s_min:g} counts as 0; at most {s.max_invasions} invasions; float64.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--s0", type=float, required=True, choices=S0_VALUES, help="starting allocation")
    ap.add_argument("--batch", type=int, default=BATCH, help=f"runs per batch (default {BATCH})")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    name = os.path.join(args.out_dir, f"oss_glyphs_s{args.s0:g}")
    model = make_model("quadratic", flat_benefit=True)
    s = oss.Settings(sigma=SIGMA, z_max=model.settings["x_max"], s_min=oss.S_MIN_X64)
    check_settings(f"{name}_settings.json", dict(R=R, x_star=X_STAR, theta=THETA_INTERVALS, b2=B2_INTERVALS,
                                                 s0=args.s0, replicates=REPLICATES, sigma=SIGMA, seed=SEED))
    points = [(t, b) for t in centres(THETA_INTERVALS) for b in centres(B2_INTERVALS)]

    # points whose runs are all saved are skipped; the rows of any other point are dropped and rerun
    rows = load(f"{name}.csv")
    counts = {}
    for r in rows:
        counts[(r["theta"], r["b2"])] = counts.get((r["theta"], r["b2"]), 0) + 1
    done = {k for k, n in counts.items() if n >= REPLICATES}
    rows = [r for r in rows if (r["theta"], r["b2"]) in done]
    todo = [(i, t, b) for i, (t, b) in enumerate(points) if (repr(t), repr(b)) not in done]
    print("running on:", jax.devices())
    print(f"s0 = {args.s0:g}: {len(points)} points, {len(points) - len(todo)} done, {len(todo)} to run "
          f"x {REPLICATES} replicates = {len(todo) * REPLICATES} runs")

    examples = {}                                    # label -> up to EXAMPLES (point, groups) from this session
    others = {}                                      # point -> up to EXAMPLES groups of its "other" runs
    per_batch = max(1, args.batch // REPLICATES)
    t0 = time.time()
    for k in range(0, len(todo), per_batch):
        batch = todo[k:k + per_batch]
        idx = np.repeat([i for i, _, _ in batch], REPLICATES)
        rep = np.tile(np.arange(REPLICATES), len(batch))
        thetas, b2s = np.array(points)[idx].T
        p, q, b1 = np.array([point(t, b) for t, b in zip(thetas, b2s)]).T
        root = jax.random.key(SEED)
        keys = jax.vmap(lambda i, r: jax.random.fold_in(jax.random.fold_in(root, i), r))(idx, rep)
        prm = dict(b1=b1, b2=b2s, p=p, q=q)
        res = oss.simulate(model.payoff, prm, np.tile(start(args.s0), (len(idx), 1)), keys, s)

        for j in range(len(idx)):
            n = res["n_groups"][j]
            groups = (res["group_mean"][j, :n], res["group_share"][j, :n])
            rows.append(dict(theta=repr(float(thetas[j])), b2=repr(float(b2s[j])), p=repr(float(p[j])),
                             q=repr(float(q[j])), b1=repr(float(b1[j])), s0=args.s0, replicate=int(rep[j]),
                             label=res["label"][j], reason=res["reason"][j],
                             groups=json.dumps([[float(m[0]), float(m[1]), float(sh)] for m, sh in zip(*groups)])))
            found = examples.setdefault(res["label"][j], [])
            if len(found) < EXAMPLES:
                found.append((thetas[j], b2s[j], *groups))
            if res["label"][j] == "other":
                other = others.setdefault((float(thetas[j]), float(b2s[j])), [])
                if len(other) < EXAMPLES:
                    other.append(groups)
        save(rows, f"{name}.csv")
        print(f"batch {k // per_batch + 1}/{-(-len(todo) // per_batch)} done; {time.time() - t0:.0f} s", flush=True)

    write_caption(f"{name}_caption.txt", args.s0, s)

    print("\nper point: count of each label; runs capped")
    for t, b in points:
        mine = [r for r in rows if (r["theta"], r["b2"]) == (repr(t), repr(b))]
        labels = sorted({r["label"] for r in mine})
        print(f"  theta {t:6.2f}  b2' {b:5.3f}: " + ", ".join(f"{lab} {sum(r['label'] == lab for r in mine)}"
                                                         for lab in labels)
              + f"; capped {sum(r['reason'] == 'capped' for r in mine)}")

    print(f"\nfinal groups (mean x1, x2; share) of up to {EXAMPLES} runs per label (runs from this session only):")
    for label, found in examples.items():
        print(f"  {label}")
        for t, b, means, shares in found:
            print(f"    theta {t:6.2f}  b2' {b:5.3f}: " + "; ".join(f"({m[0]:.4f}, {m[1]:.4f}) {sh:.3f}"
                                                              for m, sh in zip(means, shares)))
    print('\npoints with "other" runs: count, and the final groups of up to '
          f'{EXAMPLES} of them (runs from this session only):')
    for t, b in points:
        n = sum(r["label"] == "other" for r in rows if (r["theta"], r["b2"]) == (repr(t), repr(b)))
        if n:
            print(f"  theta {t:6.2f}  b2' {b:5.3f}: {n} other")
            for means, shares in others.get((t, b), []):
                print("    " + "; ".join(f"({m[0]:.4f}, {m[1]:.4f}) {sh:.3f}" for m, sh in zip(means, shares)))
    print(f"\nsaved {name}.csv and {name}_caption.txt")


if __name__ == "__main__":
    main()
