"""OSS runs (coop/sim/oss_id.py) on a (theta, b2') grid from two starts, to see where the outcome depends on
the start and where on chance. Points are placed as in paper/run_oss_glyphs.py (R = 0.2, x* = 0.1305).

Both starts are one strain with the same total investment, below that at x*; only the lean differs:
    clear lean     (0.12, 0.08)
    near balance   (0.105, 0.095)
A lean towards good 2 is the mirror image, so it isn't run.

OUT_DIR/oss_leans.csv has one row per run: outcome is the label with "one good" split into "good 1" and
"good 2"; groups are the final groups as a JSON list of [x1, x2, share]. It is rewritten after every batch,
and a rerun skips the points already saved.

Usage:  python paper/run_oss_leans.py --out-dir DIR --test        (6 points, 2 replicates)
        python paper/run_oss_leans.py --out-dir DIR
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import Counter

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coop.sim import oss_id
from coop.sim.models import make_model
from paper.run_oss_glyphs import check_settings, load, point

# ---------- settings ----------
STARTS = {"clear lean": (0.12, 0.08), "near balance": (0.105, 0.095)}
THETAS = np.arange(202.5, 405, 5)                   # none on a boundary (206.57, 225, 386.57)
B2S = np.round(np.arange(0.55, 1.6, 0.1), 2)
EXTRA = [(t, b) for t in (207.5, 212.5, 217.5, 222.5) for b in (0.8, 0.9)]      # where both directions split
REPLICATES = 10
SEED = 0
BATCH = 1000                                        # runs per batch
HEARTBEAT = 15                                      # seconds between "still working" lines
FIELDS = ["theta", "b2", "p", "q", "b1", "start", "replicate", "outcome", "reason", "groups"]


def outcome(label, groups):
    """The label, with "one good" replaced by the good."""
    if label != "one good":
        return label
    return "good 1" if sum((x1 - x2) * share for x1, x2, share in groups) > 0 else "good 2"


def clock(seconds):
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"


def start_heartbeat(t0):
    """Print a line every HEARTBEAT seconds: time elapsed and how often shares have been settled so far (0 while
    the code compiles)."""
    count, original = [0], oss_id.settle_joined

    def counted(*args):
        count[0] += 1
        return original(*args)

    def beat():
        while True:
            time.sleep(HEARTBEAT)
            doing = f"shares settled {count[0]} times" if count[0] else "compiling, or before the first new strain"
            print(f"    ... working, elapsed {clock(time.time() - t0)}, {doing}", flush=True)

    oss_id.settle_joined = counted
    threading.Thread(target=beat, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--K", type=float, default=oss_id.Settings.K)
    ap.add_argument("--batch", type=int, default=BATCH, help="runs advanced together")
    ap.add_argument("--test", action="store_true", help="6 points, 2 replicates")
    args = ap.parse_args()

    grid = [(float(t), float(b)) for t in THETAS for b in B2S] + EXTRA
    R = REPLICATES
    if args.test:
        grid, R = [(t, b) for t in (212.5, 242.5, 392.5) for b in (0.75, 1.25)], 2
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "oss_leans.csv")
    s = oss_id.Settings(K=args.K)
    model = make_model("quadratic", flat_benefit=True)
    check_settings(os.path.join(args.out_dir, "oss_leans_settings.json"),
                   dict(K=s.K, sigma=s.sigma, starts={k: list(v) for k, v in STARTS.items()}, replicates=R, seed=SEED))

    # a job is one run: (point number, theta, b2', start, replicate)
    jobs = [(i, t, b, k, r) for i, (t, b) in enumerate(grid) for k in range(len(STARTS)) for r in range(R)]
    rows, names, xs = load(path), list(STARTS), list(STARTS.values())
    done = {(float(r["theta"]), float(r["b2"]), r["start"], int(r["replicate"])) for r in rows}
    todo = [j for j in jobs if (j[1], j[2], names[j[3]], j[4]) not in done]
    print("running on:", jax.devices())
    print(f"{len(grid)} points x {len(STARTS)} starts x {R} replicates = {len(jobs)} runs; "
          f"{len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)

    root, t0 = jax.random.key(SEED), time.time()
    start_heartbeat(t0)
    batches = [todo[k:k + args.batch] for k in range(0, len(todo), args.batch)]
    finished = 0
    for n, batch in enumerate(batches, 1):
        i, t, b, k, r = (np.array(c) for c in zip(*batch))
        p, q, b1 = np.array([point(*z) for z in zip(t, b)]).T
        keys = jax.vmap(lambda i, k, r: jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(root, i), k), r))(i, k, r)

        def progress(res):                          # called after every settled test
            stopped = int((res["reason"] != "running").sum())
            print(f"  batch {n}/{len(batches)}: {stopped}/{len(batch)} runs finished, most invasions so far "
                  f"{int(res['invasions'].max())}, elapsed {clock(time.time() - t0)}", flush=True)

        res = oss_id.simulate(model.payoff, dict(b1=b1, b2=b, p=p, q=q), np.array(xs)[k], keys, s, on_chunk=progress)
        for j in range(len(batch)):
            m = res["n_groups"][j]
            groups = [[float(x1), float(x2), float(sh)] for (x1, x2), sh in zip(res["group_mean"][j, :m], res["group_share"][j, :m])]
            rows.append(dict(theta=float(t[j]), b2=float(b[j]), p=p[j], q=q[j], b1=b1[j], start=names[k[j]],
                             replicate=int(r[j]), outcome=outcome(res["label"][j], groups), reason=res["reason"][j],
                             groups=json.dumps(groups)))
        with open(path + ".part", "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(path + ".part", path)
        finished += len(batch)
        spent = time.time() - t0
        print(f"BATCH {n}/{len(batches)} SAVED: {100 * finished / len(todo):.0f}% done, elapsed {clock(spent)}, "
              f"about {clock(spent / finished * (len(todo) - finished))} left", flush=True)

    print("\noutcomes per point (clear lean | near balance)")
    counts = {}
    for row in rows:
        counts.setdefault((float(row["theta"]), float(row["b2"])), {}).setdefault(row["start"], Counter())[row["outcome"]] += 1
    show = lambda c: ", ".join(f"{name} {m}" for name, m in c.most_common())
    for (t, b), c in sorted(counts.items()):
        print(f"  theta {t:5.1f}  b2' {b:4.2f}:  " + "  |  ".join(show(c.get(name, Counter())) for name in names))
    print("stop reasons:", dict(Counter(str(row["reason"]) for row in rows)))
    print("saved", path)


if __name__ == "__main__":
    main()
