"""OSS runs (coop/sim/oss_numba.py, the Numba version of coop/sim/oss_id.py) on a (theta, b2') grid from two
starts, to see where the outcome depends on the start and where on chance. Points are placed as in
paper/run_oss_glyphs.py (R = 0.2, x* = 0.1305).

Both starts are one strain with the same total investment, below that at x*; only the lean differs:
    clear lean     (0.12, 0.08)
    near balance   (0.105, 0.095)
A lean towards good 2 is the mirror image, so it isn't run.

Runs are spread over --workers CPU cores (default all), one run at a time per core; a free core takes the next
run. Each run has its own random generator, seeded from (SEED, point, start, replicate), so the results don't
depend on the number of workers or the order. Progress is printed every 10 seconds.

OUT_DIR/oss_leans.csv has one row per run: outcome is the label with "one good" split into "good 1" and
"good 2"; groups are the final groups as a JSON list of [x1, x2, share]. It is saved every minute, at the end
and on Ctrl+C, and a rerun skips the runs already saved.

Usage:  python paper/run_oss_leans.py --out-dir DIR --test        (6 points, 2 replicates)
        python paper/run_oss_leans.py --out-dir DIR
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coop.sim import oss_id, oss_numba
from coop.sim.groups import GROUP_DIST, classify
from paper.run_oss_glyphs import check_settings, load, point

# ---------- settings ----------
STARTS = {"clear lean": (0.12, 0.08), "near balance": (0.105, 0.095)}
THETAS = np.arange(202.5, 405, 5)                   # none on a boundary (206.57, 225, 386.57)
B2S = np.round(np.arange(0.55, 1.6, 0.1), 2)
EXTRA = [(t, b) for t in (207.5, 212.5, 217.5, 222.5) for b in (0.8, 0.9)]      # where both directions split
REPLICATES = 10
SEED = 0
PRINT_EVERY = 10                                    # seconds between progress lines
SAVE_EVERY = 60                                     # seconds between saves
FIELDS = ["theta", "b2", "p", "q", "b1", "start", "replicate", "outcome", "reason", "groups"]


def outcome(label, groups):
    """The label, with "one good" replaced by the good."""
    if label != "one good":
        return label
    return "good 1" if sum((x1 - x2) * share for x1, x2, share in groups) > 0 else "good 2"


def clock(seconds):
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"


def one(job, s):
    """One run: job = (point number, theta, b2', start number, replicate) -> its CSV row."""
    i, theta, b2, k, r = job
    p, q, b1 = point(theta, b2)
    rng = np.random.default_rng([SEED, i, k, r])
    z, f, _, _, reason = oss_numba.run_one(rng, b1, b2, p, q, list(STARTS.values())[k], s)
    shares, means = oss_numba.groups(z, f, GROUP_DIST * s.sigma)
    groups = [[float(x1), float(x2), float(sh)] for (x1, x2), sh in zip(means, shares)]
    return dict(theta=theta, b2=b2, p=p, q=q, b1=b1, start=list(STARTS)[k], replicate=r,
                outcome=outcome(classify(shares, means, s.z_max), groups), reason=reason, groups=json.dumps(groups))


def save(rows, path):
    with open(path + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--K", type=float, default=oss_id.Settings.K)
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="runs at once, one per CPU core")
    ap.add_argument("--test", action="store_true", help="6 points, 2 replicates")
    args = ap.parse_args()

    grid = [(float(t), float(b)) for t in THETAS for b in B2S] + EXTRA
    R = REPLICATES
    if args.test:
        grid, R = [(t, b) for t in (212.5, 242.5, 392.5) for b in (0.75, 1.25)], 2
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "oss_leans.csv")
    s = oss_id.Settings(K=args.K)
    check_settings(os.path.join(args.out_dir, "oss_leans_settings.json"),
                   dict(algorithm="oss_numba", K=s.K, sigma=s.sigma, starts={k: list(v) for k, v in STARTS.items()},
                        replicates=R, seed=SEED))

    # a job is one run: (point number, theta, b2', start number, replicate)
    jobs = [(i, t, b, k, r) for i, (t, b) in enumerate(grid) for k in range(len(STARTS)) for r in range(R)]
    rows, names = load(path), list(STARTS)
    done = {(float(r["theta"]), float(r["b2"]), r["start"], int(r["replicate"])) for r in rows}
    todo = [j for j in jobs if (j[1], j[2], names[j[3]], j[4]) not in done]
    print(f"{len(grid)} points x {len(STARTS)} starts x {R} replicates = {len(jobs)} runs; "
          f"{len(jobs) - len(todo)} already done, {len(todo)} to run, on {args.workers} workers", flush=True)

    t0 = last_print = last_save = time.time()
    finished = 0
    pool = ThreadPoolExecutor(args.workers)
    pending = {pool.submit(one, job, s) for job in todo}
    try:
        while pending:
            ready, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            rows += [future.result() for future in ready]
            finished += len(ready)
            now = time.time()
            if now - last_print >= PRINT_EVERY:
                left = f"about {clock((now - t0) / finished * (len(todo) - finished))} left" if finished else "first runs"
                print(f"  {finished}/{len(todo)} runs done, elapsed {clock(now - t0)}, {left}", flush=True)
                last_print = now
            if now - last_save >= SAVE_EVERY:
                save(rows, path)
                last_save = now
    except KeyboardInterrupt:
        save(rows, path)
        print(f"\nstopped: {finished} runs saved in {path}; the runs in progress are dropped, rerun to continue")
        os._exit(130)                                # the runs in progress can't be interrupted
    pool.shutdown()
    save(rows, path)
    print(f"all {len(todo)} runs done in {clock(time.time() - t0)}")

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
