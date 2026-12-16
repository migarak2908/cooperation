"""Individual-based runs for the outcome grid over the benefit interaction p and the starting allocation
s0 = (x1 - x2)/(x1 + x2), all at the starting total 2x*: every individual starts at (x*(1 + s0), x*(1 - s0)).
Calls run_individual_sim.py (unchanged) once per (p, s0) with REPLICATES replicates (independent
random streams from one seed), the whole population recorded every RECORD_EVERY generations.
Saves OUT_DIR/outcome_p{p}_s{s0}.npz, e.g. outcome_p0.82_s0.25.npz; a file that already exists is
skipped, so after a disconnect the same command carries on. Each run is written locally first and
copied when finished, so OUT_DIR (e.g. on Drive) never holds a half-written file.

Usage:  python paper/run_outcome_grid.py --out-dir DIR --s0 0 1              (the s0 = 0 and 1 rows)
        python paper/run_outcome_grid.py --out-dir DIR --s0 0.25 0.5 0.75    (the middle rows)
        python paper/run_outcome_grid.py --out-dir DIR --s0 0 --p 0.82 --dry-run
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

# ---------- settings ----------
Q, B1, B2 = 0.8, 1.522, 1.5
X_STAR = (B1 - 1) / (4 * B2 - 2)                    # 0.1305: total investment 2x* is evolutionarily stable (b2' > 1)
P_VALUES = [0.82, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
SEED_ORDER = [0.82, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20, 1.00]   # p = 1 added last: the others keep their seeds
S0_VALUES = [0, 0.25, 0.5, 0.75, 1]
REPLICATES = 5
GENERATIONS = 50_000                                # run length
LONG_P = [0.95, 1.00, 1.05]                         # selection on the shares is weak near p = 1 ...
LONG_GENERATIONS = 50_000                           # ... so these can run longer (first pass: the same)
RECORD_EVERY = 1000                                 # snapshot of the whole population every this many generations
SEED_BASE = 1000                                    # seed of (p, s0) = SEED_BASE + 10 * (index in SEED_ORDER) + s0 index
LOCAL_DIR = "/content" if os.path.isdir("/content") else "."    # where a run is written before it is copied

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def name(p, s0):
    return f"outcome_p{p:g}_s{s0:g}.npz"


def start(s0):
    return X_STAR * (1 + s0), X_STAR * (1 - s0)


def generations(p):
    return LONG_GENERATIONS if any(abs(p - lp) < 1e-9 for lp in LONG_P) else GENERATIONS


def command(p, s0, out):
    x1, x2 = start(s0)
    seed = SEED_BASE + 10 * SEED_ORDER.index(p) + S0_VALUES.index(s0)
    return [sys.executable, os.path.join(REPO, "run_individual_sim.py"),
            "--b1", f"{B1}", "--b2", f"{B2}", "--p", f"{p}", "--q", f"{Q}",
            "--start", f"{x1:.6f}", f"{x2:.6f}", "--generations", str(generations(p)),
            "--record-every", str(RECORD_EVERY), "--record", "full", "--replicates", str(REPLICATES),
            "--seed", str(seed), "--out", out]


def main():
    ap = argparse.ArgumentParser(description="individual-based runs for the (p, s0) outcome grid")
    ap.add_argument("--out-dir", required=True, help="folder for the outcome_p*_s*.npz files (e.g. on Drive)")
    ap.add_argument("--s0", type=float, nargs="+", default=S0_VALUES, help=f"rows to run (default all: {S0_VALUES})")
    ap.add_argument("--p", type=float, nargs="+", default=P_VALUES, help=f"columns to run (default all: {P_VALUES})")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--status", action="store_true", help="show which (p, s0) runs are done, without running any")
    args = ap.parse_args()

    for v, allowed, flag in [(args.s0, S0_VALUES, "--s0"), (args.p, P_VALUES, "--p")]:
        bad = [x for x in v if not any(abs(x - a) < 1e-9 for a in allowed)]
        if bad:
            raise SystemExit(f"{flag}: {bad} not in {allowed}")
    s0s = [next(a for a in S0_VALUES if abs(a - x) < 1e-9) for x in args.s0]
    ps = [next(a for a in P_VALUES if abs(a - x) < 1e-9) for x in args.p]

    if args.status:
        print("done (x) and not yet (.), rows s0, columns p:")
        print("        " + " ".join(f"{p:>5.2f}" for p in P_VALUES))
        for s0 in S0_VALUES:
            print(f"  {s0:5g} " + " ".join(f"{'x' if os.path.exists(os.path.join(args.out_dir, name(p, s0))) else '.':>5s}"
                                          for p in P_VALUES))
        raise SystemExit
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"q = {Q}, b1' = {B1}, b2' = {B2}, x* = {X_STAR:.4f}; {REPLICATES} replicates; "
          f"{GENERATIONS} generations ({LONG_GENERATIONS} at p = {LONG_P}); snapshot every {RECORD_EVERY}")
    todo = [(p, s0) for s0 in s0s for p in ps if not os.path.exists(os.path.join(args.out_dir, name(p, s0)))]
    print(f"{len(s0s) * len(ps) - len(todo)} of {len(s0s) * len(ps)} runs done already; {len(todo)} to run", flush=True)
    t_all, done_gens, total_gens = time.time(), 0, sum(generations(p) for p, _ in todo)
    for n, (p, s0) in enumerate(todo, 1):
        out = os.path.join(args.out_dir, name(p, s0))
        tmp = os.path.join(LOCAL_DIR, name(p, s0))
        cmd = command(p, s0, tmp)
        x1, x2 = start(s0)
        print(f">> [{n}/{len(todo)}] p = {p:g}, s0 = {s0:g}: start ({x1:.4f}, {x2:.4f}), "
              f"{generations(p)} generations", flush=True)
        if args.dry_run:
            print("   " + " ".join(cmd))
            continue
        t = time.time()
        subprocess.run(cmd, check=True)
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
        done_gens += generations(p)
        elapsed = time.time() - t_all
        left = elapsed / done_gens * (total_gens - done_gens)
        print(f"   saved {name(p, s0)} in {(time.time() - t) / 60:.1f} min; "
              f"{len(todo) - n} runs left, about {left / 60:.0f} min", flush=True)
    if not args.dry_run:
        print(f"ALL DONE: {len(todo)} runs in {(time.time() - t_all) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
