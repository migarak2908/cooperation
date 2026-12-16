"""Classifies the final population of every replicate in the outcome_p{p}_s{s0}.npz files of
run_outcome_grid.py, from two measures (no clustering):
  f_plus: the fraction of individuals with x1 > x2
  s_bar:  the mean over individuals of |x1 - x2|/(x1 + x2)  (an individual with x1 + x2 = 0 counts as 0)
and, in this order:
  generalists         s_bar < GENERALIST_S_BAR
  one good            f_plus < ONE_GOOD_F or f_plus > 1 - ONE_GOOD_F
  division of labour  DOL_F_LOW <= f_plus <= DOL_F_HIGH
  other               anything else
Saves DIR/outcome_classification.csv (p, s0, replicate, f_plus, s_bar, outcome), prints every run
classified as other, and the count of each outcome per (p, s0).
With --check, instead reports per run the change in f_plus and s_bar over the last CHECK_FRACTION of the
run (from the snapshot nearest that point to the final population).

Usage:  python paper/classify_outcomes.py DIR
        python paper/classify_outcomes.py DIR --check
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

# ---------- settings ----------
GENERALIST_S_BAR = 0.2
ONE_GOOD_F = 0.05
DOL_F_LOW, DOL_F_HIGH = 0.25, 0.75
OUTCOMES = ["division of labour", "one good", "generalists", "other"]
CHECK_FRACTION = 0.1                                # --check: the last 10% of the run
CSV_NAME = "outcome_classification.csv"
PATTERN = re.compile(r"outcome_p([0-9.]+)_s([0-9.]+)\.npz$")


def measures(pop):
    """pop (..., individuals, 2) -> f_plus, s_bar (...), and the number of individuals with x1 + x2 = 0."""
    x1, x2 = pop[..., 0].astype(float), pop[..., 1].astype(float)
    total = x1 + x2
    zero = total <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(zero, 0.0, np.abs(x1 - x2) / total)
    return (x1 > x2).mean(axis=-1), s.mean(axis=-1), zero.sum(axis=-1)


def classify(f_plus, s_bar):
    if s_bar < GENERALIST_S_BAR:
        return "generalists"
    if f_plus < ONE_GOOD_F or f_plus > 1 - ONE_GOOD_F:
        return "one good"
    if DOL_F_LOW <= f_plus <= DOL_F_HIGH:
        return "division of labour"
    return "other"


def files(folder):
    """[(p, s0, path)] of the run files, sorted by s0 then p."""
    found = []
    for path in glob.glob(os.path.join(folder, "outcome_p*_s*.npz")):
        m = PATTERN.search(os.path.basename(path))
        if m:
            found.append((float(m.group(1)), float(m.group(2)), path))
    if not found:
        raise SystemExit(f"no outcome_p*_s*.npz files in {folder}")
    return sorted(found, key=lambda t: (t[1], t[0]))


def finals(path):
    with np.load(path) as d:
        final = d["final"]
    return final[None] if final.ndim == 2 else final            # (replicates, individuals, 2)


def print_thresholds():
    print("thresholds, applied in this order:")
    print(f"  generalists         s_bar < {GENERALIST_S_BAR}")
    print(f"  one good            f_plus < {ONE_GOOD_F} or f_plus > {1 - ONE_GOOD_F:g}")
    print(f"  division of labour  {DOL_F_LOW} <= f_plus <= {DOL_F_HIGH}")
    print("  other               anything else\n")


def run_classification(folder):
    print_thresholds()
    rows = []
    for p, s0, path in files(folder):
        f_plus, s_bar, zero = measures(finals(path))
        for r in range(len(f_plus)):
            if zero[r]:
                print(f"note: p = {p:g}, s0 = {s0:g}, replicate {r}: {zero[r]} individuals with x1 + x2 = 0 (counted as 0 in s_bar)")
            rows.append(dict(p=p, s0=s0, replicate=r, f_plus=float(f_plus[r]), s_bar=float(s_bar[r]),
                             outcome=classify(f_plus[r], s_bar[r])))

    out = os.path.join(folder, CSV_NAME)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["p", "s0", "replicate", "f_plus", "s_bar", "outcome"])
        w.writeheader()
        for row in rows:
            w.writerow({**row, "p": f"{row['p']:g}", "s0": f"{row['s0']:g}",
                        "f_plus": f"{row['f_plus']:.4f}", "s_bar": f"{row['s_bar']:.4f}"})
    print(f"saved {out} ({len(rows)} runs)\n")

    other = [row for row in rows if row["outcome"] == "other"]
    print(f"runs classified as other: {len(other)}")
    for row in other:
        print(f"  p = {row['p']:g}, s0 = {row['s0']:g}, replicate {row['replicate']}: "
              f"f_plus = {row['f_plus']:.4f}, s_bar = {row['s_bar']:.4f}")

    print("\ncount of each outcome per (p, s0):")
    print(f"  {'p':>5s} {'s0':>5s}  " + "  ".join(f"{o:>18s}" for o in OUTCOMES))
    for p, s0 in sorted({(row["p"], row["s0"]) for row in rows}, key=lambda t: (t[1], t[0])):
        cell = [row["outcome"] for row in rows if row["p"] == p and row["s0"] == s0]
        print(f"  {p:5g} {s0:5g}  " + "  ".join(f"{cell.count(o):18d}" for o in OUTCOMES))


def run_check(folder):
    print(f"change over the last {CHECK_FRACTION:.0%} of each run (final population minus the snapshot nearest "
          f"{1 - CHECK_FRACTION:.0%} of the run):")
    print(f"  {'p':>5s} {'s0':>5s} {'rep':>3s}  {'gen from':>8s} {'f_plus':>15s} {'d f_plus':>9s} "
          f"{'s_bar':>15s} {'d s_bar':>9s}")
    for p, s0, path in files(folder):
        with np.load(path) as d:
            hist, final = d["history"], d["final"]
            every, gens = int(d["record_every"]), int(d["generations"])
        if final.ndim == 2:
            hist, final = hist[None], final[None]
        # snapshot k is at generation (k + 1) * every
        k = int(round((1 - CHECK_FRACTION) * gens / every)) - 1
        k = min(max(k, 0), hist.shape[1] - 1)
        f0, s0_bar, _ = measures(hist[:, k])
        f1, s1_bar, _ = measures(final)
        for r in range(len(f1)):
            print(f"  {p:5g} {s0:5g} {r:3d}  {(k + 1) * every:8d} {f0[r]:6.3f} -> {f1[r]:6.3f} {f1[r] - f0[r]:+9.4f} "
                  f"{s0_bar[r]:6.3f} -> {s1_bar[r]:6.3f} {s1_bar[r] - s0_bar[r]:+9.4f}")


def main():
    ap = argparse.ArgumentParser(description="classify the outcome-grid runs")
    ap.add_argument("folder", help="folder with the outcome_p*_s*.npz files")
    ap.add_argument("--check", action="store_true",
                    help=f"report the change in f_plus and s_bar over the last {CHECK_FRACTION:.0%} of each run instead")
    args = ap.parse_args()
    if args.check:
        run_check(args.folder)
    else:
        run_classification(args.folder)


if __name__ == "__main__":
    main()
