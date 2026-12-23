"""Compare the engine with and without settled shares and share speed: the quadratic model with flat benefit
over the p_q_near_one sweep (b1' = 1.522, b2' = 1.5), 64-bit, from two starts, in four versions:
    old:            settled_shares off, share_speed off (the engine before settled shares)
    settled only:   settled_shares on,  share_speed off
    speed only:     settled_shares off, share_speed on
    both (default): settled_shares on,  share_speed on
Each run's final groups are labelled with coop.sim.groups.classify. Prints, per start: the count of each label
in each version, the grid points whose label differs from the old engine's (up to 20 listed), the runs not
converged and the settled-shares counters; and each version's wall time. Saves nothing.

Usage:  python paper/compare_engine_shares.py            (n = 41)
        python paper/compare_engine_shares.py --n 3      (smoke test)
"""

import argparse
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coop.sim import engine, models, sweeps
from coop.sim.groups import classify
from run_simulation import settings_for

STARTS = ((0.11, 0.05), (0.1305, 0.1305))
VERSIONS = {"old": dict(settled_shares=False, share_speed=False),
            "settled only": dict(settled_shares=True, share_speed=False),
            "speed only": dict(settled_shares=False, share_speed=True),
            "both (default)": dict(settled_shares=True, share_speed=True)}
LISTED = 20                                          # differing grid points listed per version and start


def labels(r, z_max):
    """Label of every run, laid out (start, q, p), from its final groups."""
    xs, fs = r["xs"][:, 0, 0], r["fs"][:, 0, 0]       # (start, q, p, slot, 2), (start, q, p, slot)
    out = np.empty(fs.shape[:3], object)
    for idx in np.ndindex(out.shape):
        alive = fs[idx] > 0
        out[idx] = classify(fs[idx][alive], xs[idx][alive], z_max)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=41, help="grid size per axis")
    args = ap.parse_args()

    model = models.make_model("quadratic", flat_benefit=True)
    sweep = sweeps.with_values(sweeps.SWEEPS["p_q_near_one"], {"b2": [1.5]})
    (_, q_axis), (_, p_axis) = sweep.grid
    q, p = q_axis.values(args.n), p_axis.values(args.n)
    out, wall = {}, {}
    for name, change in VERSIONS.items():
        s = settings_for(model, sweep, x64=True, start=STARTS, **change)
        print(f"\n=== {name}: settled_shares {s.settled_shares}, share_speed {s.share_speed}, x64 {s.x64} ===", flush=True)
        t = time.time()
        r = engine.simulate(model, sweep, s, args.n)
        wall[name] = time.time() - t
        out[name] = (r, labels(r, s.x_max))

    for k, start in enumerate(STARTS):
        print(f"\n================ start {start} ================")
        found = sorted({lab for _, lab in out.values() for lab in lab[k].ravel()})
        print(f"{'label':40s}" + "".join(f"{v:>16s}" for v in VERSIONS))
        for lab in found:
            print(f"{lab:40s}" + "".join(f"{int((out[v][1][k] == lab).sum()):16d}" for v in VERSIONS))
        old = out["old"][1][k]
        for name in VERSIONS:
            r, lab = out[name][0], out[name][1][k]
            print(f"\n{name}: runs not converged {int((r['status'][k] == 2).sum())}; split groups that died out "
                  f"before moving cascade_dist {int(r['died_splits'][k].sum())}; unstable shares found "
                  f"{int(r['unstable'][k].sum())}; solves that did not settle {int(r['unsettled'][k].sum())}")
            if name == "old":
                continue
            differ = np.argwhere(lab != old)
            print(f"  grid points labelled differently from the old engine: {len(differ)} of {old.size}")
            for i, j in differ[:LISTED]:
                print(f"    p = {p[j]:.4f}, q = {q[i]:.4f}: old {old[i, j]!r} -> {lab[i, j]!r}")

    print("\nwall time: " + ", ".join(f"{name} {t:.0f} s" for name, t in wall.items()))


if __name__ == "__main__":
    main()
