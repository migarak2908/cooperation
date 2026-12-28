"""Oligomorphic stochastic simulation (coop/sim/oss_id.py) of the quadratic model: R replicates of one parameter
set, all advanced together, in float64. The results file is rewritten after every settled test and at the end,
so a stopped session keeps what has been done; replicates that had stopped by then are complete.

Saves per replicate: z, f (final strains and shares), group_share, group_mean, n_groups, label, reason (why it
stopped), invasions, t (time), attempts, overshoots, coexistence (mutants that joined as a new strain),
most_strains, plus the parameters and settings.

Usage:  python run_oss.py --flat-benefit --b1 1.35 --b2 1.2 --p 0.7 --q 0.75 --start 0.125 0.125 --replicates 10
"""

import argparse
import os
import time
from dataclasses import asdict

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

from coop.sim import oss_id
from coop.sim.models import make_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flat-benefit", action="store_true", help="the benefit stays at its maximum past its peak")
    for name in ("b1", "b2", "p", "q"):
        ap.add_argument(f"--{name}", type=float, required=True)
    ap.add_argument("--start", type=float, nargs=2, required=True, metavar=("X1", "X2"))
    ap.add_argument("--mutation-std", type=float, default=oss_id.Settings.sigma)
    ap.add_argument("--mu", type=float, default=oss_id.Settings.mu, help="mutation probability per update")
    ap.add_argument("--n", type=int, default=oss_id.Settings.n, help="population size")
    ap.add_argument("--K", type=float, default=oss_id.Settings.K, help="strength of selection in the Fermi rule")
    ap.add_argument("--replicates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="oss.npz")
    return ap.parse_args()


def main():
    args = parse_args()
    model = make_model("quadratic", flat_benefit=args.flat_benefit)
    s = oss_id.Settings(sigma=args.mutation_std, mu=args.mu, n=args.n, z_max=model.settings["x_max"], K=args.K)
    R = args.replicates
    prm = {name: np.full(R, getattr(args, name)) for name in ("b1", "b2", "p", "q")}
    keys = jax.vmap(lambda r: jax.random.fold_in(jax.random.key(args.seed), r))(np.arange(R))
    meta = dict(model=model.tag, **{k: v[0] for k, v in prm.items()}, start=np.array(args.start), seed=args.seed,
                caption=oss_id.describe(s), **asdict(s))
    print("running on:", jax.devices())
    print(f"{model.tag}, {dict((k, v[0]) for k, v in prm.items())}, start {tuple(args.start)}, {R} replicates")

    def save(out):
        part = args.out.removesuffix(".npz") + ".part.npz"
        np.savez(part, **out, **meta)
        os.replace(part, args.out)

    t = time.time()
    out = oss_id.simulate(model.payoff, prm, np.tile(args.start, (R, 1)), keys, s, on_chunk=save)
    save(out)
    print(f"{time.time() - t:.1f} s; saved {args.out}")
    for r in range(R):
        n = out["n_groups"][r]
        groups = "; ".join(f"({x1:.4f}, {x2:.4f}) {sh:.3f}" for (x1, x2), sh in
                           zip(out["group_mean"][r, :n], out["group_share"][r, :n]))
        print(f"  {r:3d} {out['label'][r]:34s} {out['reason'][r]:12s} invasions {out['invasions'][r]:5d} "
              f"joined {out['coexistence'][r]:4d} most strains {out['most_strains'][r]}  {groups}")


if __name__ == "__main__":
    main()
