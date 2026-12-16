"""Oligomorphic stochastic simulation (coop/sim/oss.py) of the quadratic model: R replicates of one parameter
set, all advanced together. The results file is rewritten after every chunk of invasions, so a stopped
session keeps what has been done; replicates that had stopped by then are complete.

Saves per replicate: z, f (final strains and frequencies), group_share, group_mean, n_groups, label,
reason (why it stopped), invasions, merges, multiple_equilibria, no_equilibrium, first_two_groups
(invasion after which two groups first coexisted, -1: never), plus the parameters and settings.

Usage:  python run_oss.py --flat-benefit --b1 1.35 --b2 1.2 --p 0.7 --q 0.75 --start 0.125 0.125 --replicates 10
"""

import argparse
import os
import time
from dataclasses import asdict, fields

import jax
import numpy as np


def parse_args():
    from coop.sim import oss
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flat-benefit", action="store_true", help="the benefit stays at its maximum past its peak")
    for name in ("b1", "b2", "p", "q"):
        ap.add_argument(f"--{name}", type=float, required=True)
    ap.add_argument("--start", type=float, nargs=2, required=True, metavar=("X1", "X2"))
    ap.add_argument("--mutation-std", type=float, default=oss.Settings.sigma)
    ap.add_argument("--replicates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x64", action="store_true", help="64-bit floats (default 32-bit)")
    ap.add_argument("--out", default="oss.npz")
    for field in fields(oss.Settings):
        if field.name not in ("sigma", "z_max", "s_min"):
            ap.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    ap.add_argument("--s-min", type=float, help=f"default {oss.S_MIN:g}, with --x64 {oss.S_MIN_X64:g}")
    return ap.parse_args()


def main():
    args = parse_args()
    jax.config.update("jax_enable_x64", args.x64)             # before any array is made
    from coop.sim import oss
    from coop.sim.models import make_model

    model = make_model("quadratic", flat_benefit=args.flat_benefit)
    if args.s_min is None:
        args.s_min = oss.S_MIN_X64 if args.x64 else oss.S_MIN
    s = oss.Settings(sigma=args.mutation_std, z_max=model.settings["x_max"],
                     **{f.name: getattr(args, f.name) for f in fields(oss.Settings) if f.name not in ("sigma", "z_max")})
    R = args.replicates
    prm = {name: np.full(R, getattr(args, name)) for name in ("b1", "b2", "p", "q")}
    keys = jax.vmap(lambda r: jax.random.fold_in(jax.random.key(args.seed), r))(np.arange(R))
    meta = dict(model=model.tag, **{k: v[0] for k, v in prm.items()}, start=np.array(args.start), seed=args.seed,
                x64=args.x64, **asdict(s))
    print("running on:", jax.devices())
    print(f"{model.tag}, {dict((k, v[0]) for k, v in prm.items())}, start {tuple(args.start)}, {R} replicates")

    def save(out):
        part = args.out.removesuffix(".npz") + ".part.npz"
        np.savez(part, **out, **meta)
        os.replace(part, args.out)

    t = time.time()
    out = oss.simulate(model.payoff, prm, np.tile(args.start, (R, 1)), keys, s, on_chunk=save)
    print(f"{time.time() - t:.1f} s; saved {args.out}")
    for r in range(R):
        n = out["n_groups"][r]
        groups = "; ".join(f"({x1:.4f}, {x2:.4f}) {sh:.3f}" for (x1, x2), sh in
                           zip(out["group_mean"][r, :n], out["group_share"][r, :n]))
        print(f"  {r:3d} {out['label'][r]:28s} {out['reason'][r]:10s} invasions {out['invasions'][r]:5d} "
              f"merges {out['merges'][r]:3d} multiple {out['multiple_equilibria'][r]:3d} "
              f"no eq. {out['no_equilibrium'][r]:3d}  {groups}")


if __name__ == "__main__":
    main()
