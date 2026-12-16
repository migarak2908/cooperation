import argparse
import os
import time

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from coop.sim.models import OPTIONS, check_payoff, make_model
from coop.sim import oss
import run_individual_sim as ibs


"""
Oligomorphic stochastic simulation (coop/sim/oss.py; Ito & Dieckmann 2014, Eqs. 8a/9a): a few strains
at their frequency equilibrium, invaded by one mutant at a time. A proposed mutant is accepted with
probability max(0, s(y)) / bound, bound a local upper bound on s (2 x the largest s on a grid within
5 sigma of the strains); the new population comes from replicator dynamics, polished by a linear solve.
Proposals are not a time scale: the acceptance rate depends on the bound, which changes during a run.
The sequence of accepted mutants is what the simulation describes. Runs until no mutant within 3 sigma
of any strain can invade (finished), or --max-proposals (capped).

Saves per run (leading replicate axis if --replicates > 1):
  z, f                     final strains (max_strains + 1 slots, unused f = 0)
  n_proposals, status      proposals drawn (not time); 1 finished, 2 capped, 3 overflow (> --max-strains)
  n_accepted               accepted invasions
  n_unsettled              invasions whose replicator dynamics hit the 10^6-step safety net
  n_polish_skipped         invasions where the linear solve gave a non-positive frequency (replicator kept)
  seconds_proposing, seconds_replicator   wall time proposing (with the bound and checks) / replicator step
Replicates run one after another; each is saved to OUT_repNNN.npz as soon as it finishes, and a rerun
with the same --out skips those (they must have the same settings). OUT.npz collects all at the end.
  n_violations, max_violation_s   removed strains that could still invade, and the largest such s
  n_bound_raises           proposals with s above the bound (bound raised, rest of the batch discarded)
  max_replicator_steps     most replicator steps any invasion needed
  n_back_to_one            times the number of strains fell from 2 or more to 1
  coexist_proposal, coexist_z, coexist_f   first time two or more strains coexisted (-1: never)
  rec_z, rec_f, rec_proposal, rec_accepted, rec_n   snapshots every --record-every proposals (if > 0)
"""

MUTATION_STD = ibs.MUTATION_STD
MAX_STRAINS = 8
CHECK_EVERY = 1000
MAX_PROPOSALS = 10 ** 7
RECORD_EVERY = 0
RECORD_REFUSE_GB = 2


def describe(z, f):
    # the final strains grouped by side (oss.group_strains)
    return "; ".join(f"{side}: {g['share']:.3f} at ({g['mean'][0]:.4f}, {g['mean'][1]:.4f}) [{g['n']}]"
                     for side, g in oss.group_strains(z, f).items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="quadratic")
    for opt, text in OPTIONS.items():
        ap.add_argument(f"--{opt.replace('_', '-')}", action="store_true", help=text)
    pre, _ = ap.parse_known_args()
    model = make_model(pre.model, **{o: getattr(pre, o) for o in OPTIONS if getattr(pre, o)})
    defaults = ibs.prm if model.name == "quadratic" else {}
    for name in model.params:
        ap.add_argument(f"--{name}", type=float, default=defaults.get(name), required=name not in defaults)
    ap.add_argument("--start", type=float, nargs=2, default=ibs.START, metavar=("X1", "X2"),
                    help="the single starting strain")
    ap.add_argument("--mutation-std", type=float, default=MUTATION_STD, help="sigma of each good's mutation step")
    ap.add_argument("--replicates", type=int, default=1, help="independent runs, one after another (leading axis if > 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-strains", type=int, default=MAX_STRAINS)
    ap.add_argument("--check-every", type=int, default=CHECK_EVERY, help="proposals between stopping checks")
    ap.add_argument("--max-proposals", type=int, default=MAX_PROPOSALS,
                    help="cap on proposals (not a time scale: see above)")
    ap.add_argument("--record-every", type=int, default=RECORD_EVERY,
                    help="snapshot of all strains every this many proposals (0: final state only)")
    ap.add_argument("--out", default="oss.npz")
    args = ap.parse_args()
    if (args.mutation_std <= 0 or args.replicates < 1 or args.max_strains < 1 or args.check_every < 1
            or args.max_proposals < 1 or args.record_every < 0):
        raise SystemExit("need --mutation-std > 0, --replicates >= 1, --max-strains >= 1, --check-every >= 1, "
                         "--max-proposals >= 1, --record-every >= 0")
    prm = {name: getattr(args, name) for name in model.params}
    x_max = model.settings.get("x_max", ibs.X_MAX)
    if not all(0 <= x <= x_max for x in args.start):
        raise SystemExit(f"--start must be inside [0, {x_max:g}]^2")
    R = args.replicates
    n_rec = args.max_proposals // args.record_every if args.record_every else 0
    gb = R * n_rec * (args.max_strains + 1) * 3 * 8 / 1e9
    if gb > RECORD_REFUSE_GB:
        raise SystemExit(f"snapshots would take {gb:.1f} GB (limit {RECORD_REFUSE_GB}); use a larger --record-every")

    print("running on:", jax.devices())
    print("payoff checks:")
    check_payoff(model)
    print(f"model {model.tag}, params {prm}, sigma = {args.mutation_std:g}, "
          f"start {tuple(args.start)}")

    key = jax.random.key(args.seed)
    keys = jnp.stack([key] + [jax.random.fold_in(key, r) for r in range(1, R)])
    run = oss.make_oss(model.payoff, prm, args.mutation_std, x_max, args.max_strains,
                       args.check_every, args.max_proposals, args.record_every)
    meta = dict(model=model.tag, **prm, x_max=x_max, start=np.array(args.start), mutation_std=args.mutation_std,
                seed=args.seed, max_strains=args.max_strains, check_every=args.check_every,
                max_proposals=args.max_proposals, record_every=args.record_every, eps=oss.EPS,
                f_extinct=oss.F_EXTINCT, g_tol=oss.G_TOL, s_tol=oss.S_TOL,
                note="n_proposals counts proposals, not time: acceptance is s / bound, "
                     "bound a local, changing upper bound on s")

    def same(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and (np.array_equal(a, b) if a.dtype.kind in "USO" else np.allclose(a, b))

    # one file per replicate, written as soon as it finishes (to a temporary name, then renamed, so a
    # stopped run never leaves a half-written file); a rerun with the same --out skips the ones saved
    stem = args.out[:-4] if args.out.endswith(".npz") else args.out
    rep_file = lambda r: f"{stem}_rep{r:03d}.npz"
    start = jnp.array(args.start, jnp.float64)
    results = {}
    t_all = time.time()
    for r in range(R):
        if os.path.exists(rep_file(r)):
            d = dict(np.load(rep_file(r), allow_pickle=False))
            changed = [k for k, v in meta.items() if k not in d or not same(d[k], v)]
            if changed:
                raise SystemExit(f"{rep_file(r)} was saved with other settings ({', '.join(changed)}); "
                                 f"use another --out or delete it")
            print(f"replicate {r}: already saved in {rep_file(r)}, skipped")
            results[r] = d
            continue
        t = time.time()
        out = run(keys[r], start)
        tmp = rep_file(r)[:-4] + ".part.npz"
        np.savez(tmp, **out, **meta, replicate=r)
        os.replace(tmp, rep_file(r))
        print(f"replicate {r}: {oss.STATUS_NAMES[int(out['status'])]} after {int(out['n_proposals'])} proposals, "
              f"{time.time() - t:.1f} s; saved {rep_file(r)}", flush=True)
        results[r] = {**out, **meta}
    seconds = time.time() - t_all
    keys_out = [k for k in results[0] if k not in meta and k != "replicate"]
    out = {k: np.stack([np.asarray(results[r][k]) for r in range(R)]) for k in keys_out}

    print(f"\n{R} run(s); {seconds:.1f} s this session (including compilation)")
    print(f"{'rep':>3} {'status':>8} {'proposals':>11} {'accepted':>8} {'unsettled':>9} {'polish skip':>11} {'viol':>4} "
          f"{'raises':>6} {'->1':>3} {'t propose':>9} {'t replic':>8}  final strains by side: share at mean (x1, x2) [strains]")
    for r in range(R):
        print(f"{r:>3} {oss.STATUS_NAMES[int(out['status'][r])]:>8} {out['n_proposals'][r]:>11} "
              f"{out['n_accepted'][r]:>8} {out['n_unsettled'][r]:>9} {out['n_polish_skipped'][r]:>11} "
              f"{out['n_violations'][r]:>4} {out['n_bound_raises'][r]:>6} {out['n_back_to_one'][r]:>3} "
              f"{out['seconds_proposing'][r]:>8.1f}s {out['seconds_replicator'][r]:>7.1f}s  "
              f"{describe(out['z'][r], out['f'][r])}")
    n = lambda k: int(out[k].sum())
    print(f"capped: {int((out['status'] == oss.CAPPED).sum())}, overflow: {int((out['status'] == oss.OVERFLOW).sum())}, "
          f"unsettled invasions: {n('n_unsettled')}, violations: {n('n_violations')}"
          + (f" (largest s {out['max_violation_s'].max():.2e})" if n('n_violations') else "")
          + f", polish skipped: {n('n_polish_skipped')}, bound raises: {n('n_bound_raises')}, "
          f"most replicator steps: {int(out['max_replicator_steps'].max())}")

    squeeze = (lambda a: a[0]) if R == 1 else (lambda a: a)
    np.savez(args.out, **{k: squeeze(v) for k, v in out.items()}, **meta, replicates=R)
    print(f"saved {args.out} (all replicates)")
