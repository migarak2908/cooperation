import argparse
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
at their frequency equilibrium, invaded by one mutant at a time; acceptance max(0, s(y)) / alpha with
alpha = largest payoff difference (run_individual_sim.payoff_range). Runs until no mutant within
3 sigma of any strain can invade (finished), or --max-rounds (capped).

Saves per run (leading replicate axis if --replicates > 1):
  z, f            final strains (max_strains + 1 slots, unused f = 0)
  rounds, status  rounds used; 1 finished, 2 capped, 3 overflow (more than --max-strains coexisted)
  n_accepted, n_back_to_one
  n_violations, max_violation_s   removed strains that could still invade, and the largest such s
  n_solve_failures                 equilibrium solves with non-finite frequencies (mutant rejected)
  coexist_round, coexist_z, coexist_f   first time two or more strains coexisted (round -1: never)
  rec_z, rec_f, rec_round, rec_n         snapshots every --record-every rounds (if > 0)
"""

MUTATION_STD = ibs.MUTATION_STD
MAX_STRAINS = 8
CHECK_EVERY = 1000
MAX_ROUNDS = 10 ** 7
RECORD_EVERY = 0
RECORD_REFUSE_GB = 2


def payoff_range(payoff, prm, x_max, n=21):
    # run_individual_sim.payoff_range for any model: largest minus smallest payoff over own and partner
    # strategies on an n x n grid of [0, x_max]^2
    v = jnp.linspace(0, x_max, n)
    traits = jnp.stack(jnp.meshgrid(v, v), axis=-1).reshape(-1, 2)
    payoffs = jax.vmap(lambda own: payoff(own, traits, prm))(traits)
    return float(payoffs.max() - payoffs.min())


def describe(z, f):
    live = np.flatnonzero(f > 0)
    live = live[np.argsort(-f[live])]
    lean = lambda a, b: "good 1" if a > b else ("good 2" if b > a else "balanced")
    return "; ".join(f"({z[k, 0]:.4f}, {z[k, 1]:.4f}) f {f[k]:.3f} [{lean(*z[k])}]" for k in live)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="oligomorphic stochastic simulation of the two-good game")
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
    ap.add_argument("--replicates", type=int, default=1, help="independent runs in parallel (leading axis if > 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-strains", type=int, default=MAX_STRAINS)
    ap.add_argument("--check-every", type=int, default=CHECK_EVERY, help="rounds between stopping checks")
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--record-every", type=int, default=RECORD_EVERY,
                    help="snapshot of all strains every this many rounds (0: final state only)")
    ap.add_argument("--out", default="oss.npz")
    args = ap.parse_args()
    if (args.mutation_std <= 0 or args.replicates < 1 or args.max_strains < 1 or args.check_every < 1
            or args.max_rounds < 1 or args.record_every < 0):
        raise SystemExit("need --mutation-std > 0, --replicates >= 1, --max-strains >= 1, --check-every >= 1, "
                         "--max-rounds >= 1, --record-every >= 0")
    prm = {name: getattr(args, name) for name in model.params}
    x_max = model.settings.get("x_max", ibs.X_MAX)
    if not all(0 <= x <= x_max for x in args.start):
        raise SystemExit(f"--start must be inside [0, {x_max:g}]^2")
    R = args.replicates
    n_rec = args.max_rounds // args.record_every if args.record_every else 0
    gb = R * n_rec * (args.max_strains + 1) * 3 * 8 / 1e9
    if gb > RECORD_REFUSE_GB:
        raise SystemExit(f"snapshots would take {gb:.1f} GB (limit {RECORD_REFUSE_GB}); use a larger --record-every")

    print("running on:", jax.devices())
    print("payoff checks:")
    check_payoff(model)
    if model.name == "quadratic" and model.options.get("flat_benefit") and not model.options.get("flat_cost"):
        alpha = ibs.payoff_range(prm, x_max)                    # run_individual_sim's own function
        assert abs(alpha - payoff_range(model.payoff, prm, x_max)) < 1e-9
    else:
        alpha = payoff_range(model.payoff, prm, x_max)          # its algorithm, on this model's payoff
    print(f"model {model.tag}, params {prm}, alpha = {alpha:.6f}, sigma = {args.mutation_std:g}, "
          f"start {tuple(args.start)}")

    key = jax.random.key(args.seed)
    keys = jnp.stack([key] + [jax.random.fold_in(key, r) for r in range(1, R)])
    run = oss.make_oss(model.payoff, prm, alpha, args.mutation_std, x_max, args.max_strains,
                       args.check_every, args.max_rounds, args.record_every)
    t = time.time()
    out = jax.jit(jax.vmap(run, in_axes=(0, None)))(keys, jnp.array(args.start, jnp.float64))
    out = {k: np.asarray(v) for k, v in out.items()}
    seconds = time.time() - t

    print(f"\n{R} run(s) in {seconds:.1f} s (including compilation)")
    print(f"{'rep':>3} {'status':>8} {'rounds':>10} {'accepted':>8} {'viol':>4} {'coexist at':>10} {'->1':>3}  final strains")
    for r in range(R):
        print(f"{r:>3} {oss.STATUS_NAMES[int(out['status'][r])]:>8} {out['rounds'][r]:>10} "
              f"{out['n_accepted'][r]:>8} {out['n_violations'][r]:>4} {out['coexist_round'][r]:>10} "
              f"{out['n_back_to_one'][r]:>3}  {describe(out['z'][r], out['f'][r])}")
    print(f"capped: {int((out['status'] == oss.CAPPED).sum())}, overflow: {int((out['status'] == oss.OVERFLOW).sum())}, "
          f"solver violations: {int(out['n_violations'].sum())}"
          + (f" (largest s {out['max_violation_s'].max():.2e})" if out['n_violations'].sum() else "")
          + f", solve failures: {int(out['n_solve_failures'].sum())}")

    squeeze = (lambda a: a[0]) if R == 1 else (lambda a: a)
    np.savez(args.out, **{k: squeeze(v) for k, v in out.items()}, alpha=alpha, model=model.tag, **prm,
             x_max=x_max, start=np.array(args.start), mutation_std=args.mutation_std, replicates=R, seed=args.seed,
             max_strains=args.max_strains, check_every=args.check_every, max_rounds=args.max_rounds,
             record_every=args.record_every, f_min=oss.F_MIN, s_tol=oss.S_TOL, seconds=seconds)
    print(f"saved {args.out}")
