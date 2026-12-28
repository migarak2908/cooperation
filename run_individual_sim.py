"""Individual-based simulation of the two-good game (quadratic payoff, benefit flat past its peak), one
update at a time, in Numba.

N individuals, each with a strategy (x1, x2). One update:
  1. pick a focal individual i uniformly at random (independently each update)
  2. i meets a random partner (not i) and gets payoff P_i
  3. pick another random individual j (not i); j meets its own random partner (not j) and gets payoff P_j
  4. i takes j's whole strategy with a probability set by gap = P_j - P_i and the rule (--rule):
       fermi    1 / (1 + exp(-K gap))     (--K)
       doebeli  max(0, gap) / alpha       Doebeli, Hauert & Killingback (2004)
       linear   (1 + gap / alpha) / 2     the local update of Traulsen, Claussen & Hauert (2005)
     alpha is the largest minus the smallest payoff over every own and partner strategy on a 21 x 21
     grid of [0, X_MAX]^2
  5. whether or not it copied, with probability mu both goods of i mutate in one event, by sigma z1 and
     sigma (rho z1 + sqrt(1 - rho^2) z2), z1, z2 standard normal, then are clipped to [0, X_MAX]; rho > 0
     gives more variation in the total investment, rho < 0 more in the allocation between the goods
Every update sees the population as the previous one left it. Time is updates / N, so each individual is
updated once per unit of time on average.

This follows Doebeli, Hauert & Killingback (2004) (N = 10,000, mu = 0.01, sigma = 0.005, one interaction
per payoff), except for the two goods and, with fermi or linear, the copying rule, under which a lower
payoff can also be copied.

Replicates run in parallel threads (--workers), each with its own random generator.
--record full keeps the whole population every --record-every units of time; --record summary keeps
moments, edge counts and histograms of u = (x1 + x2)/sqrt(2) (total) and v = (x1 - x2)/sqrt(2)
(allocation). Figures: analyse_individual.py.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from math import exp, sqrt

import numpy as np
from numba import njit

POP_SIZE = 10_000
TRAITS = 2
GENERATIONS = 75_000                 # units of time; one is N updates
RECORD_EVERY = 100                   # save the population every this many units of time
MUTATION_PROB = 0.01                 # per update: both goods of the focal individual mutate in one event
MUTATION_STD = 0.005
K = 5.0                              # selection strength of the Fermi rule
RULES = {"fermi": 0, "doebeli": 1, "linear": 2}
X_MAX = 0.5
START = (0.1, 0.4)                   # every individual's (trait 1, trait 2) at time 0
HIST_BINS = 50                       # --record summary: bins of the u and v histograms
FULL_REFUSE_GB = 4                   # --record full: refuse a history bigger than this, warn above FULL_WARN_GB
FULL_WARN_GB = 1

DEFAULT_PRM = {"b1": 7 / 4.6, "b2": 1.5, "p": 0.98, "q": 0.984}


@njit(nogil=True)
def payoff(y1, y2, x1, x2, b1, b2, p, q):
    """Payoff of strategy (y1, y2) against a partner (x1, x2)."""
    m = (((x1 + y1)**p + (x2 + y2)**p) / 2)**(1/p)
    if b2 > 0:
        m = min(m, b1 / (2*b2))              # benefit flat past its peak
    c = ((y1**q + y2**q) / 2)**(1/q)
    return b1*m - b2*m**2 - c + c**2


def payoff_range(prm, x_max, n=21):
    """Largest payoff minus smallest, over every own and partner strategy in [0, x_max]^2 (n x n grid)."""
    v = np.linspace(0, x_max, n)
    grid = [(a, b) for a in v for b in v]
    payoffs = [payoff(*own, *partner, prm["b1"], prm["b2"], prm["p"], prm["q"]) for own in grid for partner in grid]
    return max(payoffs) - min(payoffs)


@njit(nogil=True)
def copy_probability(gap, rule, strength):
    """Probability that the focal individual copies one whose payoff is gap higher."""
    if rule == 0:
        return 1 / (1 + exp(-strength * gap))
    if rule == 1:
        return min(max(strength * gap, 0.0), 1.0)
    return min(max((1 + strength * gap) / 2, 0.0), 1.0)


@njit(nogil=True)
def other(rng, N, i):
    """A random index from 0 to N - 1 that isn't i."""
    k = int(rng.random() * (N - 1))
    return k + 1 if k >= i else k


@njit(nogil=True)
def advance(rng, pop, time, b1, b2, p, q, rule, strength, mu, sigma, rho, x_max):
    """time * N updates of pop (N, 2), in place."""
    N = len(pop)
    for _ in range(time * N):
        i = int(rng.random() * N)
        j = other(rng, N, i)
        a, b = other(rng, N, i), other(rng, N, j)          # their partners
        Pi = payoff(pop[i, 0], pop[i, 1], pop[a, 0], pop[a, 1], b1, b2, p, q)
        Pj = payoff(pop[j, 0], pop[j, 1], pop[b, 0], pop[b, 1], b1, b2, p, q)
        if rng.random() < copy_probability(Pj - Pi, rule, strength):
            pop[i, 0], pop[i, 1] = pop[j, 0], pop[j, 1]
        if rng.random() < mu:
            z1 = rng.standard_normal()
            z2 = rho*z1 + sqrt(1 - rho**2) * rng.standard_normal()
            pop[i, 0] = min(max(pop[i, 0] + sigma*z1, 0.0), x_max)
            pop[i, 1] = min(max(pop[i, 1] + sigma*z2, 0.0), x_max)


def hist_edges(x_max, bins=HIST_BINS):
    """Fixed bin edges covering every possible u and v for traits in [0, x_max]."""
    r = x_max / np.sqrt(2)
    return np.linspace(0, 2 * r, bins + 1), np.linspace(-r, r, bins + 1)


def summarise(pop, x_max, u_edges, v_edges):
    """pop (N, 2) -> dict of summaries of u and v."""
    u = (pop[:, 0] + pop[:, 1]) / np.sqrt(2)
    v = (pop[:, 0] - pop[:, 1]) / np.sqrt(2)
    du, dv = u - u.mean(), v - v.mean()

    def hist(a, edges):
        lo, hi, bins = edges[0], edges[-1], len(edges) - 1
        idx = np.clip(np.floor((a - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
        return np.bincount(idx, minlength=bins).astype(np.uint16)

    return {"mean_u": np.float32(u.mean()), "mean_v": np.float32(v.mean()),
            "var_u": np.float32((du**2).mean()), "var_v": np.float32((dv**2).mean()),
            "cov_uv": np.float32((du * dv).mean()),
            "n_zero": (pop == 0).sum(0).astype(np.int32), "n_max": (pop == x_max).sum(0).astype(np.int32),
            "hist_u": hist(u, u_edges), "hist_v": hist(v, v_edges)}


def start_population(rng, start, sd, rho, pop_size, x_max):
    """Every individual at start, plus correlated normal deviations if sd > 0, clipped to [0, x_max]."""
    pop = np.tile(np.array(start, float), (pop_size, 1))
    if sd > 0:
        z = rng.standard_normal((pop_size, TRAITS))
        pop += sd * np.stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]], axis=1)
        pop = np.clip(pop, 0, x_max)
    return pop


def run(r, rng, args, prm, strength):
    """One replicate. Returns (records, starting population, final population); records is a list of
    populations (full) or of summary dicts."""
    pop = start_population(rng, args.start, args.start_sd, args.start_rho, args.pop_size, X_MAX)
    pop0 = pop.copy()
    u_edges, v_edges = hist_edges(X_MAX)
    n_records = args.generations // args.record_every
    records, t0 = [], time.time()
    for k in range(n_records):
        advance(rng, pop, args.record_every, prm["b1"], prm["b2"], prm["p"], prm["q"], RULES[args.rule], strength,
                args.mutation_prob, args.mutation_std, args.rho, X_MAX)
        records.append(pop.astype(np.float32) if args.record == "full" else summarise(pop, X_MAX, u_edges, v_edges))
        if (k + 1) % max(1, n_records // 10) == 0 or k + 1 == n_records:
            print(f"  replicate {r}: time {(k + 1) * args.record_every} of {args.generations} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return records, pop0, pop


def parse_args():
    ap = argparse.ArgumentParser(description="individual-based simulation; defaults are the settings above")
    for name in ("b1", "b2", "p", "q"):
        ap.add_argument(f"--{name}", type=float, default=DEFAULT_PRM[name])
    ap.add_argument("--generations", type=int, default=GENERATIONS, help="units of time; one is N updates")
    ap.add_argument("--start", type=float, nargs=2, default=START, metavar=("X1", "X2"))
    ap.add_argument("--start-sd", type=float, default=0.0,
                    help="sd of each individual's starting deviation from --start in each good (0: all at --start)")
    ap.add_argument("--start-rho", type=float, default=0.0, help="correlation of the starting deviations")
    ap.add_argument("--mutation-prob", type=float, default=MUTATION_PROB)
    ap.add_argument("--mutation-std", type=float, default=MUTATION_STD)
    ap.add_argument("--rho", type=float, default=0.0, help="correlation of the two goods' mutation steps")
    ap.add_argument("--rule", choices=RULES, default="fermi", help="copying rule: fermi, doebeli or linear")
    ap.add_argument("--K", type=float, help=f"fermi only: selection strength, copy with probability "
                                            f"1 / (1 + exp(-K (P_j - P_i))) (default {K:g})")
    ap.add_argument("--pop-size", type=int, default=POP_SIZE)
    ap.add_argument("--record-every", type=int, default=RECORD_EVERY, help="units of time between records")
    ap.add_argument("--record", choices=("full", "summary"), default="full",
                    help="full: the whole population every record; summary: moments, edge counts, u and v histograms")
    ap.add_argument("--replicates", type=int, default=1, help="independent runs (leading axis if > 1)")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="replicates run at once (threads)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="individual_sim.npz")
    args = ap.parse_args()

    if args.K is not None and args.rule != "fermi":
        raise SystemExit(f"--K applies to --rule fermi only; --rule {args.rule} uses 1 / alpha, set by the payoffs")
    if args.rule == "fermi" and args.K is None:
        args.K = K
    for flag in ("rho", "start_rho"):
        if not -1 <= getattr(args, flag) <= 1:
            raise SystemExit(f"--{flag.replace('_', '-')} must be between -1 and 1, got {getattr(args, flag):g}")
    if args.start_sd < 0 or args.replicates < 1 or args.pop_size < 2 or args.record_every < 1 or args.workers < 1:
        raise SystemExit("need --start-sd >= 0, --replicates >= 1, --pop-size >= 2, --record-every >= 1, "
                         "--workers >= 1")
    if args.record == "summary" and args.pop_size > np.iinfo(np.uint16).max:
        raise SystemExit(f"--record summary stores histogram counts as 16-bit, so --pop-size must be at most "
                         f"{np.iinfo(np.uint16).max}")
    if args.record == "full":
        gb = args.replicates * (args.generations // args.record_every) * args.pop_size * TRAITS * 4 / 1e9
        if gb > FULL_REFUSE_GB:
            raise SystemExit(f"--record full would keep a {gb:.1f} GB history (limit {FULL_REFUSE_GB} GB); "
                             f"use --record summary, fewer --replicates or a larger --record-every")
        if gb > FULL_WARN_GB:
            print(f"warning: --record full keeps a {gb:.1f} GB history in memory and on disk")
    return args


def main():
    args = parse_args()
    prm = {name: getattr(args, name) for name in ("b1", "b2", "p", "q")}
    R = args.replicates
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(R)]
    alpha = np.nan if args.rule == "fermi" else payoff_range(prm, X_MAX)
    strength = args.K if args.rule == "fermi" else 1 / alpha
    K_saved = args.K if args.rule == "fermi" else np.nan
    print("params:", prm, f"rho: {args.rho:g}")
    print(f"rule: {args.rule}, strength {strength:g}" + ("" if args.rule == "fermi" else f" (1 / alpha, alpha = {alpha:.6g})"))
    print(f"{R} replicate(s) of {args.generations} units of time, N = {args.pop_size}, {args.workers} worker(s)")

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        runs = list(pool.map(lambda r: run(r, rngs[r], args, prm, strength), range(R)))
    print(f"{time.time() - t0:.1f} s")

    squeeze = (lambda a: a[0]) if R == 1 else (lambda a: a)               # one replicate: no replicate axis
    if args.record == "full":
        data = {"history": squeeze(np.array([np.stack(records) for records, _, _ in runs]))}
    else:
        data = {k: squeeze(np.array([np.stack([s[k] for s in records]) for records, _, _ in runs]))
                for k in runs[0][0][0]}
    pop0 = squeeze(np.array([p0 for _, p0, _ in runs], np.float32))
    final = squeeze(np.array([p for _, _, p in runs], np.float32))
    u_edges, v_edges = hist_edges(X_MAX)
    np.savez(args.out, **data, pop0=pop0, final=final, record_every=args.record_every, x_max=X_MAX, rho=args.rho,
             rule=args.rule, K=K_saved, alpha=alpha, **prm, generations=args.generations, start=np.array(args.start), start_sd=args.start_sd,
             start_rho=args.start_rho, mutation_prob=args.mutation_prob, mutation_std=args.mutation_std,
             pop_size=args.pop_size, replicates=R, record=args.record, seed=args.seed, u_edges=u_edges,
             v_edges=v_edges)
    print(f"saved {args.out}")
    if args.record == "full" and R == 1:
        print(f"next: python analyse_individual.py {args.out}")


if __name__ == "__main__":
    main()
