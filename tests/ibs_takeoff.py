"""Check run_individual_sim.py against the take-off probability of a single mutant, for each copying rule.

No mutation, N = 2,000, everyone at RESIDENT except one mutant at MUTANT. Each repeat runs the simulation's
advance until the mutant's copies die out or reach TAKE_OFF. With a = P(mutant, resident) - P(resident,
resident), a rare mutant gains and loses copies at rates in the ratio
  fermi    exp(K a)                     -> take-off 1 - exp(-K a)
  linear   (1 + a/alpha) / (1 - a/alpha) -> take-off 2 (a/alpha) / (1 + a/alpha)
  doebeli  it never loses copies         -> take-off close to 1 (checked: above 0.99)

Usage:  python tests/ibs_takeoff.py
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from math import exp

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_individual_sim import RULES, X_MAX, advance, payoff, payoff_range

PRM = dict(b1=1.30015, b2=1.075, p=0.83, q=0.90)
K = 5.0
N = 2_000
RESIDENT, MUTANT = (0.05, 0.05), (0.10, 0.10)
TAKE_OFF = 300
REPEATS = 20_000


@njit(nogil=True)
def take_offs(rng, repeats, pop0, rule, strength, b1, b2, p, q):
    """How many of repeats runs from pop0 reach TAKE_OFF copies of the mutant, checked after each unit of
    time (N updates of the simulation's advance, without mutation)."""
    hits = 0
    for _ in range(repeats):
        pop = pop0.copy()
        mutants = 1
        while 0 < mutants < TAKE_OFF:
            advance(rng, pop, 1, b1, b2, p, q, rule, strength, 0.0, 0.0, 0.0, X_MAX)
            mutants = np.sum(pop[:, 0] == MUTANT[0])
        hits += mutants >= TAKE_OFF
    return hits


def share_taking_off(rule, strength):
    pop0 = np.tile(np.array(RESIDENT, float), (N, 1))
    pop0[0] = MUTANT
    workers = os.cpu_count()
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(0).spawn(workers)]
    chunks = [REPEATS // workers + (w < REPEATS % workers) for w in range(workers)]
    with ThreadPoolExecutor(workers) as pool:
        hits = sum(pool.map(lambda w: take_offs(rngs[w], chunks[w], pop0, RULES[rule], strength, *PRM.values()),
                            range(workers)))
    return hits, hits / REPEATS


def main():
    a = payoff(*MUTANT, *RESIDENT, *PRM.values()) - payoff(*RESIDENT, *RESIDENT, *PRM.values())
    alpha = payoff_range(PRM, X_MAX)
    s = a / alpha
    print(f"payoff advantage a = {a:.5f}, alpha = {alpha:.5f}, a/alpha = {s:.5f}; {REPEATS} repeats per rule")
    for rule, strength, expected in [("fermi", K, 1 - exp(-K * a)), ("linear", 1 / alpha, 2 * s / (1 + s)),
                                     ("doebeli", 1 / alpha, None)]:
        t = time.time()
        hits, share = share_taking_off(rule, strength)
        if expected is None:
            verdict, against = share > 0.99, "expected above 0.99"
        else:
            se = np.sqrt(expected * (1 - expected) / REPEATS)
            verdict, against = abs(share - expected) < 3 * se, f"expected {expected:.4f}, {(share - expected) / se:+.2f} standard errors"
        print(f"  {rule:8s} took off {hits:5d} = {share:.4f}; {against}  ({time.time() - t:.0f} s)  "
              f"{'PASS' if verdict else 'FAIL'}")


if __name__ == "__main__":
    main()
