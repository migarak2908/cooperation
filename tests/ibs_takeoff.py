"""Check run_individual_sim.py against the take-off probability of a single mutant.

No mutation, N = 2,000, everyone at RESIDENT except one mutant at MUTANT. Each repeat runs the simulation's
advance until the mutant's copies die out or reach TAKE_OFF. Under the Fermi rule a rare mutant gains and
loses copies at rates in the ratio exp(K d), d = P(mutant, resident) - P(resident, resident), so the share
that take off should be close to 1 - exp(-K d).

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
from run_individual_sim import advance, payoff

PRM = (1.30015, 1.075, 0.83, 0.90)       # b1', b2', p, q
K = 5.0
N = 2_000
RESIDENT, MUTANT = (0.05, 0.05), (0.10, 0.10)
TAKE_OFF = 300
REPEATS = 20_000


@njit(nogil=True)
def take_offs(rng, repeats, pop0, K, b1, b2, p, q):
    """How many of repeats runs from pop0 reach TAKE_OFF copies of the mutant, checked after each unit of
    time (N updates of the simulation's advance, without mutation)."""
    hits = 0
    for _ in range(repeats):
        pop = pop0.copy()
        mutants = 1
        while 0 < mutants < TAKE_OFF:
            advance(rng, pop, 1, b1, b2, p, q, K, 0.0, 0.0, 0.0, 0.5)
            mutants = np.sum(pop[:, 0] == MUTANT[0])
        hits += mutants >= TAKE_OFF
    return hits


def main():
    pop0 = np.tile(np.array(RESIDENT, float), (N, 1))
    pop0[0] = MUTANT
    d = payoff(*MUTANT, *RESIDENT, *PRM) - payoff(*RESIDENT, *RESIDENT, *PRM)
    expected = 1 - exp(-K * d)

    workers = os.cpu_count()
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(0).spawn(workers)]
    chunks = [REPEATS // workers + (w < REPEATS % workers) for w in range(workers)]
    t = time.time()
    with ThreadPoolExecutor(workers) as pool:
        hits = sum(pool.map(lambda w: take_offs(rngs[w], chunks[w], pop0, K, *PRM), range(workers)))
    share = hits / REPEATS
    se = np.sqrt(expected * (1 - expected) / REPEATS)
    print(f"payoff advantage d = {d:.5f}; expected take-off 1 - exp(-K d) = {expected:.4f}")
    print(f"took off: {hits} of {REPEATS} = {share:.4f}; {(share - expected) / se:+.2f} standard errors "
          f"({time.time() - t:.0f} s)")
    print("PASS" if abs(share - expected) < 3 * se else "FAIL")


if __name__ == "__main__":
    main()
