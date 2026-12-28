"""The quadratic model's payoff with the benefit flat past its peak, compiled with Numba, for the one-at-a-time
simulations (run_individual_sim.py, coop/sim/oss_numba.py). The same as coop/sim/models.py
quadratic(flat_benefit=True) on scalars."""

from numba import njit


@njit(nogil=True, cache=True)
def payoff(y1, y2, x1, x2, b1, b2, p, q):
    """Payoff of strategy (y1, y2) against a partner (x1, x2)."""
    m = (((x1 + y1)**p + (x2 + y2)**p) / 2)**(1/p)
    if b2 > 0:
        m = min(m, b1 / (2*b2))              # benefit flat past its peak
    c = ((y1**q + y2**q) / 2)**(1/q)
    return b1*m - b2*m**2 - c + c**2
