"""Shares of coexisting groups under the replicator equation, shared by the engine and the OSS (float64).

A[i, j] = P(x_i, x_j) is the payoff to group i against group j; f are the groups' shares (sum 1), W = A f
each group's payoff and f.W the mean.

equal_payoff(A, present): the shares at which every present group earns the same payoff.
settle(A, f, eps):        the replicator equation df/dt = f (W - f.W) run from f until it settles.
"""

import diffrax
import jax
import jax.numpy as jnp

SETTLED = 1e-12          # settled: every present group's payoff within this of the mean
T_END = 1e14             # the solver's time horizon
MAX_STEPS = 20_000       # solver steps per solve


def equal_payoff(A, present):
    """Shares at which every present group earns the same payoff: A f - c = 0 over the present groups,
    sum f = 1 (the bordered system, as in coop/sim/oss.py). Empty slots get share 0. Not finite if the
    system is singular; may be negative if the present groups can't all coexist."""
    n = A.shape[0]
    m = present.astype(A.dtype)
    M = jnp.zeros((n + 1, n + 1), A.dtype)
    inside = present[:, None] & present[None, :]
    M = M.at[:n, :n].set(jnp.where(inside, A, jnp.where(present[:, None], 0.0, jnp.eye(n, dtype=A.dtype))))
    M = M.at[:n, n].set(-m).at[n, :n].set(m)
    rhs = jnp.zeros(n + 1, A.dtype).at[n].set(1.0)
    f = jnp.where(present, jnp.linalg.solve(M, rhs)[:n], 0.0)
    return f / jnp.sum(f)                     # exactly 1 for a single group


def _gap(A, f, present):
    w = A @ f
    return jnp.max(jnp.where(present, jnp.abs(w - f @ w), 0.0))


def settle(A, f, eps):
    """Run the replicator equation from shares f until it settles (every present group's payoff within
    SETTLED of the mean). A group whose share falls below eps dies out: its share is set to 0, the rest
    rescaled to sum 1, and the solve starts again from there. Returns (shares, settled); settled is False
    if a solve ran out of steps or time first."""
    present0 = f > 0
    field = lambda t, f, present: jnp.where(present, f * (A @ f - f @ (A @ f)), 0.0)
    settled_event = lambda t, f, present, **kw: _gap(A, f, present) < SETTLED
    extinct_event = lambda t, f, present, **kw: jnp.any(present & (f < eps * (1 - 1e-9)))
    solver = diffrax.Kvaerno5()
    controller = diffrax.PIDController(rtol=1e-6, atol=1e-9)
    event = diffrax.Event((settled_event, extinct_event))

    def solve(carry):
        f, present, _, _, i = carry
        sol = diffrax.diffeqsolve(diffrax.ODETerm(field), solver, t0=0.0, t1=T_END, dt0=1.0, y0=f, args=present,
                                  stepsize_controller=controller, max_steps=MAX_STEPS, event=event, throw=False,
                                  saveat=diffrax.SaveAt(t1=True))
        f = sol.ys[-1]
        settled, extinct = sol.event_mask
        dead = present & (f < eps)
        present = jnp.where(extinct, present & ~dead, present)
        f = jnp.where(present, f, 0.0)
        f = f / jnp.sum(f)
        settled = settled | (extinct & (_gap(A, f, present) < SETTLED))     # e.g. one group left
        done = settled | ~extinct                # settled, or ran out of steps or time
        return f, present, settled, done, i + 1

    start = (f, present0, _gap(A, f, present0) < SETTLED, _gap(A, f, present0) < SETTLED, 0)
    keep_going = lambda carry: ~carry[3] & (carry[4] <= f.shape[0])
    f, _, settled, _, _ = jax.lax.while_loop(keep_going, solve, start)
    return f, settled
