"""Oligomorphic stochastic simulation after Ito & Dieckmann (2007, Am. Nat. 170: E96-E111), Appendix
"Asexual model", translated to the two-good game. Float64 (jax_enable_x64 must be on).

Strains z_i (two goods) with shares f_i (sum 1); W(y) = sum_j f_j P(y, z_j), Wbar = sum_i f_i W(z_i).

Translation to this game:
- Per-capita growth is the replicator equation, df_i/dt = f_i (W(z_i) - Wbar), and growth = birth rate -
  death rate.
- Birth rate = 1 for every strain, so death rate = 1 - (W - Wbar), and the probability that a mutant invades,
  f/b in the paper, is max(0, W(mutant) - Wbar).

One run:
  1. start: one strain with share 1, t = 0
  2. for the current population, the scale c = min(1, SCALE_MARGIN x the largest W(y) - Wbar over a grid
     of strategies y around every strain: offsets 0, +-sigma/64, ..., +-sigma/2, +-1, ..., +-6 sigma in each
     good (GRID_STEPS), clipped to [0, z_max]); if c <= C_MIN no nearby mutant has an advantage and the run stops
     ("no invader")
  3. mutation attempt: parent i with probability f_i; mutant = z_i + Normal(0, sigma) in each good, clipped
     to [0, z_max]; t += -ln(rho)/(mu n c), rho uniform on (0, 1), for every attempt
  4. accept with probability max(0, W(mutant) - Wbar) / c; if rejected, back to 3
  5. replacement test: the mutant in its parent's place, new shares f' from equal_payoff. The mutant replaces
     its parent if every f' > eps and the parent's payoff against the new population is below that
     population's average (a singular or non-finite solve fails the test); then back to 2
  6. otherwise the mutant joins as a new strain: residents at f (1 - eps), the mutant at eps, then settle
     (the replicator equation, deleting strains that fall below eps); then back to 2

Why scaling by c is exact: attempts at rate mu n, each succeeding with probability f, are the same process as
attempts at rate mu n c, each succeeding with probability f / c, as long as f <= c. So time, and which mutant
succeeds, are unchanged; only fewer attempts are needed. Attempts with f > c (where the grid missed the
largest advantage) are counted ("overshoots").

Until a mutant is accepted the population doesn't change, so attempts are drawn BLOCK at a time; the first
accepted one in the block is taken and the rest discarded, and t gets the waits up to and including it (the
whole block if none was accepted).

A run stops ("reason") when its groups are the same as SETTLE_EVERY of its own invasions earlier ("settled";
a run that has reached its next check waits for the others in the batch), after MAX_FAILS (scaled) failed
attempts in a row or when c <= C_MIN ("no invader"), after MAX_INVASIONS invasions ("capped"), when a 9th
strain would have to be kept ("too many strains") or when settle did not finish ("dynamics not settled").

One compiled call advances each running run until it reaches its next check, a mutant has to join as a new
strain, or it stops; Python only settles, tests for settled and drops stopped runs from the batch.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coop.sim.oss import GROUP_DIST, SETTLE_MOVE, classify, groups, same_groups
from coop.sim.replicator import equal_payoff, settle

MAX_STRAINS = 8            # strains a run can hold (one more slot holds a joining mutant)
BLOCK = 4096               # mutation attempts drawn together
MAX_FAILS = 1_000_000      # failed (scaled) attempts in a row: "no invader"
MAX_INVASIONS = 3000       # "capped"
SETTLE_EVERY = 100         # invasions between settled tests
# the scale's grid: offsets in each good, in sigma; the small ones find advantages near a stable level ...
GRID_STEPS = (0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 3, 4, 5, 6)
SCALE_MARGIN = 1.5         # ... and c = min(1, 1.5 x the largest advantage on it)
C_MIN = 1e-12              # c at or below this (rounding level): no invader

RUNNING, NO_INVADER, SETTLED, CAPPED, TOO_MANY, NOT_SETTLED = range(6)
REASONS = ["running", "no invader", "settled", "capped", "too many strains", "dynamics not settled"]


@dataclass(frozen=True)
class Settings:
    sigma: float = 0.005       # mutation sd in each good
    mu: float = 0.01           # mutation probability per birth
    n: int = 10_000            # population size
    z_max: float = 0.5         # investments stay in [0, z_max]

    @property
    def eps(self):             # a strain's share at arrival, and the share below which it is deleted
        return 1 / self.n


class Run(NamedTuple):
    key: jax.Array
    z: jax.Array               # strategies (K + 1, 2), occupied slots first, 0 in empty slots
    f: jax.Array               # shares (K + 1,), 0 in empty slots
    t: jax.Array               # time
    attempts: jax.Array        # (scaled) mutation attempts
    fails: jax.Array           # failed attempts since the last accepted one
    overshoots: jax.Array      # attempts whose W - Wbar was above c
    invasions: jax.Array       # accepted mutants
    coexistence: jax.Array     # times step 6 ran
    most_strains: jax.Array    # largest number of strains held
    reason: jax.Array


# ---------- the steps ----------

def invasion_fitness(P, z, f, y):
    """W(y) - Wbar for mutants y (..., 2) against strains z with shares f."""
    W = lambda y: jnp.where(f > 0, P(y[..., None, :], z), 0.0) @ f
    return W(y) - f @ W(z)


def scale(P, z, f, s):
    """Step 2: c = min(1, SCALE_MARGIN x the largest W(y) - Wbar on the grid around every strain)."""
    steps = s.sigma * jnp.array(sorted({sign * x for x in GRID_STEPS for sign in (-1, 1)}), z.dtype)   # 25
    grid = jnp.stack(jnp.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    y = jnp.clip(z[:, None, :] + grid[None], 0, s.z_max)                 # (K + 1, 625, 2)
    advantage = jnp.where((f > 0)[:, None], invasion_fitness(P, z, f, y), -jnp.inf)
    return jnp.minimum(1.0, SCALE_MARGIN * advantage.max())


def attempts(key, z, f, s):
    """A block of mutation attempts: parents (BLOCK,), mutants (BLOCK, 2), uniform numbers for the
    acceptance test (BLOCK,) and unscaled waits -ln(rho)/(mu n) (BLOCK,)."""
    k_parent, k_noise, k_accept, k_wait = jax.random.split(key, 4)
    parent = jax.random.categorical(k_parent, jnp.log(f), shape=(BLOCK,))
    mutant = jnp.clip(z[parent] + s.sigma * jax.random.normal(k_noise, (BLOCK, 2), z.dtype), 0, s.z_max)
    wait = jax.random.exponential(k_wait, (BLOCK,), z.dtype) / (s.mu * s.n)
    return parent, mutant, jax.random.uniform(k_accept, (BLOCK,), z.dtype), wait


def replaces(P, z, f, i, m, eps):
    """Step 5: (replaces, z', f') for mutant m in place of strain i."""
    alive = f > 0
    z2 = z.at[i].set(m)
    A = P(z2[:, None], z2[None])
    f2 = equal_payoff(A, alive)
    w_parent = jnp.where(alive, P(z[i], z2), 0.0) @ f2
    ok = jnp.all(jnp.where(alive, jnp.isfinite(f2) & (f2 > eps), True)) & (w_parent < f2 @ A @ f2)
    return ok, z2, f2


def joins(z, f, m, eps):
    """Step 6's start: the mutant in the first empty slot at eps, residents at f (1 - eps)."""
    slot = jnp.sum(f > 0)
    return z.at[slot].set(m), (f * (1 - eps)).at[slot].set(eps)


def make_advance(payoff, s):
    """advance(run, prm, next_check): blocks of attempts until the run reaches next_check invasions, a mutant
    has to join (returned as True; the run then holds the joined start of step 6), or the run stops."""
    eps = s.eps

    def block(run, prm):
        P = lambda y, x: payoff(y, x, prm)
        key, k_block = jax.random.split(run.key)
        c = scale(P, run.z, run.f, s)
        stuck = c <= C_MIN
        c = jnp.maximum(c, C_MIN)
        parent, mutant, u, wait = attempts(k_block, run.z, run.f, s)
        fitness = invasion_fitness(P, run.z, run.f, mutant)
        accepted = u * c < fitness                               # probability max(0, W - Wbar) / c
        k = jnp.argmax(accepted)                                 # the first accepted attempt
        limit = MAX_FAILS - run.fails                            # attempts left before "no invader"
        found = ~stuck & accepted.any() & (k < limit)
        used = jnp.where(stuck, 0, jnp.where(found, k + 1, jnp.minimum(BLOCK, limit)))
        counted = jnp.arange(BLOCK) < used
        fails = jnp.where(found, 0, run.fails + used)

        ok, z_r, f_r = replaces(P, run.z, run.f, parent[k], mutant[k], eps)
        z_c, f_c = joins(run.z, run.f, mutant[k], eps)
        join = found & ~ok
        invasions = run.invasions + found
        reason = jnp.where(stuck | (~found & (fails >= MAX_FAILS)), NO_INVADER,
                           jnp.where(invasions >= MAX_INVASIONS, CAPPED, RUNNING))
        run = run._replace(key=key, z=jnp.where(join, z_c, jnp.where(found, z_r, run.z)),
                           f=jnp.where(join, f_c, jnp.where(found, f_r, run.f)),
                           t=run.t + jnp.sum(jnp.where(counted, wait, 0.0)) / c,
                           attempts=run.attempts + used, fails=fails,
                           overshoots=run.overshoots + jnp.sum(counted & (fitness > c)), invasions=invasions,
                           coexistence=run.coexistence + join, reason=reason)
        return run, join

    def advance(run, prm, next_check):
        going = lambda c: (c[0].reason == RUNNING) & (c[0].invasions < next_check) & ~c[1]
        return jax.lax.while_loop(going, lambda c: block(c[0], prm), (run, jnp.array(False)))

    return advance


# ---------- many runs ----------

def simulate(payoff, prm, starts, keys, s, on_chunk=None):
    """Runs from starts (R, 2) with random keys (R,) and parameters prm {name: (R,)}, until every run has
    stopped. Returns the results dict (see results()); on_chunk(results) is called after every settled test."""
    if not jax.config.jax_enable_x64:
        raise SystemExit("oss_id needs 64-bit floats: jax.config.update('jax_enable_x64', True) first")
    R, K = len(starts), MAX_STRAINS
    zero = jnp.zeros(R, jnp.int64)
    runs = Run(key=keys, z=jnp.zeros((R, K + 1, 2)).at[:, 0].set(jnp.asarray(starts, float)),
               f=jnp.zeros((R, K + 1)).at[:, 0].set(1.0), t=jnp.zeros(R), attempts=zero, fails=zero,
               overshoots=zero, invasions=zero, coexistence=zero, most_strains=zero + 1, reason=zero)
    prm = {k: jnp.asarray(v, float) for k, v in prm.items()}
    advance = jax.jit(jax.vmap(make_advance(payoff, s)))
    matrix = jax.jit(jax.vmap(lambda z, prm: payoff(z[:, None], z[None], prm)))
    settle_all = jax.jit(jax.vmap(lambda A, f: settle(A, f, s.eps)))
    dist, move = GROUP_DIST * s.sigma, SETTLE_MOVE * s.sigma

    previous = [groups(runs.z[r], runs.f[r], dist) for r in range(R)]
    next_check = np.full(R, SETTLE_EVERY)
    while True:
        running = np.asarray(runs.reason) == RUNNING
        active = np.flatnonzero(running & (np.asarray(runs.invasions) < next_check))
        if not running.any():
            return results(runs, s)
        if not len(active):                                      # every running run is at its check
            reason = np.asarray(runs.reason).copy()
            for r in np.flatnonzero(running):
                now = groups(runs.z[r], runs.f[r], dist)
                if same_groups(previous[r], now, move):
                    reason[r] = SETTLED
                previous[r] = now
            next_check[running] += SETTLE_EVERY
            runs = runs._replace(reason=jnp.asarray(reason))
            if on_chunk:
                on_chunk(results(runs, s))
            continue
        # only the active runs, padded to a power of 2 (few compilations); stopped runs cost nothing
        rows = pad(active)
        part, join = advance(jax.tree.map(lambda a: a[rows], runs), {k: v[rows] for k, v in prm.items()},
                             jnp.asarray(next_check[rows]))
        n = len(active)
        runs = jax.tree.map(lambda a, b: a.at[active].set(b[:n]), runs, part)
        joined = active[np.asarray(join)[:n]]
        if len(joined):
            runs = settle_joined(runs, joined, prm, matrix, settle_all)


def pad(rows):
    """rows padded to a power of 2 with copies of its first entry."""
    size = 1 << (len(rows) - 1).bit_length()
    return np.concatenate([rows, np.repeat(rows[:1], size - len(rows))])


def settle_joined(runs, rows, prm, matrix, settle_all):
    """Step 6 for runs rows: settle, delete, and stop runs that hold too many strains or did not settle."""
    padded = pad(rows)
    z = np.asarray(runs.z)[padded]
    A = matrix(jnp.asarray(z), {k: v[padded] for k, v in prm.items()})
    f, ok = (np.asarray(a)[:len(rows)] for a in settle_all(A, runs.f[padded]))
    z = z[:len(rows)]
    order = np.argsort(f <= 0, axis=1, kind="stable")             # occupied slots first
    f, z = np.take_along_axis(f, order, 1), np.take_along_axis(z, order[..., None], 1)
    z[f <= 0] = 0.0
    held = (f > 0).sum(axis=1)
    reason = np.asarray(runs.reason)[rows]
    reason = np.where(~ok, NOT_SETTLED, np.where(held > MAX_STRAINS, TOO_MANY, reason))
    return runs._replace(z=runs.z.at[rows].set(z), f=runs.f.at[rows].set(f),
                         most_strains=runs.most_strains.at[rows].max(held), reason=runs.reason.at[rows].set(reason))


def results(runs, s):
    R, K = runs.f.shape
    grouped = [groups(runs.z[r], runs.f[r], GROUP_DIST * s.sigma) for r in range(R)]
    share, mean = np.zeros((R, K)), np.full((R, K, 2), np.nan)
    for r, (sh, m) in enumerate(grouped):
        share[r, :len(sh)], mean[r, :len(sh)] = sh, m
    return dict(z=np.asarray(runs.z), f=np.asarray(runs.f), group_share=share, group_mean=mean,
                n_groups=np.array([len(sh) for sh, _ in grouped]),
                label=np.array([classify(sh, m, s.z_max) for sh, m in grouped]),
                reason=np.array([REASONS[k] for k in np.asarray(runs.reason)]),
                invasions=np.asarray(runs.invasions), t=np.asarray(runs.t), attempts=np.asarray(runs.attempts),
                overshoots=np.asarray(runs.overshoots), coexistence=np.asarray(runs.coexistence),
                most_strains=np.asarray(runs.most_strains))
