"""Oligomorphic stochastic simulation of the two-good game, with the structure of the algorithm of Ito &
Dieckmann (2007, Am. Nat. 170: E96-E111), Appendix "Asexual model", and the invasion probability of the
individual-based model's Fermi copying rule. Needs 64-bit floats (jax_enable_x64).

A population is a few strains z_i (each an investment in two goods) with shares f_i (sum 1). With the payoff
P(y, x) of strategy y against x,
    W(y) = sum_j f_j P(y, z_j)        (payoff of y against the population)
    Wbar = sum_i f_i W(z_i)           (the population's average payoff)

The invasion probability comes from the individual-based model (run_individual_sim.py), where a focal
individual copies a random other individual with probability 1 / (1 + exp(-K (other's payoff - own payoff))).
While a mutant is rare, its number of copies goes up or down by one at a time, and the next change is a gain
with probability
    p_gain = 1 / (1 + exp(-K a)),    a = W(mutant) - Wbar,
so it escapes extinction with probability
    (2 p_gain - 1) / p_gain = 1 - exp(-K a)    if a > 0, else 0    (invasion_probability).
This is exact for one resident strain. With several it uses the average payoff advantage, which is accurate
while K x (payoff differences) is small and is consistent with the replicator equation, df_i/dt =
f_i (W(z_i) - Wbar), used to settle the shares.

One run:
  1. start: one strain with share 1, t = 0
  2. scale: c = min(1, SCALE_MARGIN x the largest invasion probability over a grid of strategies y around
     every strain (offsets GRID_STEPS sigma in each good, both signs, clipped to [0, z_max])). If
     c <= K C_MIN no nearby mutant has an advantage and the run stops ("no invader")
  3. mutation attempt: parent i with probability f_i; mutant = z_i + Normal(0, sigma) in each good, clipped
     to [0, z_max]; t += -ln(rho)/(mu n c), rho uniform on (0, 1), for every attempt
  4. accept with probability invasion_probability(W(mutant) - Wbar, K) / c; if rejected, back to 3
  5. replacement test: put the mutant in its parent's place and solve for the shares f' at equal payoffs.
     The mutant replaces its parent if every f' > eps and the parent's payoff against the new population is
     below that population's average (a singular or non-finite solve fails); then back to 2
  6. otherwise the mutant joins as a new strain: residents at f (1 - eps), the mutant at eps, then the
     replicator equation runs until it settles, deleting strains below eps; then back to 2

Why scaling by c is exact: attempts at rate mu n, each succeeding with probability f (the invasion
probability), are the same process as attempts at rate mu n c, each succeeding with probability f / c, as
long as f <= c. Time, and which mutant
succeeds, are unchanged; only fewer attempts are needed. Attempts with f > c (where the grid missed the
largest advantage) are counted as "overshoots".

Attempts are drawn BLOCK at a time: until one is accepted the population doesn't change, so they are
independent. The first accepted attempt in the block is taken and the rest discarded; t gets the waits up to
and including it (the whole block if none was accepted).

A run stops ("reason") when
  - its groups are the same as SETTLE_EVERY of its own invasions earlier ("settled"; a run that reaches its
    next check waits there for the others in the batch),
  - c <= K C_MIN, or MAX_FAILS (scaled) attempts in a row failed ("no invader"),
  - it has had MAX_INVASIONS invasions ("capped"),
  - a (MAX_STRAINS + 1)th strain would have to be kept ("too many strains"),
  - the replicator equation did not settle ("dynamics not settled").

One compiled call advances every active run until it reaches its next check, a mutant has to join, or it
stops. Python does the rest: settling joined mutants, the settled test, and leaving stopped runs out.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coop.sim.groups import GROUP_DIST, SETTLE_MOVE, classify, groups, same_groups
from coop.sim.replicator import equal_payoff, settle

MAX_STRAINS = 8            # strains a run can hold (one more slot holds a joining mutant)
BLOCK = 512                # mutation attempts drawn together
MAX_FAILS = 1_000_000      # failed (scaled) attempts in a row: "no invader"
MAX_INVASIONS = 3000       # "capped"
SETTLE_EVERY = 100         # invasions between settled tests
GRID_STEPS = (0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 3, 4, 5, 6)
                           # the scale's grid: offsets in each good, in sigma, with both signs (25 x 25);
                           #   the small ones find advantages near a stable level


SCALE_MARGIN = 1.5         # c = min(1, SCALE_MARGIN x the largest invasion probability on the grid)
C_MIN = 1e-12              # c at or below K C_MIN (an advantage at rounding level): no invader

RUNNING, NO_INVADER, SETTLED, CAPPED, TOO_MANY, NOT_SETTLED = range(6)
REASONS = ["running", "no invader", "settled", "capped", "too many strains", "dynamics not settled"]


@dataclass(frozen=True)
class Settings:
    sigma: float = 0.005       # mutation sd in each good
    mu: float = 0.01           # mutation probability per update
    n: int = 10_000            # population size
    z_max: float = 0.5         # investments stay in [0, z_max]
    K: float = 5.0             # strength of selection in the Fermi rule

    @property
    def eps(self):
        """A new strain's share, and the share below which a strain is deleted."""
        return 1 / self.n


class Run(NamedTuple):
    key: jax.Array
    z: jax.Array               # strategies (MAX_STRAINS + 1, 2): occupied slots first, 0 in empty slots
    f: jax.Array               # shares (MAX_STRAINS + 1,), 0 in empty slots
    t: jax.Array               # time
    attempts: jax.Array        # (scaled) mutation attempts
    fails: jax.Array           # failed attempts since the last accepted one
    overshoots: jax.Array      # attempts whose invasion probability was above c
    invasions: jax.Array       # accepted mutants
    coexistence: jax.Array     # mutants that joined as a new strain (step 6)
    most_strains: jax.Array    # largest number of strains held
    reason: jax.Array          # RUNNING, or why the run stopped


# ---------- one run's steps ----------

def invasion_fitness(P, z, f, y):
    """W(y) - Wbar for mutants y (..., 2) against strains z with shares f."""
    def W(y):
        return jnp.where(f > 0, P(y[..., None, :], z), 0.0) @ f
    return W(y) - f @ W(z)


def invasion_probability(a, K):
    """(2 p - 1) / p with p = 1 / (1 + exp(-K a)); 0 if a <= 0."""
    return jnp.maximum(0.0, -jnp.expm1(-K * a))


def scale(P, z, f, s):
    """Step 2: c = min(1, SCALE_MARGIN x the largest invasion probability on the grid around every strain)."""
    steps = s.sigma * jnp.array(sorted({sign * x for x in GRID_STEPS for sign in (-1, 1)}), z.dtype)
    offsets = jnp.stack(jnp.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    y = jnp.clip(z[:, None, :] + offsets[None], 0, s.z_max)                  # (slots, 625, 2)
    probability = jnp.where((f > 0)[:, None], invasion_probability(invasion_fitness(P, z, f, y), s.K), 0.0)
    return jnp.minimum(1.0, SCALE_MARGIN * probability.max())


def attempts(key, z, f, s):
    """Step 3 for a block of attempts: parents (BLOCK,), mutants (BLOCK, 2), uniform numbers for the
    acceptance test (BLOCK,), and the unscaled waits -ln(rho)/(mu n) (BLOCK,)."""
    k_parent, k_noise, k_accept, k_wait = jax.random.split(key, 4)
    parent = jax.random.categorical(k_parent, jnp.log(f), shape=(BLOCK,))
    mutant = jnp.clip(z[parent] + s.sigma * jax.random.normal(k_noise, (BLOCK, 2), z.dtype), 0, s.z_max)
    wait = jax.random.exponential(k_wait, (BLOCK,), z.dtype) / (s.mu * s.n)
    return parent, mutant, jax.random.uniform(k_accept, (BLOCK,), z.dtype), wait


def replaces(P, z, f, i, m, eps):
    """Step 5: (whether mutant m replaces strain i, the new strategies, the new shares)."""
    alive = f > 0
    new_z = z.at[i].set(m)
    A = P(new_z[:, None], new_z[None])
    new_f = equal_payoff(A, alive)
    parent_payoff = jnp.where(alive, P(z[i], new_z), 0.0) @ new_f
    shares_ok = jnp.all(jnp.where(alive, jnp.isfinite(new_f) & (new_f > eps), True))
    return shares_ok & (parent_payoff < new_f @ A @ new_f), new_z, new_f


def joins(z, f, m, eps):
    """The start of step 6: mutant m in the first empty slot at share eps, the residents at f (1 - eps)."""
    slot = jnp.sum(f > 0)
    return z.at[slot].set(m), (f * (1 - eps)).at[slot].set(eps)


def make_advance(payoff, s):
    """advance(run, prm, next_check) -> (run, joined): blocks of attempts until the run reaches next_check
    invasions, stops, or a mutant has to join (joined True: the run then holds the start of step 6, for
    settle_joined). vmap it over runs."""

    def block(run, prm):
        """Steps 2-5 (and the start of 6) for one block of attempts."""
        def P(y, x):
            return payoff(y, x, prm)

        key, block_key = jax.random.split(run.key)

        # 2. the scale
        c = scale(P, run.z, run.f, s)
        stuck = c <= s.K * C_MIN
        c = jnp.maximum(c, s.K * C_MIN)

        # 3-4. the first accepted attempt, unless the failure limit comes first
        parent, mutant, uniform, wait = attempts(block_key, run.z, run.f, s)
        probability = invasion_probability(invasion_fitness(P, run.z, run.f, mutant), s.K)
        accepted = uniform * c < probability                     # with probability probability / c
        first = jnp.argmax(accepted)
        left = MAX_FAILS - run.fails                             # attempts left before "no invader"
        found = ~stuck & accepted.any() & (first < left)
        used = jnp.where(stuck, 0, jnp.where(found, first + 1, jnp.minimum(BLOCK, left)))
        counted = jnp.arange(BLOCK) < used                       # the attempts that happened
        fails = jnp.where(found, 0, run.fails + used)

        # 5. replacement, or 6. the mutant joins
        replaced, z_replaced, f_replaced = replaces(P, run.z, run.f, parent[first], mutant[first], s.eps)
        z_joined, f_joined = joins(run.z, run.f, mutant[first], s.eps)
        joined = found & ~replaced
        z = jnp.where(joined, z_joined, jnp.where(found, z_replaced, run.z))
        f = jnp.where(joined, f_joined, jnp.where(found, f_replaced, run.f))

        invasions = run.invasions + found
        no_invader = stuck | (~found & (fails >= MAX_FAILS))
        reason = jnp.where(no_invader, NO_INVADER, jnp.where(invasions >= MAX_INVASIONS, CAPPED, RUNNING))
        run = run._replace(key=key, z=z, f=f, t=run.t + jnp.sum(jnp.where(counted, wait, 0.0)) / c,
                           attempts=run.attempts + used, fails=fails,
                           overshoots=run.overshoots + jnp.sum(counted & (probability > c)),
                           invasions=invasions, coexistence=run.coexistence + joined, reason=reason)
        return run, joined

    def advance(run, prm, next_check):
        def going(state):
            run, joined = state
            return (run.reason == RUNNING) & (run.invasions < next_check) & ~joined

        return jax.lax.while_loop(going, lambda state: block(state[0], prm), (run, jnp.array(False)))

    return advance


# ---------- many runs ----------

def simulate(payoff, prm, starts, keys, s, on_chunk=None):
    """Runs from starts (R, 2) with random keys (R,) and parameters prm {name: (R,)}, until every run has
    stopped. Returns the results dict (see results()); on_chunk(results) is called after every settled test."""
    if not jax.config.jax_enable_x64:
        raise SystemExit("oss_id needs 64-bit floats: jax.config.update('jax_enable_x64', True) first")
    runs = first_runs(starts, keys)
    prm = {k: jnp.asarray(v, float) for k, v in prm.items()}
    advance = jax.jit(jax.vmap(make_advance(payoff, s)))
    matrix = jax.jit(jax.vmap(lambda z, prm: payoff(z[:, None], z[None], prm)))
    settle_all = jax.jit(jax.vmap(lambda A, f: settle(A, f, s.eps)))
    dist = GROUP_DIST * s.sigma

    previous = [groups(runs.z[r], runs.f[r], dist) for r in range(len(starts))]   # groups at the last check
    next_check = np.full(len(starts), SETTLE_EVERY)
    while True:
        running = np.asarray(runs.reason) == RUNNING
        if not running.any():
            return results(runs, s)
        active = np.flatnonzero(running & (np.asarray(runs.invasions) < next_check))
        if len(active):
            # only the active runs, padded to a power of 2 (few compilations): stopped runs cost nothing
            rows = pad(active)
            part, joined = advance(take(runs, rows), take(prm, rows), jnp.asarray(next_check[rows]))
            runs = put(runs, active, part)
            joined = active[np.asarray(joined)[:len(active)]]
            if len(joined):
                runs = settle_joined(runs, joined, prm, matrix, settle_all)
        else:                                                    # every running run is at its check
            runs = settled_test(runs, running, previous, dist, SETTLE_MOVE * s.sigma)
            next_check[running] += SETTLE_EVERY
            if on_chunk:
                on_chunk(results(runs, s))


def first_runs(starts, keys):
    """Every run as one strain at its start, share 1."""
    R, slots = len(starts), MAX_STRAINS + 1
    zero = jnp.zeros(R, jnp.int64)
    return Run(key=keys, z=jnp.zeros((R, slots, 2)).at[:, 0].set(jnp.asarray(starts, float)),
               f=jnp.zeros((R, slots)).at[:, 0].set(1.0), t=jnp.zeros(R), attempts=zero, fails=zero,
               overshoots=zero, invasions=zero, coexistence=zero, most_strains=zero + 1, reason=zero)


def pad(rows):
    """rows padded to a power of 2 with copies of its first entry."""
    size = 1 << (len(rows) - 1).bit_length()
    return np.concatenate([rows, np.repeat(rows[:1], size - len(rows))])


def take(tree, rows):
    """The runs rows of every array in tree (Run or prm)."""
    return jax.tree.map(lambda a: a[rows], tree)


def put(runs, rows, part):
    """runs with the runs rows replaced by the first len(rows) runs of part."""
    return jax.tree.map(lambda a, b: a.at[rows].set(b[:len(rows)]), runs, part)


def settle_joined(runs, rows, prm, matrix, settle_all):
    """The rest of step 6 for runs rows: settle the shares, delete strains that fell below eps, and stop runs
    that would hold too many strains or did not settle."""
    padded = pad(rows)
    z = np.asarray(runs.z)[padded]
    A = matrix(jnp.asarray(z), take(prm, padded))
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


def settled_test(runs, running, previous, dist, move):
    """Marks SETTLED every running run whose groups match its groups at the last check (previous, updated
    in place to the current groups)."""
    reason = np.asarray(runs.reason).copy()
    for r in np.flatnonzero(running):
        now = groups(runs.z[r], runs.f[r], dist)
        if same_groups(previous[r], now, move):
            reason[r] = SETTLED
        previous[r] = now
    return runs._replace(reason=jnp.asarray(reason))


def describe(s):
    """The settings, as a sentence for a figure caption."""
    return (f"OSS with the structure of Ito & Dieckmann (2007) (coop/sim/oss_id.py), float64: a mutant invades "
            f"with probability 1 - exp(-K (W(mutant) - Wbar)) if positive, else 0 (from the Fermi copying rule, "
            f"K = {s.K:g}); mutation sd {s.sigma} in each good, mutants clipped to [0, {s.z_max}]; mutation "
            f"probability {s.mu} per update, population size {s.n}; new strains start at share 1/n "
            f"and are deleted below it; at most {MAX_STRAINS} strains; a run stops when its groups (strains within "
            f"{GROUP_DIST:g} sd, single linkage) are unchanged over {SETTLE_EVERY} invasions, when no nearby mutant "
            f"can invade, after {MAX_FAILS:,} failed attempts in a row, or after {MAX_INVASIONS} invasions.")


def results(runs, s):
    """Final strains, their groups (shares and means), label, stopping reason and counts of every run."""
    R, slots = runs.f.shape
    grouped = [groups(runs.z[r], runs.f[r], GROUP_DIST * s.sigma) for r in range(R)]
    share, mean = np.zeros((R, slots)), np.full((R, slots, 2), np.nan)
    for r, (sh, m) in enumerate(grouped):
        share[r, :len(sh)], mean[r, :len(sh)] = sh, m
    return dict(z=np.asarray(runs.z), f=np.asarray(runs.f), group_share=share, group_mean=mean,
                n_groups=np.array([len(sh) for sh, _ in grouped]),
                label=np.array([classify(sh, m, s.z_max) for sh, m in grouped]),
                reason=np.array([REASONS[k] for k in np.asarray(runs.reason)]),
                invasions=np.asarray(runs.invasions), t=np.asarray(runs.t), attempts=np.asarray(runs.attempts),
                overshoots=np.asarray(runs.overshoots), coexistence=np.asarray(runs.coexistence),
                most_strains=np.asarray(runs.most_strains))
