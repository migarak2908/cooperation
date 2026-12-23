"""Oligomorphic stochastic simulation (OSS) of the two-good game, after Ito & Dieckmann (2014, J. Theor.
Biol. 360: 290-314).

A run holds up to K strains, each a strategy z_k (two goods) with a frequency f_k (sum 1). With
    W(y) = sum_j f_j P(y, z_j),   Wbar = sum_k f_k W(z_k),   s(y) = W(y) - Wbar   (invasion fitness),
one step is one successful invasion:
  1. propose N candidate mutants: a parent with probability f_k, plus Normal(0, sigma) noise in each good;
     candidates outside [0, z_max]^2 get weight 0
  2. weight each by s(y) if s(y) > S_MIN, else 0
  3. if every weight is 0, no nearby mutant can invade and the run has finished ("no invader"); otherwise
     pick one with probability proportional to its weight (approximates Ito & Dieckmann's Eq. 9a; the
     error shrinks as N grows)
  4. the new population, found exactly: of the current strains plus the mutant (at most K + 1), every
     non-empty subset is solved for the shares at which all its strains earn the same, sum_j f_j P(z_i, z_j)
     = c, sum f = 1 (the others at 0). A subset is valid if all its shares are > 0 and no strain left out
     has s > S_MIN against it. The valid subset with the fewest strains is the new population; if several
     are valid this counts as "multiple equilibria"; if none is, the mutant is rejected ("no equilibrium")
  5. if the new population has K + 1 strains, the two closest are merged (frequency-weighted mean
     position, summed share)

Runs are advanced together (vmap), SETTLE_WINDOW invasions per jitted chunk; a run that has stopped keeps
its state. After each chunk the strains are grouped (strains within GROUP_DIST sigma of each other, single
linkage); a run is "settled" if its groups have the same number, shares within SETTLE_SHARE and means
within SETTLE_MOVE sigma of those at the end of the previous chunk. A run stops when there is no invader,
when it has settled, or after MAX_INVASIONS ("capped").
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

MAX_STRAINS = 8            # K: strains a run can hold
N_PROPOSALS = 2048         # candidate mutants per invasion
S_MIN = 1e-6               # invasion fitness at or below this counts as 0 (float32; rounding is ~1e-8) ...
S_MIN_X64 = 1e-9           # ... and with 64-bit floats
MAX_INVASIONS = 3000       # a run stops ("capped") after this many invasions
GROUP_DIST = 10.0          # strains within this many sigma of each other (single linkage) form a group
SETTLE_WINDOW = 100        # invasions per chunk, and the window of the settled test:
SETTLE_SHARE = 0.01        #   no group share changed by more than this
SETTLE_MOVE = 0.25         #   and no group mean moved more than this many sigma
MIN_SHARE = 0.01           # classification: smaller groups are ignored
LEAN_TOL = 0.1             # classification: |x1 - x2| / (x1 + x2) below this is near the diagonal
LEVEL_TOL = 0.01           # classification: totals x1 + x2 further apart than this are different levels;
                           #   a total below it is no investment, both goods within it of z_max maximum

RUNNING, NO_INVADER, SETTLED, CAPPED = 0, 1, 2, 3
REASONS = ["running", "no invader", "settled", "capped"]


@dataclass(frozen=True)
class Settings:
    sigma: float = 0.005                 # mutation sd in each good
    z_max: float = 0.5                   # investments stay in [0, z_max]
    max_strains: int = MAX_STRAINS
    n_proposals: int = N_PROPOSALS
    s_min: float = S_MIN
    max_invasions: int = MAX_INVASIONS
    group_dist: float = GROUP_DIST


class Run(NamedTuple):
    key: jax.Array
    z: jax.Array               # strategies (K, 2), 0 in empty slots
    f: jax.Array               # frequencies (K,), 0 in empty slots
    reason: jax.Array          # RUNNING or why the run stopped
    invasions: jax.Array
    merges: jax.Array
    multiple: jax.Array        # invasions with more than one valid subset
    no_equilibrium: jax.Array  # chosen mutants rejected because no subset was valid
    first_two: jax.Array       # invasion after which two groups first coexisted (-1: never)


# ---------- groups ----------

def group_labels(z, alive, dist):
    """Each strain's group: the lowest index linked to it by a chain of strains within dist of each other."""
    linked = (jnp.linalg.norm(z[:, None] - z[None], axis=-1) <= dist) & alive[:, None] & alive[None, :]
    for _ in range((len(z) - 1).bit_length()):           # each squaring doubles the chain length covered
        linked = linked | (linked.astype(jnp.float32) @ linked.astype(jnp.float32) > 0)
    return jnp.argmax(linked, axis=1)


def groups(z, f, dist):
    """(shares, frequency-weighted means) of the groups of the strains with f > 0."""
    z, f = np.asarray(z, float), np.asarray(f, float)
    alive = f > 0
    labels = np.asarray(group_labels(jnp.asarray(z), jnp.asarray(alive), dist))
    roots = [k for k in range(len(f)) if alive[k] and labels[k] == k]
    shares = np.array([f[labels == k].sum() for k in roots])
    means = np.array([f[labels == k] @ z[labels == k] for k in roots]).reshape(-1, 2) / shares[:, None]
    return shares, means


def same_groups(a, b, move):
    """Same number of groups, each matched to the nearest one in the other within move and SETTLE_SHARE."""
    (sa, ma), (sb, mb) = a, b
    if len(sa) != len(sb):
        return False
    d = np.linalg.norm(ma[:, None] - mb[None], axis=-1)
    nearest = d.argmin(axis=1)
    return bool(np.all(d.min(axis=1) <= move) and np.all(np.abs(sa - sb[nearest]) <= SETTLE_SHARE))


def middle_name(middle, z_max):
    """Name of a diagonal group by where it sits."""
    if middle.sum() < LEVEL_TOL:
        return "no investment"
    if np.all(middle >= z_max - LEVEL_TOL):
        return "maximum investment"
    return "generalists"


def classify(shares, means, z_max):
    keep = shares >= MIN_SHARE
    means = means[keep]
    total = means.sum(axis=1)
    lean = (means[:, 0] - means[:, 1]) / np.maximum(total, 1e-12)
    diagonal = (np.abs(lean) < LEAN_TOL) | (total < LEVEL_TOL)
    if np.all(total < LEVEL_TOL):
        return "no investment"
    if np.all(means >= z_max - LEVEL_TOL):
        return "maximum investment"
    if np.any(~diagonal & (lean > 0)) and np.any(~diagonal & (lean < 0)):
        if not diagonal.any():
            return "division of labour"
        if diagonal.sum() > 1:
            return "other"
        return "division of labour + " + middle_name(means[diagonal][0], z_max)
    if len(means) == 1:
        return "generalists" if diagonal[0] else "one good"
    if not diagonal.any():
        return "one good"
    if diagonal.sum() == 1 and not diagonal.all():         # groups leaning to one good, one diagonal group
        return "one good + " + middle_name(means[diagonal][0], z_max)
    if diagonal.all() and np.ptp(total) > LEVEL_TOL:
        return "investors + free riders"
    return "other"


# ---------- one invasion ----------

def make_chunk(payoff, s):
    """chunk(run, prm): SETTLE_WINDOW invasions of one run (vmap it over runs)."""
    K, N = s.max_strains, s.n_proposals
    n = K + 1                                                   # the strains plus the mutant
    subsets = jnp.asarray((np.arange(1, 2 ** n)[:, None] >> np.arange(n)) & 1 == 1)   # every non-empty subset
    sizes = subsets.sum(axis=1)

    def equilibrium(A, present):
        # (shares, valid subset found, more than one valid) for payoff matrix A (n, n) of the present strains
        inside = subsets[:, :, None] & subsets[:, None, :]
        m = subsets.astype(A.dtype)
        M = jnp.zeros((len(subsets), n + 1, n + 1), A.dtype)
        M = M.at[:, :n, :n].set(jnp.where(inside, A, jnp.where(subsets[:, :, None], 0.0, jnp.eye(n))))
        M = M.at[:, :n, n].set(-m).at[:, n, :n].set(m)          # A f - c = 0 inside the subset, sum f = 1
        rhs = jnp.zeros((len(subsets), n + 1), A.dtype).at[:, n].set(1.0)
        f = jnp.linalg.solve(M, rhs[..., None])[..., :n, 0]
        w = f @ A.T
        s_out = w - jnp.sum(f * w, axis=1, keepdims=True)       # invasion fitness against each subset's population
        valid = (jnp.all(present | ~subsets, axis=1) & jnp.all(jnp.isfinite(f), axis=1)
                 & jnp.all(jnp.where(subsets, f > 0, True), axis=1)
                 & jnp.all(jnp.where(present & ~subsets, s_out <= s.s_min, True), axis=1))
        best = jnp.argmin(jnp.where(valid, sizes, n + 1))
        return jnp.where(subsets[best], f[best], 0.0), valid.any(), valid.sum() > 1

    def merge_closest(z, f):
        alive = f > 0
        d = jnp.linalg.norm(z[:, None] - z[None], axis=-1)
        d = jnp.where(alive[:, None] & alive[None, :] & jnp.triu(jnp.ones((n, n), bool), 1), d, jnp.inf)
        i, j = jnp.argmin(d) // n, jnp.argmin(d) % n
        merged = (f[i] * z[i] + f[j] * z[j]) / (f[i] + f[j])
        return z.at[i].set(merged).at[j].set(0.0), f.at[i].add(f[j]).at[j].set(0.0)

    def invade(run, prm):
        key, k_parent, k_noise, k_pick = jax.random.split(run.key, 4)
        z, f = run.z, run.f
        alive = f > 0

        # 1-3: candidates, their invasion fitness, and one picked by weight
        W = lambda y: jnp.where(alive, payoff(y[:, None], z[None], prm), 0.0) @ f
        parent = jax.random.categorical(k_parent, jnp.log(f), shape=(N,))
        y = z[parent] + s.sigma * jax.random.normal(k_noise, (N, 2), z.dtype)
        inside = jnp.all((y >= 0) & (y <= s.z_max), axis=-1)
        s_y = W(y) - f @ W(z)
        weight = jnp.where(inside & (s_y > s.s_min), s_y, 0.0)
        found = weight.sum() > 0
        pick = jax.random.categorical(k_pick, jnp.log(weight))

        # 4: the new population among the strains and the mutant
        z = jnp.concatenate([z, y[pick][None]])
        present = jnp.append(alive, True)
        f, solved, multiple = equilibrium(payoff(z[:, None], z[None], prm), present)

        # 5: back to K strains: merge the two closest if all K + 1 survive, then drop the empty slot
        full = jnp.all(f > 0)
        zm, fm = merge_closest(z, f)
        z, f = jnp.where(full, zm, z), jnp.where(full, fm, f)
        z = jnp.where(f[:, None] > 0, z, 0.0)
        keep = jnp.argsort(f <= 0, stable=True)[:K]             # occupied slots first
        z, f = z[keep], f[keep]

        invasions = run.invasions + 1
        n_groups = jnp.sum((f > 0) & (group_labels(z, f > 0, s.group_dist * s.sigma) == jnp.arange(K)))
        new = run._replace(key=key, z=z, f=f, invasions=invasions, merges=run.merges + full,
                           multiple=run.multiple + multiple,
                           first_two=jnp.where((run.first_two < 0) & (n_groups >= 2), invasions, run.first_two),
                           reason=jnp.where(invasions >= s.max_invasions, CAPPED, RUNNING))
        rejected = run._replace(key=key, no_equilibrium=run.no_equilibrium + (found & ~solved))
        stopped = run._replace(key=key, reason=jnp.where(run.reason == RUNNING, NO_INVADER, run.reason))
        running = run.reason == RUNNING
        pick_tree = lambda c, a, b: jax.tree.map(lambda x, y: jnp.where(c, x, y), a, b)
        return pick_tree(running & found & solved, new, pick_tree(running & found, rejected, stopped))

    def chunk(run, prm):
        run, _ = jax.lax.scan(lambda run, _: (invade(run, prm), None), run, None, length=SETTLE_WINDOW)
        return run

    return chunk


# ---------- many runs ----------

def simulate(payoff, prm, starts, keys, s, on_chunk=None):
    """Runs from starts (R, 2) with random keys (R,) and parameters prm {name: (R,)}, until every run has
    stopped. Returns the results dict (see results()); on_chunk(results) is called after every chunk."""
    R, K = len(starts), s.max_strains
    z = jnp.zeros((R, K, 2)).at[:, 0].set(jnp.asarray(starts))
    f = jnp.zeros((R, K)).at[:, 0].set(1.0)
    zero = jnp.zeros(R, jnp.int32)
    runs = Run(key=keys, z=z, f=f, reason=zero, invasions=zero, merges=zero, multiple=zero, no_equilibrium=zero,
               first_two=zero - 1)
    prm = {k: jnp.asarray(v) for k, v in prm.items()}
    chunk = jax.jit(jax.vmap(make_chunk(payoff, s)))
    previous = None
    while True:
        runs = chunk(runs, prm)
        reason = np.asarray(runs.reason).copy()
        now = [groups(runs.z[r], runs.f[r], s.group_dist * s.sigma) for r in range(R)]
        if previous is not None:
            for r in np.flatnonzero(reason == RUNNING):
                if same_groups(previous[r], now[r], SETTLE_MOVE * s.sigma):
                    reason[r] = SETTLED
        runs = runs._replace(reason=jnp.asarray(reason, jnp.int32))
        previous = now
        out = results(runs, now, s)
        if on_chunk:
            on_chunk(out)
        if np.all(reason != RUNNING):
            return out


def results(runs, grouped, s):
    R, K = runs.f.shape
    share, mean = np.zeros((R, K)), np.full((R, K, 2), np.nan)
    for r, (sh, m) in enumerate(grouped):
        share[r, :len(sh)], mean[r, :len(sh)] = sh, m
    return dict(z=np.asarray(runs.z), f=np.asarray(runs.f), group_share=share, group_mean=mean,
                n_groups=np.array([len(sh) for sh, _ in grouped]),
                label=np.array([classify(sh, m, s.z_max) for sh, m in grouped]),
                reason=np.array([REASONS[k] for k in np.asarray(runs.reason)]),
                invasions=np.asarray(runs.invasions), merges=np.asarray(runs.merges),
                multiple_equilibria=np.asarray(runs.multiple), no_equilibrium=np.asarray(runs.no_equilibrium),
                first_two_groups=np.asarray(runs.first_two))
