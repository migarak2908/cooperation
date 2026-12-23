"""Two-good adaptive dynamics with repeated branching.

Works for any payoff model (coop/sim/models.py) over any sweep (coop/sim/sweeps.py). It knows nothing
about a particular model: gradients, Hessians and Jacobians all come from jax applied to the model's
payoff.

With settled_shares (the default) groups' shares are always at their replicator equilibrium, as in standard
adaptive dynamics (mutations rare): each step the shares are solved for the current strategies
(coop/sim/replicator.py), then every group moves at speed share x gradient. Without it, shares and strategies
change together in each step (the engine before settled_shares; also switch off share_speed and x64 for it).

Each run (one parameter point and one start) is advanced `chunk` steps at a time. After each chunk:
  - a stopped group on a saddle is pushed off it along the unstable direction
  - a stopped group at an attracting point whose payoff curves upwards splits in two
  - a run whose traits and shares have settled is finished
  - a run that is cycling gets a smaller time step, one that isn't a larger one (up to max_dt)
Runs start with 2 group slots and move up to 4, then 8, only if a split needs room.
"""

import time
from collections import deque
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from coop.sim import replicator, sweeps

UNSTABLE = 1e-9          # settled shares are unstable if the replicator Jacobian has an eigenvalue above this
NUDGE = 1e-3             # unstable shares are moved this far along the unstable direction before settling again
SETTLE_BATCH = 64        # runs whose shares are settled again together after the stability check


@dataclass
class Settings:
    # traits and starts
    x_max: float = 0.5
    x_min: float = 1e-6
    lo: float = None                 # starts: the four corners of (lo, hi) in both goods;
    hi: float = None                 # None: 0.5% and 99.5% of x_max
    start: tuple = ()                # given starts ((x1, x2), ...): replace the four corners
    # time stepping and stopping
    time_step: float = 0.01          # starting time step (halved while a run is cycling)
    min_dt: float = 1e-5
    max_dt: float = 0.01             # dt doubles each chunk a run isn't cycling, up to this
    chunk: int = 1000                # steps between checks
    max_steps: int = 200_000         # cap per run
    tol: float = 1e-4                # stopped / settled: gradients and payoff gaps below this
    # groups
    k_levels: tuple = (2, 4, 8)      # group slots per run
    batch: dict = field(default_factory=lambda: {2: 16384, 4: 2048, 8: 512})   # runs advanced together per slot count
    small_batch: int = 256           # batch size once few runs are left
    split_gap: float = 0.01          # distance of a split, and of a push off a saddle
    merge_gap: float = 1e-3
    min_share: float = 1e-4          # smaller groups are removed
    lam_min: float = 1e-6            # split only if the curvature is above this
    saddle_tol: float = 1e-4         # Jacobian eigenvalues above this make a saddle (0 = neutral, as when p = q)
    cascade_dist: float = 0.05       # a group splits again only after moving this far from its last split
    cycle_ratio: float = 0.1         # cycling: net movement < this x (chunk * dt * gradient)
    settled_shares: bool = True      # shares at their replicator equilibrium every step (needs x64)
    share_speed: bool = True         # groups move at speed share x gradient (cycling check scaled to match)
    x64: bool = True                 # 64-bit floats (jax_enable_x64 must be on before any array is made)

    @property
    def starts(self):
        if self.start:
            return [tuple(x) for x in self.start]
        lo = 0.005 * self.x_max if self.lo is None else self.lo
        hi = 0.995 * self.x_max if self.hi is None else self.hi
        return [(lo, lo), (lo, hi), (hi, lo), (hi, hi)]

    @property
    def dtype(self):
        return np.float64 if self.x64 else np.float32


def largest_eigen(A):
    """Largest real part of the eigenvalues of a 2x2 matrix [[a, b], [c, d]] and a matching direction
    (its eigenvector when the eigenvalues are real); works for symmetric and non-symmetric A."""
    a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    half_trace, det = (a + d) / 2, a * d - b * c
    lam = half_trace + jnp.sqrt(jnp.maximum(half_trace**2 - det, 0.0))
    v = jnp.where(b != 0, jnp.array([b, lam - a]),
                  jnp.where(c != 0, jnp.array([lam - d, c]),
                            jnp.where(a >= d, jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))))
    return lam, v / jnp.linalg.norm(v)


# ---------- one population: `chunk` steps, and the check after them ----------

def make_engine(model, s):
    """(run_chunk, check), jitted and vmapped over populations. Per population xs: (K slots, 2 goods),
    fs: (K,), a slot with share 0 unused; params: the run's parameter values in model.params order."""
    if s.settled_shares and not s.x64:
        raise SystemExit("settled_shares needs x64: switch on x64, or switch off settled_shares too")
    if s.x64 and not jax.config.jax_enable_x64:
        raise SystemExit("x64 is on but jax_enable_x64 isn't: call jax.config.update('jax_enable_x64', True) "
                         "before any array is made")
    payoff_of = lambda params: lambda y, xs, fs: jnp.sum(fs * model.payoff(y, xs, dict(zip(model.params, params))))
    matrix = lambda params, xs: model.payoff(xs[:, None, :], xs[None, :, :], dict(zip(model.params, params)))

    def run_chunk(params, xs, fs, dt):
        """Old engine: shares and strategies change together in each step."""
        payoff = payoff_of(params)
        group_payoffs = jax.vmap(payoff, in_axes=(0, None, None))
        group_grads = jax.vmap(jax.grad(payoff), in_axes=(0, None, None))
        K = xs.shape[0]
        slots = jnp.arange(K)

        def step(state, _):
            xs, fs = state
            alive = fs > 0

            # 1. compute group grads
            grads = group_grads(xs, xs, fs)

            # 2. update investments (used slots only); with share_speed, at speed share x gradient
            move = dt * fs[:, None] * grads if s.share_speed else dt * grads
            new_xs = jnp.where(alive[:, None], jnp.clip(xs + move, s.x_min, s.x_max), xs)

            # 3. calculate per group payoffs and average payoff
            payoffs = group_payoffs(xs, xs, fs)
            avg_payoff = jnp.sum(fs * payoffs)

            # 4. update population shares
            new_fs = fs + dt * fs * (payoffs - avg_payoff)
            xs, fs = new_xs, new_fs / jnp.sum(new_fs)

            # 5. min check: remove groups below min_share
            fs = jnp.where(fs < s.min_share, 0.0, fs)
            fs = fs / jnp.sum(fs)
            alive = fs > 0

            # 6. merge check: the closest pair of groups, if closer than merge_gap
            dist = jnp.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=-1)
            dist = jnp.where(alive[:, None] & alive[None, :] & (slots[:, None] < slots[None, :]), dist, jnp.inf)
            i, j = jnp.argmin(dist) // K, jnp.argmin(dist) % K
            merge = dist[i, j] < s.merge_gap
            merged_x = (fs[i] * xs[i] + fs[j] * xs[j]) / (fs[i] + fs[j])
            xs = jnp.where(merge, xs.at[i].set(merged_x), xs)
            fs = jnp.where(merge, fs.at[i].add(fs[j]).at[j].set(0.0), fs)
            return (xs, fs), None

        (xs, fs), _ = jax.lax.scan(step, (xs, fs), None, length=s.chunk)
        return xs, fs, jnp.zeros(K, bool), jnp.array(True)

    def run_chunk_settled(params, xs, fs, dt):
        """Each step: shares at equal payoffs for the current strategies, then strategies move at speed share x
        gradient. If equal payoffs would need a share below min_share (a group is dying out) the run waits
        for the rest of the chunk; the shares are then settled with the replicator equation, which removes
        that group. Returns strategies, shares, the slots whose group died out, and whether shares settled."""
        group_grads = jax.vmap(jax.grad(payoff_of(params)), in_axes=(0, None, None))
        K = xs.shape[0]
        slots = jnp.arange(K)

        def step(state, _):
            xs, fs, waiting = state
            alive = fs > 0

            # 1. shares at equal payoffs, unless a group is dying out
            f_eq = replicator.equal_payoff(matrix(params, xs), alive)
            ok = jnp.all(jnp.where(alive, jnp.isfinite(f_eq) & (f_eq >= s.min_share), True))
            waiting = waiting | ~ok
            fs = jnp.where(waiting, fs, f_eq)

            # 2.-3. gradients with those shares; move at speed share x gradient
            grads = group_grads(xs, xs, fs)
            moving = alive & ~waiting
            xs = jnp.where(moving[:, None], jnp.clip(xs + dt * fs[:, None] * grads, s.x_min, s.x_max), xs)

            # 4. merge check: the closest pair of groups, if closer than merge_gap
            dist = jnp.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=-1)
            dist = jnp.where(alive[:, None] & alive[None, :] & (slots[:, None] < slots[None, :]), dist, jnp.inf)
            i, j = jnp.argmin(dist) // K, jnp.argmin(dist) % K
            merge = dist[i, j] < s.merge_gap
            merged_x = (fs[i] * xs[i] + fs[j] * xs[j]) / (fs[i] + fs[j])
            xs = jnp.where(merge, xs.at[i].set(merged_x), xs)
            fs = jnp.where(merge, fs.at[i].add(fs[j]).at[j].set(0.0), fs)
            return (xs, fs, waiting), None

        (xs, fs, _), _ = jax.lax.scan(step, (xs, fs, jnp.array(False)), None, length=s.chunk)
        # settle the shares once more, so they match the final strategies
        new_fs, settled = replicator.settle(matrix(params, xs), fs, s.min_share)
        return xs, new_fs, (fs > 0) & (new_fs == 0), settled

    def check(params, xs, fs):
        """Per group, with goods at a wall left out:
          g:      size of the selection gradient (a good pushed against its wall counts as 0)
          lam, v: largest curvature of a mutant's payoff and its direction (branching if lam > 0)
          mu, u:  largest eigenvalue of the selection-gradient Jacobian, i.e. as the whole group moves,
                  and its direction (a saddle if mu > 0)
        Per run:
          gap:    largest difference between a group's payoff and the average (shares still changing)"""
        payoff = payoff_of(params)
        alive = fs > 0
        free = (s.x_min < xs) & (xs < s.x_max)
        free2 = free[:, :, None] & free[:, None, :]

        grads = jax.vmap(jax.grad(payoff), in_axes=(0, None, None))(xs, xs, fs)
        pushed_against_wall = ((xs <= s.x_min) & (grads <= 0)) | ((xs >= s.x_max) & (grads >= 0))
        g = jnp.max(jnp.where(pushed_against_wall, 0.0, jnp.abs(grads)), axis=-1)

        payoffs = jax.vmap(payoff, in_axes=(0, None, None))(xs, xs, fs)
        gap = jnp.max(jnp.where(alive, jnp.abs(payoffs - jnp.sum(fs * payoffs)), 0.0))

        H = jax.vmap(jax.hessian(payoff), in_axes=(0, None, None))(xs, xs, fs)
        lam, v = jax.vmap(largest_eigen)(jnp.where(free2, H, 0.0))

        def jacobian(i):        # selection gradient of group i as its trait moves (other groups fixed)
            return jax.jacfwd(lambda x: jax.grad(payoff)(x, xs.at[i].set(x), fs))(xs[i])
        J = jax.vmap(jacobian)(jnp.arange(xs.shape[0]))
        J = jnp.where(free2, J, 0.0) - jnp.eye(2) * ~free[:, None, :]           # goods at a wall: stable
        mu, u = jax.vmap(largest_eigen)(J)
        return g, gap, lam, v, mu, u

    settle = lambda A, f: replicator.settle(A, f, s.min_share)
    chunk = run_chunk_settled if s.settled_shares else run_chunk
    # vmap: many populations at once
    return (jax.jit(jax.vmap(chunk)), jax.jit(jax.vmap(check)), jax.jit(jax.vmap(matrix)), jax.jit(jax.vmap(settle)))


def unstable_direction(A, f):
    """Largest real eigenvalue of the replicator equation's Jacobian at shares f, over the present groups
    and restricted to changes that keep sum f = 1, and its direction as a change of every slot's share."""
    present = np.flatnonzero(f > 0)
    Ap, fp = A[np.ix_(present, present)], f[present]
    w = Ap @ fp
    J = np.diag(w - fp @ w) + fp[:, None] * (Ap - w[None, :] - (Ap.T @ fp)[None, :])
    Q = np.linalg.svd(np.ones((1, len(fp))))[2][1:].T              # orthonormal basis of sum = 0
    vals, vecs = np.linalg.eig(Q.T @ J @ Q)
    k = np.argmax(vals.real)
    direction = np.zeros_like(f)
    direction[present] = Q @ vecs[:, k].real
    return vals[k].real, direction


# ---------- running every population until it has finished ----------

class Runs:
    """State of every run; slots up to the largest K, unused ones with share 0."""

    def __init__(self, model, sweep, s, n):
        starts = s.starts
        self.shape, (I, _, _), values = sweeps.layout(sweep, n, len(starts))   # (start, panel a, panel b, row, column)
        N, k = I.size, s.k_levels[-1]
        self.params = np.stack([values[name] for name in model.params], axis=1).astype(s.dtype)
        self.xs = np.repeat(np.array(starts)[I][:, None, :], k, axis=1).astype(s.dtype)
        self.fs = np.zeros((N, k), s.dtype)
        self.fs[:, 0] = 1.0
        self.origin = np.full((N, k, 2), np.nan)          # where each group last split
        self.dt = np.full(N, s.time_step, s.dtype)
        self.steps = np.zeros(N, int)
        self.time = np.zeros(N)                           # time so far
        self.status = np.zeros(N, int)                    # 0 running, 1 finished, 2 hit max_steps
        self.max_k = np.full(N, s.k_levels[0])            # most slots the run needed
        self.overflow = np.zeros(N, bool)                 # wanted more than k_levels[-1] slots
        self.pushes = np.zeros(N, int)                    # times a group was pushed off a saddle
        self.first_branch = np.full((N, 2), np.nan)       # where the run first split or was pushed; NaN: never
        self.died_splits = np.zeros(N, int)               # split groups that died out before moving cascade_dist
        self.unstable = np.zeros(N, int)                  # times settled shares were found unstable
        self.unsettled = np.zeros(N, int)                 # share solves that did not settle

    def results(self):
        s = self.shape
        return dict(xs=self.xs.reshape(*s, -1, 2), fs=self.fs.reshape(*s, -1), steps=self.steps.reshape(s),
                    status=self.status.reshape(s), dt=self.dt.reshape(s), max_k=self.max_k.reshape(s),
                    overflow=self.overflow.reshape(s), pushes=self.pushes.reshape(s),
                    first_branch=self.first_branch.reshape(*s, 2), died_splits=self.died_splits.reshape(s),
                    unstable=self.unstable.reshape(s), unsettled=self.unsettled.reshape(s))


def advance(engine, s, runs, ids, K, size):
    """One chunk for the runs in ids (all with K slots), then the check and the decisions. Returns the
    runs that carry on at this K, and those that moved up to more slots."""
    run_chunk_all, check_all, _, _ = engine
    ids = np.array(ids)
    n = len(ids)
    padded = np.concatenate([ids, np.repeat(ids[:1], size - n)])     # fixed batch size
    params = runs.params[padded]
    x_start = runs.xs[ids, :K]
    xs, fs, extinct, settled = (np.array(a) for a in run_chunk_all(params, runs.xs[padded, :K], runs.fs[padded, :K],
                                                                   runs.dt[padded]))
    extinct, settled = extinct[:n], settled[:n]
    if s.settled_shares:
        unstable, extinct2, settled2 = settle_unstable(engine, params, xs, fs, n)
        runs.unstable[ids] += unstable
        extinct, settled = extinct | extinct2, settled & settled2
    runs.unsettled[ids] += ~settled
    g, gap, lam, v, mu, u = (np.asarray(a)[:n] for a in check_all(params, xs, fs))
    xs, fs = xs[:n], fs[:n]
    # a split group that died out before moving cascade_dist away: the engine won't split there again
    near_origin = np.linalg.norm(xs - runs.origin[ids, :K], axis=-1) < s.cascade_dist        # never split: False
    runs.died_splits[ids] += (extinct & near_origin).sum(axis=1)
    runs.steps[ids] += s.chunk
    runs.time[ids] += s.chunk * runs.dt[ids]

    alive = fs > 0
    stopped = alive & (g < s.tol)

    # a stopped group on a saddle is pushed off it along the unstable direction
    saddle = stopped & (mu > s.saddle_tol)
    first = saddle.any(axis=1) & np.isnan(runs.first_branch[ids, 0])
    runs.first_branch[ids[first]] = xs[first, saddle[first].argmax(axis=1)]
    xs = np.where(saddle[..., None], np.clip(xs + s.split_gap * u, s.x_min, s.x_max), xs)
    runs.xs[ids, :K], runs.fs[ids, :K] = xs, fs
    runs.pushes[ids] += saddle.sum(axis=1)

    # a stopped group at an attracting point with upward curvature splits, unless it split nearby;
    # the run is finished once nothing moves, no shares change and nothing splits or is pushed
    moved_away = ~(np.linalg.norm(xs - runs.origin[ids, :K], axis=-1) < s.cascade_dist)   # never split: True
    split_wanted = stopped & ~saddle & (lam > s.lam_min) & moved_away
    g_max = np.where(alive, g, 0.0).max(axis=1)
    busy = split_wanted.any(axis=1) | saddle.any(axis=1)
    finished = (g_max < s.tol) & (gap < s.tol) & ~busy

    # cycling (large gradient, hardly any net movement): halve dt; otherwise let it grow, up to max_dt.
    # With share_speed groups move at share x gradient, so the expected movement uses the largest fs * g
    net = np.where(alive, np.linalg.norm(xs - x_start, axis=-1), 0.0).max(axis=1)
    speed_max = np.where(alive, fs * g, 0.0).max(axis=1) if s.share_speed else g_max
    cycling = ~finished & ~busy & (net < s.cycle_ratio * s.chunk * runs.dt[ids] * speed_max)
    runs.dt[ids] = np.where(cycling, np.maximum(runs.dt[ids] / 2, s.min_dt), np.minimum(runs.dt[ids] * 2, s.max_dt))

    moved_up = np.zeros(len(ids), bool)
    for r in np.flatnonzero(split_wanted.any(axis=1)):
        moved_up[r] = split(s, runs, ids[r], np.flatnonzero(split_wanted[r]), v[r], K) != K

    capped = runs.steps[ids] >= s.max_steps
    done = finished | capped
    runs.status[ids] = np.where(finished, 1, np.where(capped, 2, 0))
    return ids[~done & ~moved_up], ids[moved_up & ~done]


def settle_unstable(engine, params, xs, fs, n):
    """In runs with 2 or more groups (the first n of the batch), shares that are an unstable equilibrium of
    the replicator equation are moved slightly along the unstable direction and settled again; fs is
    changed in place. Returns per run: unstable (found or not), slots whose group died out, settled."""
    _, _, matrix_all, settle_all = engine
    A = np.asarray(matrix_all(params, xs))
    unstable, extinct, settled = np.zeros(n, bool), np.zeros(fs[:n].shape, bool), np.ones(n, bool)
    for r in np.flatnonzero((fs[:n] > 0).sum(axis=1) >= 2):
        largest, direction = unstable_direction(A[r], fs[r])
        if largest > UNSTABLE:
            unstable[r] = True
            nudged = np.where(fs[r] > 0, np.maximum(fs[r] + NUDGE * direction, NUDGE * fs[r]), 0.0)
            fs[r] = nudged / nudged.sum()
    todo = np.flatnonzero(unstable)
    for k in range(0, len(todo), SETTLE_BATCH):          # fixed batch size: compiled once
        rows = todo[k:k + SETTLE_BATCH]
        padded = np.concatenate([rows, np.repeat(rows[:1], SETTLE_BATCH - len(rows))])
        new_fs, ok = (np.asarray(a)[:len(rows)] for a in settle_all(A[padded], fs[padded]))
        extinct[rows] = (fs[rows] > 0) & (new_fs == 0)
        settled[rows] = ok
        fs[rows] = new_fs
    return unstable, extinct, settled


def split(s, runs, run, groups, v, K):
    """Split each group in groups along its direction v into a free slot, moving the run up to more
    slots if needed. Returns the slot count used."""
    levels = s.k_levels[s.k_levels.index(K):]
    K = next((k for k in levels if (runs.fs[run, :k] == 0).sum() >= len(groups)), levels[-1])
    free = list(np.flatnonzero(runs.fs[run, :K] == 0))
    runs.overflow[run] |= len(free) < len(groups)
    for w in groups[:len(free)]:
        f = free.pop(0)
        x = runs.xs[run, w].copy()
        if np.isnan(runs.first_branch[run, 0]):
            runs.first_branch[run] = x
        runs.xs[run, w] = np.clip(x - s.split_gap * v[w], s.x_min, s.x_max)
        runs.xs[run, f] = np.clip(x + s.split_gap * v[w], s.x_min, s.x_max)
        runs.fs[run, w] = runs.fs[run, f] = runs.fs[run, w] / 2
        runs.origin[run, w] = runs.origin[run, f] = x
    runs.max_k[run] = max(runs.max_k[run], K)
    return K


def simulate(model, sweep, s, n, record=None):
    """Every run of the sweep until it has finished; returns the final state (Runs.results).

    record: optional function of the Runs object, called once when they are created (before any chunk,
    so the start is recorded and can be changed) and after every chunk."""
    engine = make_engine(model, s)
    runs = Runs(model, sweep, s, n)
    if record:
        record(runs)
    N = runs.status.size
    waiting = {K: deque() for K in s.k_levels}         # runs waiting for a place in a batch
    running = {K: [] for K in s.k_levels}              # runs in the batch at each slot count
    waiting[s.k_levels[0]].extend(range(N))
    t0, chunks = time.time(), 0

    while any(waiting[K] or running[K] for K in s.k_levels):
        for K in s.k_levels:
            if not (waiting[K] or running[K]):
                continue
            # fixed batch size (smaller once few runs are left), topped up from the waiting runs
            big = min(s.batch[K], N)
            size = big if len(waiting[K]) + len(running[K]) > s.small_batch else min(s.small_batch, big)
            while len(running[K]) < size and waiting[K]:
                running[K].append(waiting[K].popleft())

            stay, moved_up = advance(engine, s, runs, running[K], K, size)
            running[K] = list(stay)
            for run in moved_up:
                waiting[runs.max_k[run]].append(run)
            chunks += 1
            if record:
                record(runs)

        if chunks % 20 == 0:
            print(f"  {time.time() - t0:6.0f}s  finished {int((runs.status > 0).sum())}/{N}  "
                  + ", ".join(f"K={K}: {len(waiting[K]) + len(running[K])} left" for K in s.k_levels), flush=True)
    return runs.results()
