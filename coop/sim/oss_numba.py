"""The OSS of coop/sim/oss_id.py (the reference), one run at a time on a CPU core, compiled with Numba. The
algorithm is the same; only how it is run differs:
  - mutation attempts are drawn one at a time, not in blocks (the same process: the population doesn't
    change until one is accepted), and the scale c is computed once after each change of the population
  - the equal-payoff shares come from a small Gaussian elimination with partial pivoting; a singular system
    fails the replacement test
  - the replicator equation is solved with ROS2 (Verwer et al. 1999), a second-order L-stable Rosenbrock
    method with the analytic Jacobian and adaptive steps (the equation is stiff), in place of Diffrax's
    Kvaerno5; the same tolerances, settled test, removal of strains below eps, step and time limits
  - the groups and the settled test are written in Numba with the rules of coop/sim/groups.py

run_one(rng, b1, b2, p, q, start, settings) -> (strains, shares, invasions, time, reason) takes one run from
start to stop with a numpy Generator; it releases the GIL, so runs can share a ThreadPoolExecutor.
groups(strains, shares, dist) -> (shares, means) of the groups, for groups.classify.
"""

from math import expm1, sqrt

import numpy as np
from numba import njit

from coop.sim import replicator
from coop.sim.groups import GROUP_DIST, SETTLE_MOVE, SETTLE_SHARE
from coop.sim.numba_payoff import payoff
from coop.sim.oss_id import (C_MIN, CAPPED, GRID_STEPS, MAX_FAILS, MAX_INVASIONS, MAX_STRAINS, NO_INVADER,
                             NOT_SETTLED, REASONS, RUNNING, SCALE_MARGIN, SETTLE_EVERY, SETTLED, TOO_MANY)

SLOTS = MAX_STRAINS + 1                                  # one more slot holds a joining mutant
STEPS = np.array(sorted({sign * x for x in GRID_STEPS for sign in (-1, 1)}))    # the scale's grid, in sigma
GAP = replicator.SETTLED                                 # settled: every payoff within this of the mean
RTOL, ATOL = 1e-6, 1e-9                                  # step-size control, as in replicator.settle
GAMMA = 1 + 1 / sqrt(2)                                  # ROS2


# ---------- payoffs ----------

@njit(nogil=True, cache=True)
def P(y1, y2, x1, x2, prm):
    return payoff(y1, y2, x1, x2, prm[0], prm[1], prm[2], prm[3])


@njit(nogil=True, cache=True)
def matrix(z, n, prm):
    """A[i, j] = P(z_i, z_j) for the first n strains."""
    A = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = P(z[i, 0], z[i, 1], z[j, 0], z[j, 1], prm)
    return A


@njit(nogil=True, cache=True)
def W(y1, y2, z, f, n, prm):
    """Payoff of strategy y against the population."""
    w = 0.0
    for j in range(n):
        w += f[j] * P(y1, y2, z[j, 0], z[j, 1], prm)
    return w


@njit(nogil=True, cache=True)
def invasion_probability(a, K):
    """(2 p - 1) / p with p = 1 / (1 + exp(-K a)); 0 if a <= 0 (as oss_id.invasion_probability)."""
    return max(0.0, -expm1(-K * a))


@njit(nogil=True, cache=True)
def scale(z, f, n, prm, wbar, sigma, z_max, K):
    """c = min(1, SCALE_MARGIN x the largest invasion probability on the grid around every strain)."""
    best = 0.0
    for i in range(n):
        for a in STEPS:
            y1 = min(max(z[i, 0] + sigma * a, 0.0), z_max)
            for b in STEPS:
                y2 = min(max(z[i, 1] + sigma * b, 0.0), z_max)
                best = max(best, invasion_probability(W(y1, y2, z, f, n, prm) - wbar, K))
    return min(1.0, SCALE_MARGIN * best)


# ---------- linear algebra and the replacement test ----------

@njit(nogil=True, cache=True)
def solve(M, rhs):
    """x with M x = rhs, by Gaussian elimination with partial pivoting; ok False if M is singular."""
    M, x = M.copy(), rhs.copy()
    n = len(x)
    for k in range(n):
        piv = k + np.argmax(np.abs(M[k:, k]))
        if M[piv, k] == 0.0:
            return x, False
        if piv != k:
            for col in range(n):
                M[k, col], M[piv, col] = M[piv, col], M[k, col]
            x[k], x[piv] = x[piv], x[k]
        for row in range(k + 1, n):
            r = M[row, k] / M[k, k]
            for col in range(k, n):
                M[row, col] -= r * M[k, col]
            x[row] -= r * x[k]
    for k in range(n - 1, -1, -1):
        for col in range(k + 1, n):
            x[k] -= M[k, col] * x[col]
        x[k] /= M[k, k]
    return x, np.all(np.isfinite(x))


@njit(nogil=True, cache=True)
def equal_payoff(A):
    """Shares at which every strain earns the same payoff (the bordered system of replicator.equal_payoff)."""
    n = len(A)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A
    M[:n, n] = -1.0
    M[n, :n] = 1.0
    rhs = np.zeros(n + 1)
    rhs[n] = 1.0
    x, ok = solve(M, rhs)
    f = x[:n].copy()
    return f / f.sum(), ok


@njit(nogil=True, cache=True)
def replaces(z, f, n, i, m1, m2, prm, eps):
    """Step 5: (whether mutant m replaces strain i, the equal-payoff shares with m in i's place)."""
    new_z = z.copy()
    new_z[i, 0], new_z[i, 1] = m1, m2
    A = matrix(new_z, n, prm)
    new_f, ok = equal_payoff(A)
    if not ok or not np.all(np.isfinite(new_f) & (new_f > eps)):
        return False, new_f
    parent = 0.0
    for j in range(n):
        parent += P(z[i, 0], z[i, 1], new_z[j, 0], new_z[j, 1], prm) * new_f[j]
    return parent < new_f @ A @ new_f, new_f


# ---------- settling the shares (replicator.settle) ----------

@njit(nogil=True, cache=True)
def gap(A, f, present):
    w = A @ f
    wbar = f @ w
    g = 0.0
    for i in range(len(f)):
        if present[i]:
            g = max(g, abs(w[i] - wbar))
    return g


@njit(nogil=True, cache=True)
def field(A, f, present):
    w = A @ f
    return np.where(present, f * (w - f @ w), 0.0)


@njit(nogil=True, cache=True)
def jacobian(A, f, present):
    """d field_i / d f_j = delta_ij (w_i - wbar) + f_i (A_ij - w_j - (A^T f)_j) for present i, else 0."""
    w, v = A @ f, A.T @ f
    wbar = f @ w
    n = len(f)
    J = np.zeros((n, n))
    for i in range(n):
        if present[i]:
            for j in range(n):
                J[i, j] = f[i] * (A[i, j] - w[j] - v[j])
            J[i, i] += w[i] - wbar
    return J


@njit(nogil=True, cache=True)
def integrate(A, f, present, eps):
    """One solve: ROS2 steps from f until the settled or the extinct event, or out of steps or time.
    Returns (f, settled event, extinct event)."""
    n = len(f)
    t, h = 0.0, 1.0
    for _ in range(replicator.MAX_STEPS):
        M = np.eye(n) - GAMMA * h * jacobian(A, f, present)
        k1, ok1 = solve(M, field(A, f, present))
        k2, ok2 = solve(M, field(A, f + h * k1, present) - 2 * k1)
        if not (ok1 and ok2):
            h /= 2
            continue
        new = f + 1.5 * h * k1 + 0.5 * h * k2
        scale_ = ATOL + RTOL * np.maximum(np.abs(f), np.abs(new))
        err = sqrt(np.mean((0.5 * h * (k1 + k2) / scale_)**2))
        if err <= 1.0:
            t += h
            f = new
            settled_event = gap(A, f, present) < GAP
            extinct_event = np.any(present & (f < eps * (1 - 1e-9)))
            if settled_event or extinct_event:
                return f, settled_event, extinct_event
            if t >= replicator.T_END:
                break
        h *= 10.0 if err == 0 else min(10.0, max(0.2, 0.9 / sqrt(err)))
        h = min(h, replicator.T_END - t)
    return f, False, False


@njit(nogil=True, cache=True)
def settle(A, f, eps):
    """As replicator.settle: (shares, settled)."""
    present = f > 0
    settled = gap(A, f, present) < GAP
    done, solves = settled, 0
    while not done and solves <= SLOTS:
        f, settled_event, extinct_event = integrate(A, f, present, eps)
        if extinct_event:
            present = present & ~(f < eps)
        f = np.where(present, f, 0.0)
        f = f / f.sum()
        settled = settled_event or (extinct_event and gap(A, f, present) < GAP)
        done = settled or not extinct_event
        solves += 1
    return f, settled


# ---------- groups (coop/sim/groups.py) ----------

@njit(nogil=True, cache=True)
def groups(z, f, dist):
    """(shares, frequency-weighted means) of the groups of the strains with f > 0: strains linked by a chain
    of strains within dist of each other, each group labelled by its lowest index, in index order."""
    n = len(f)
    label = np.arange(n)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(n):
                if f[i] > 0 and f[j] > 0 and label[j] < label[i] and \
                        sqrt((z[i, 0] - z[j, 0])**2 + (z[i, 1] - z[j, 1])**2) <= dist:
                    label[i] = label[j]
                    changed = True
    roots = [k for k in range(n) if f[k] > 0 and label[k] == k]
    shares, means = np.zeros(len(roots)), np.zeros((len(roots), 2))
    for g, k in enumerate(roots):
        for i in range(n):
            if f[i] > 0 and label[i] == k:
                shares[g] += f[i]
                means[g] += f[i] * z[i]
        means[g] /= shares[g]
    return shares, means


@njit(nogil=True, cache=True)
def same_groups(sa, ma, sb, mb, move):
    """As groups.same_groups."""
    if len(sa) != len(sb):
        return False
    for a in range(len(sa)):
        d = np.sqrt(((ma[a] - mb)**2).sum(axis=1))
        b = np.argmin(d)
        if d[b] > move or abs(sa[a] - sb[b]) > SETTLE_SHARE:
            return False
    return True


# ---------- one run ----------

@njit(nogil=True, cache=True)
def _run(rng, prm, x1, x2, sigma, mu, n_pop, z_max, K):
    eps = 1 / n_pop
    z, f = np.zeros((SLOTS, 2)), np.zeros(SLOTS)
    z[0, 0], z[0, 1], f[0] = x1, x2, 1.0
    n = 1                                                # strains, in the first n slots
    t, invasions, reason = 0.0, 0, RUNNING
    previous_s, previous_m = groups(z, f, GROUP_DIST * sigma)
    next_check = SETTLE_EVERY
    while reason == RUNNING:
        # 2. the scale, once per population
        A = matrix(z, n, prm)
        wbar = f[:n] @ A @ f[:n]
        c = scale(z, f, n, prm, wbar, sigma, z_max, K)
        if c <= K * C_MIN:
            reason = NO_INVADER
            break

        # 3-4. attempts one at a time until one is accepted
        fails, accepted = 0, False
        while not accepted:
            u, parent = rng.random(), 0
            while parent < n - 1 and u >= f[:parent + 1].sum():
                parent += 1
            m1 = min(max(z[parent, 0] + sigma * rng.standard_normal(), 0.0), z_max)
            m2 = min(max(z[parent, 1] + sigma * rng.standard_normal(), 0.0), z_max)
            t += rng.standard_exponential() / (mu * n_pop * c)
            accepted = rng.random() * c < invasion_probability(W(m1, m2, z, f, n, prm) - wbar, K)
            if not accepted:
                fails += 1
                if fails >= MAX_FAILS:
                    break
        if not accepted:
            reason = NO_INVADER
            break
        invasions += 1

        # 5. replacement, or 6. the mutant joins and the shares settle
        replaced, new_f = replaces(z, f, n, parent, m1, m2, prm, eps)
        if replaced:
            z[parent, 0], z[parent, 1] = m1, m2
            f[:n] = new_f
        if invasions >= MAX_INVASIONS:
            reason = CAPPED
        if not replaced:
            z[n, 0], z[n, 1] = m1, m2
            f[:n] *= 1 - eps
            f[n] = eps
            settled_f, ok = settle(matrix(z, n + 1, prm), f[:n + 1].copy(), eps)
            keep = np.flatnonzero(settled_f > 0)                 # occupied slots first
            z_new, f_new = np.zeros((SLOTS, 2)), np.zeros(SLOTS)
            z_new[:len(keep)], f_new[:len(keep)] = z[keep], settled_f[keep]
            z, f, n = z_new, f_new, len(keep)
            if not ok:
                reason = NOT_SETTLED
            elif n > MAX_STRAINS:
                reason = TOO_MANY

        # the settled test
        if reason == RUNNING and invasions >= next_check:
            now_s, now_m = groups(z, f, GROUP_DIST * sigma)
            if same_groups(previous_s, previous_m, now_s, now_m, SETTLE_MOVE * sigma):
                reason = SETTLED
            previous_s, previous_m = now_s, now_m
            next_check += SETTLE_EVERY
    return z[:n].copy(), f[:n].copy(), invasions, t, reason


def run_one(rng, b1, b2, p, q, start, settings):
    """One run from start (x1, x2) with settings (oss_id.Settings) and a numpy Generator. Returns (strains (n, 2),
    shares (n,), invasions, time, reason)."""
    s = settings
    z, f, invasions, t, reason = _run(rng, (float(b1), float(b2), float(p), float(q)), float(start[0]),
                                      float(start[1]), s.sigma, s.mu, s.n, s.z_max, s.K)
    return z, f, invasions, t, REASONS[reason]
