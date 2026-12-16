# Oligomorphic stochastic simulation (OSS) of the two-good game, after Ito & Dieckmann (2014,
# J. Theor. Biol. 360: 290-314, Eqs. 8a/9a): a population of a few strains at their frequency
# equilibrium, invaded one mutant at a time.
#
# State per run: up to K strains, strategy z_k (2 goods) and frequency f_k; unused slots have f = 0.
# The arrays have K + 1 slots: a mutant always has a free slot, and a run whose population keeps
# K + 1 strains stops with status OVERFLOW.
#   W(y) = sum_j f_j P(y, z_j),  Wbar = sum_k f_k W(z_k),  s(y) = W(y) - Wbar (invasion fitness).
#
# One proposal: parent k with probability f_k; mutant y = z_k + N(0, sigma^2) in each good (rejected if
# outside [0, z_max]^2); accepted with probability max(0, s(y)) / bound. bound is a local upper bound on
# s: 2 x the largest s on a grid of mutants within BOUND_RADIUS sigma of every living strain (spacing
# BOUND_STEP sigma, inside the box), at least BOUND_FLOOR, recomputed after every accepted invasion and at
# every stopping check. A proposal with s > bound sets bound = 2 s and is discarded, with the rest of its
# batch, and drawing goes on. Dividing by bound instead of a global payoff range only rescales time:
# proposals are therefore not a time scale (n_proposals counts them).
#
# After an accepted invasion the new population comes from replicator dynamics
#   df_i/dt = f_i (W(z_i) - Wbar),
# started from the previous frequencies x (1 - EPS) and the mutant at EPS, with multiplicative steps
# f_i <- f_i exp(dt g_i), g_i = W(z_i) - Wbar, renormalised; dt = min(0.1 / max|g|, 0.5 / D), D the
# largest payoff difference between survivors against any one partner (keeps the step stable near an
# equilibrium). Strains below F_EXTINCT are removed. Settled when max |g| over survivors < G_TOL, else
# after MAX_STEPS steps the invasion counts as unsettled. The survivors' frequencies are then polished
# with the linear solve sum_j P(z_i, z_j) f_j = c, sum f = 1 (kept only if all positive; otherwise the
# replicator frequencies stay and the failed polish is counted). Every strain removed must have s < 0
# against the new population (above VIOLATION_TOL counts as a violation; the largest such s is kept).
#
# Proposals are drawn in batches: candidates are independent given the state, which changes only at
# an acceptance or a bound raise, so taking the first event of a batch (counting the rejected proposals
# before it) is the same as drawing them one at a time. A batch never runs past the next check,
# snapshot or the proposal cap.
# Stopping: every check_every proposals, s is evaluated on a grid of mutants within 3 sigma of every
# living strain (spacing sigma / 4, inside the box); if none has s > S_TOL the run is finished.

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

EPS = 1e-4                   # the mutant's starting frequency
F_EXTINCT = 1e-9             # strains below this frequency are removed
G_TOL = 1e-12                # replicator dynamics settled: every survivor's |W - Wbar| below this
MAX_STEPS = 10 ** 6          # replicator steps before an invasion counts as unsettled
STEP_MAX = 0.1               # largest |dt (W - Wbar)| in one step
S_TOL = 1e-13                # stopping check: a grid mutant with s above this means not finished
VIOLATION_TOL = 1e-12        # a removed strain with s above this counts as a violation
GRID_RADIUS, GRID_STEP = 3.0, 0.25     # stopping check grid, in sigma
BOUND_RADIUS, BOUND_STEP = 5.0, 0.5    # bound grid, in sigma
BOUND_FLOOR = 1e-15
BATCH = 1024                 # proposals drawn at once (at most check_every)
SIDE_TOL = 0.01              # group_strains: |x1 - x2| within this counts as balanced

RUNNING, FINISHED, CAPPED, OVERFLOW = 0, 1, 2, 3
STATUS_NAMES = {RUNNING: "running", FINISHED: "finished", CAPPED: "capped", OVERFLOW: "overflow"}


def grid_offsets(sigma, radius, step):
    # offsets within radius sigma, spacing step sigma, without (0, 0)
    n = int(round(radius / step))
    i = jnp.arange(-n, n + 1)
    g = jnp.stack(jnp.meshgrid(i, i), axis=-1).reshape(-1, 2)
    keep = (jnp.sum(g ** 2, axis=1) <= n ** 2) & jnp.any(g != 0, axis=1)
    return g[keep] * (step * sigma)


def check_offsets(sigma):
    return grid_offsets(sigma, GRID_RADIUS, GRID_STEP)


def group_strains(z, f, tol=SIDE_TOL):
    # final strains grouped by side: "good 1" (x1 - x2 > tol), "good 2" (x2 - x1 > tol), "balanced"
    # (|x1 - x2| <= tol); per side the total frequency, the frequency-weighted mean strategy and the
    # number of strains (sides without strains are left out)
    z, f = np.asarray(z), np.asarray(f)
    d = z[:, 0] - z[:, 1]
    out = {}
    for name, m in (("good 1", d > tol), ("good 2", d < -tol), ("balanced", np.abs(d) <= tol)):
        m = m & (f > 0)
        if m.any():
            out[name] = dict(share=float(f[m].sum()), mean=f[m] @ z[m] / f[m].sum(), n=int(m.sum()))
    return out


def make_oss(payoff, prm, sigma, x_max, max_strains, check_every, max_proposals, record_every):
    # returns run(key, start) -> dict of results for one run; vmap it over replicates
    C = max_strains + 1
    B = min(BATCH, check_every)
    n_records = max_proposals // record_every if record_every > 0 else 0
    stop_offsets = grid_offsets(sigma, GRID_RADIUS, GRID_STEP)
    bound_offsets = grid_offsets(sigma, BOUND_RADIUS, BOUND_STEP)
    idx = jnp.arange(C)
    big = jnp.iinfo(jnp.int64).max

    def W(y, z, f):
        # sum_j f_j P(y, z_j) for mutants y (..., 2); empty slots (f = 0) contribute nothing, even as NaN
        return jnp.sum(jnp.where(f > 0, payoff(y[..., None, :], z, prm), 0.0) * f, axis=-1)

    def grid_s(z, f, offsets):
        # s on the grid around every living strain; -inf outside the box and around empty slots
        Y = z[:, None, :] + offsets[None, :, :]
        inside = jnp.all((Y >= 0) & (Y <= x_max), axis=-1) & (f > 0)[:, None]
        return jnp.where(inside, W(Y, z, f) - f @ W(z, z, f), -jnp.inf)

    def local_bound(z, f):
        return jnp.maximum(2 * jnp.max(grid_s(z, f, bound_offsets)), BOUND_FLOOR)

    def polish(A, alive):
        # linear solve on the survivors: A_SS f_S = c, sum f_S = 1
        a = alive.astype(A.dtype)
        M = jnp.zeros((C + 1, C + 1), A.dtype)
        M = M.at[:C, :C].set(jnp.where(alive[:, None], jnp.where(alive[None, :], A, 0.0),
                                       jnp.eye(C, dtype=A.dtype)))
        M = M.at[:C, C].set(-a)
        M = M.at[C, :C].set(a)
        rhs = jnp.zeros(C + 1, A.dtype).at[C].set(1.0)
        return jnp.linalg.solve(M, rhs)[:C]

    def invade(st, y, hit):
        # the population after mutant y joins; returns st unchanged where hit is False (the replicator
        # loop then does no steps, so under vmap only runs that invaded pay for it)
        z, f = st["z"], st["f"]
        live_before = jnp.sum(f > 0)
        slot = jnp.argmax(f <= 0)
        z = z.at[slot].set(y)
        alive0 = (f > 0) | (idx == slot)
        A = jnp.where(alive0[:, None] & alive0[None, :], payoff(z[:, None, :], z[None, :, :], prm), 0.0)
        f0 = jnp.where(idx == slot, EPS, f * (1 - EPS))

        def gaps(fr, alive):
            w = A @ fr
            return jnp.where(alive, w - fr @ w, 0.0)

        def cond(c):
            fr, alive, n = c
            return hit & (n < MAX_STEPS) & (jnp.max(jnp.abs(gaps(fr, alive))) >= G_TOL)

        def step(c):
            fr, alive, n = c
            g = gaps(fr, alive)
            Aa = jnp.where(alive[:, None], A, jnp.nan)
            D = jnp.nanmax(jnp.nanmax(Aa, axis=0) - jnp.nanmin(Aa, axis=0))
            dt = jnp.minimum(STEP_MAX / jnp.max(jnp.abs(g)), 0.5 / jnp.maximum(D, 1e-300))
            fr = fr * jnp.exp(dt * g)
            fr = fr / jnp.sum(fr)
            alive = alive & (fr >= F_EXTINCT)
            fr = jnp.where(alive, fr, 0.0)
            return fr / jnp.sum(fr), alive, n + 1

        fr, alive, n = jax.lax.while_loop(cond, step, (f0, alive0, jnp.int64(0)))
        unsettled = hit & (n >= MAX_STEPS)
        fp = polish(A, alive)
        polished = jnp.all(jnp.isfinite(fp)) & jnp.all(jnp.where(alive, fp > 0, True))
        fs = jnp.where(polished, jnp.where(alive, fp, 0.0), fr)
        # violations: removed strains that could invade the new population
        s = A @ fs - fs @ A @ fs
        viol = alive0 & ~alive & (s > VIOLATION_TOL)
        live = jnp.sum(alive)

        new = dict(st)
        pick = lambda a, b: jnp.where(hit, a, b)
        new["z"] = pick(jnp.where(alive[:, None], z, 0.0), st["z"])
        new["f"] = pick(fs, st["f"])
        new["n_accepted"] = st["n_accepted"] + hit
        new["n_unsettled"] = st["n_unsettled"] + unsettled
        new["n_polish_failed"] = st["n_polish_failed"] + (hit & ~polished)
        new["n_violations"] = st["n_violations"] + pick(jnp.sum(viol), 0)
        new["max_violation_s"] = jnp.maximum(st["max_violation_s"], pick(jnp.max(jnp.where(viol, s, -jnp.inf)), -jnp.inf))
        new["max_replicator_steps"] = jnp.maximum(st["max_replicator_steps"], pick(n, 0))
        first = hit & (st["coexist_proposal"] < 0) & (live >= 2)
        new["coexist_proposal"] = jnp.where(first, st["n_proposals"], st["coexist_proposal"])
        new["coexist_z"] = jnp.where(first, new["z"], st["coexist_z"])
        new["coexist_f"] = jnp.where(first, new["f"], st["coexist_f"])
        new["n_back_to_one"] = st["n_back_to_one"] + (hit & (live_before >= 2) & (live == 1))
        new["status"] = jnp.where(hit & (live > max_strains), OVERFLOW, st["status"])
        new["bound"] = pick(local_bound(new["z"], new["f"]), st["bound"])
        return new

    def batch(st):
        key, k1, k2, k3 = jax.random.split(st["key"], 4)
        z, f, bound = st["z"], st["f"], st["bound"]
        stop_at = jnp.minimum(jnp.minimum(st["next_check"], st["next_record"]), max_proposals)
        left = stop_at - st["n_proposals"]
        parent = jax.random.categorical(k1, jnp.log(f), shape=(B,))
        y = z[parent] + sigma * jax.random.normal(k2, (B, 2), z.dtype)
        u = jax.random.uniform(k3, (B,), z.dtype)
        s = jnp.where(jnp.all((y >= 0) & (y <= x_max), axis=-1), W(y, z, f) - f @ W(z, z, f), -jnp.inf)
        valid = jnp.arange(B) < left
        over = valid & (s > bound)                       # bound too small: raise it, discard from here on
        acc = valid & (u * bound < s) & ~over
        first_over = jnp.where(jnp.any(over), jnp.argmax(over), B)
        first_acc = jnp.where(jnp.any(acc), jnp.argmax(acc), B)
        hit = first_acc < first_over
        raised = ~hit & (first_over < B)
        used = jnp.where(hit, first_acc + 1, jnp.where(raised, first_over, jnp.minimum(B, left)))
        st = dict(st, key=key)
        st["n_proposals"] = st["n_proposals"] + used
        st["bound"] = jnp.where(raised, 2 * s[jnp.minimum(first_over, B - 1)], bound)
        st["n_bound_raises"] = st["n_bound_raises"] + raised
        st = invade(st, y[jnp.minimum(first_acc, B - 1)], hit)
        if n_records:
            rec = st["n_proposals"] == st["next_record"]
            r = jnp.minimum(st["rec_n"], n_records - 1)
            st["rec_z"] = jnp.where(rec, st["rec_z"].at[r].set(st["z"]), st["rec_z"])
            st["rec_f"] = jnp.where(rec, st["rec_f"].at[r].set(st["f"]), st["rec_f"])
            st["rec_proposal"] = jnp.where(rec, st["rec_proposal"].at[r].set(st["n_proposals"]), st["rec_proposal"])
            st["rec_accepted"] = jnp.where(rec, st["rec_accepted"].at[r].set(st["n_accepted"]), st["rec_accepted"])
            st["rec_n"] = st["rec_n"] + rec
            st["next_record"] = jnp.where(rec, st["next_record"] + record_every, st["next_record"])
        return st

    def segment(st):
        # batches up to the next check (or the cap, or an overflow), then the check and a new bound
        st = jax.lax.while_loop(
            lambda s_: (s_["n_proposals"] < jnp.minimum(s_["next_check"], max_proposals)) & (s_["status"] == RUNNING),
            batch, st)
        at_check = st["n_proposals"] == st["next_check"]
        done = at_check & (st["status"] == RUNNING) & ~jnp.any(grid_s(st["z"], st["f"], stop_offsets) > S_TOL)
        st["status"] = jnp.where(done, FINISHED, st["status"])
        st["status"] = jnp.where((st["status"] == RUNNING) & (st["n_proposals"] >= max_proposals), CAPPED, st["status"])
        st["bound"] = jnp.where(at_check, local_bound(st["z"], st["f"]), st["bound"])
        st["next_check"] = jnp.where(at_check, st["next_check"] + check_every, st["next_check"])
        return st

    def run(key, start):
        dt = jnp.float64
        z = jnp.zeros((C, 2), dt).at[0].set(jnp.asarray(start, dt))
        f = jnp.zeros(C, dt).at[0].set(1.0)
        i0 = jnp.int64(0)
        st = dict(key=key, z=z, f=f, n_proposals=i0, status=jnp.int64(RUNNING), bound=local_bound(z, f),
                  next_check=jnp.int64(check_every), next_record=jnp.int64(record_every if n_records else big),
                  n_accepted=i0, n_unsettled=i0, n_polish_failed=i0, n_violations=i0, n_back_to_one=i0,
                  n_bound_raises=i0, max_violation_s=jnp.float64(-jnp.inf), max_replicator_steps=i0,
                  coexist_proposal=jnp.int64(-1), coexist_z=jnp.zeros((C, 2), dt), coexist_f=jnp.zeros(C, dt))
        if n_records:
            st.update(rec_z=jnp.full((n_records, C, 2), jnp.nan, dt), rec_f=jnp.full((n_records, C), jnp.nan, dt),
                      rec_proposal=jnp.full(n_records, -1, jnp.int64), rec_accepted=jnp.full(n_records, -1, jnp.int64),
                      rec_n=i0)
        st = jax.lax.while_loop(lambda s_: s_["status"] == RUNNING, segment, st)
        for k in ("key", "next_check", "next_record"):
            st.pop(k)
        return st

    return run
