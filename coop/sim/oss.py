# Oligomorphic stochastic simulation (OSS) of the two-good game, after Ito & Dieckmann (2014,
# J. Theor. Biol. 360: 290-314, Eqs. 8a/9a): a population of a few strains at their frequency
# equilibrium, invaded one mutant at a time.
#
# State per run: up to K strains, strategy z_k (2 goods) and frequency f_k; unused slots have f = 0.
# The arrays have K + 1 slots: a mutant always has a free slot, and a run whose equilibrium keeps
# K + 1 strains stops with status OVERFLOW.
#   W(y) = sum_j f_j P(y, z_j),  Wbar = sum_k f_k W(z_k),  s(y) = W(y) - Wbar (invasion fitness).
# One round: parent k with probability f_k; mutant y = z_k + N(0, sigma^2) in each good (rejected if
# outside [0, z_max]^2); accepted with probability max(0, s(y)) / alpha. An accepted mutant joins, the
# new frequencies solve sum_j P(z_i, z_j) f_j = c for every living i with sum f = 1; while any frequency
# is negative the most negative strain is removed and the system solved again. Every strain removed
# that way must have s < 0 against the new population, otherwise it counts as a violation (the largest
# such s is kept); a solve that gives non-finite frequencies rejects the mutant and is counted. Strains
# below F_MIN are then removed (no merging) and the frequencies renormalised.
# Rounds are drawn in batches: candidates are independent given the state, which only changes at an
# acceptance, so taking the first accepted candidate of a batch (counting the rejected ones before it)
# is the same process as drawing them one at a time. A batch never runs past the next check, snapshot
# or the round cap.
# Stopping: every check_every rounds, s is evaluated on a grid of mutants within 3 sigma of every
# living strain (spacing sigma / 4, inside the box); if none has s > S_TOL the run is finished.

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

F_MIN = 1e-6                 # strains below this frequency are removed
S_TOL = 1e-13                # stopping check: a grid mutant with s above this means not finished
VIOLATION_TOL = 1e-12        # a removed strain with s above this counts as a violation
GRID_RADIUS = 3.0            # stopping check: mutants within this many sigma ...
GRID_STEP = 0.25             # ... spaced this many sigma apart
BATCH = 1024                 # candidate rounds drawn at once (at most check_every)

RUNNING, FINISHED, CAPPED, OVERFLOW = 0, 1, 2, 3
STATUS_NAMES = {RUNNING: "running", FINISHED: "finished", CAPPED: "capped", OVERFLOW: "overflow"}


def check_offsets(sigma):
    # grid of mutant offsets within GRID_RADIUS sigma, spacing GRID_STEP sigma, without (0, 0)
    n = int(round(GRID_RADIUS / GRID_STEP))
    i = jnp.arange(-n, n + 1)
    g = jnp.stack(jnp.meshgrid(i, i), axis=-1).reshape(-1, 2)
    keep = (jnp.sum(g ** 2, axis=1) <= n ** 2) & jnp.any(g != 0, axis=1)
    return g[keep] * (GRID_STEP * sigma)


def make_oss(payoff, prm, alpha, sigma, x_max, max_strains, check_every, max_rounds, record_every):
    # returns run(key, start) -> dict of results for one run; vmap it over replicates
    C = max_strains + 1
    B = min(BATCH, check_every)
    n_records = max_rounds // record_every if record_every > 0 else 0
    offsets = check_offsets(sigma)
    idx = jnp.arange(C)
    big = jnp.iinfo(jnp.int64).max

    def W(y, z, f):
        # sum_j f_j P(y, z_j) for mutants y (..., 2); empty slots (f = 0) contribute nothing, even as NaN
        return jnp.sum(jnp.where(f > 0, payoff(y[..., None, :], z, prm), 0.0) * f, axis=-1)

    def solve(A, active):
        # frequencies on the active strains: A_SS f_S = c, sum f_S = 1; inactive f = 0
        a = active.astype(A.dtype)
        M = jnp.zeros((C + 1, C + 1), A.dtype)
        M = M.at[:C, :C].set(jnp.where(active[:, None], jnp.where(active[None, :], A, 0.0),
                                       jnp.eye(C, dtype=A.dtype)))
        M = M.at[:C, C].set(-a)
        M = M.at[C, :C].set(a)
        rhs = jnp.zeros(C + 1, A.dtype).at[C].set(1.0)
        return jnp.linalg.solve(M, rhs)[:C]

    def invade(st, y):
        z, f = st["z"], st["f"]
        live_before = jnp.sum(f > 0)
        slot = jnp.argmax(f <= 0)
        z = z.at[slot].set(y)
        active0 = (f > 0) | (idx == slot)
        A = payoff(z[:, None, :], z[None, :, :], prm)          # A_ij = P(z_i, z_j)

        def step(_, c):
            active, fs, done = c
            fs_new = solve(A, active)
            neg = active & (fs_new <= 0)
            worst = jnp.argmin(jnp.where(active, fs_new, jnp.inf))
            done_now = ~jnp.any(neg)
            active = jnp.where(done | done_now, active, active & (idx != worst))
            fs = jnp.where(done, fs, fs_new)
            return active, fs, done | done_now
        active, fs, _ = jax.lax.fori_loop(0, C, step, (active0, jnp.zeros(C, A.dtype), False))
        fs = jnp.where(active, fs, 0.0)
        ok = jnp.all(jnp.isfinite(fs))
        # violations: strains removed for a negative frequency that could invade the new population
        A0 = jnp.where(active0[:, None] & active0[None, :], A, 0.0)
        s = A0 @ fs - fs @ A0 @ fs
        removed = active0 & ~active
        viol = removed & (s > VIOLATION_TOL)
        n_viol = jnp.sum(viol)
        worst_s = jnp.max(jnp.where(viol, s, -jnp.inf))
        fs = jnp.where(fs < F_MIN, 0.0, fs)
        fs = fs / jnp.sum(fs)
        live = jnp.sum(fs > 0)
        new = dict(st)
        new["z"] = jnp.where(ok, jnp.where((fs > 0)[:, None], z, 0.0), st["z"])
        new["f"] = jnp.where(ok, fs, st["f"])
        live = jnp.where(ok, live, live_before)
        new["n_violations"] = st["n_violations"] + jnp.where(ok, n_viol, 0)
        new["max_violation_s"] = jnp.maximum(st["max_violation_s"], jnp.where(ok, worst_s, -jnp.inf))
        new["n_solve_failures"] = st["n_solve_failures"] + (~ok)
        new["n_accepted"] = st["n_accepted"] + ok
        first = ok & (st["coexist_round"] < 0) & (live >= 2)
        new["coexist_round"] = jnp.where(first, st["rounds"], st["coexist_round"])
        new["coexist_z"] = jnp.where(first, new["z"], st["coexist_z"])
        new["coexist_f"] = jnp.where(first, new["f"], st["coexist_f"])
        new["n_back_to_one"] = st["n_back_to_one"] + (ok & (live_before >= 2) & (live == 1))
        new["status"] = jnp.where(live > max_strains, OVERFLOW, st["status"])
        return new

    def finished(z, f):
        # no grid mutant around any living strain with s > S_TOL
        Y = z[:, None, :] + offsets[None, :, :]                 # (C, G, 2)
        inside = jnp.all((Y >= 0) & (Y <= x_max), axis=-1)
        s = W(Y, z, f) - f @ W(z, z, f)
        return ~jnp.any((f > 0)[:, None] & inside & (s > S_TOL))

    def batch(st):
        key, k1, k2, k3 = jax.random.split(st["key"], 4)
        z, f = st["z"], st["f"]
        stop_at = jnp.minimum(jnp.minimum(st["next_check"], st["next_record"]), max_rounds)
        left = stop_at - st["rounds"]
        parent = jax.random.categorical(k1, jnp.log(f), shape=(B,))
        y = z[parent] + sigma * jax.random.normal(k2, (B, 2), z.dtype)
        u = jax.random.uniform(k3, (B,), z.dtype)
        inside = jnp.all((y >= 0) & (y <= x_max), axis=-1)
        s = W(y, z, f) - f @ W(z, z, f)
        acc = inside & (u * alpha < s) & (jnp.arange(B) < left)
        hit = jnp.any(acc)
        i = jnp.argmax(acc)
        st = dict(st, key=key)
        st["rounds"] = st["rounds"] + jnp.where(hit, i + 1, jnp.minimum(B, left))
        st = jax.lax.cond(hit, lambda s_: invade(s_, y[i]), lambda s_: s_, st)
        if n_records:
            rec = st["rounds"] == st["next_record"]
            r = jnp.minimum(st["rec_n"], n_records - 1)
            st["rec_z"] = jnp.where(rec, st["rec_z"].at[r].set(st["z"]), st["rec_z"])
            st["rec_f"] = jnp.where(rec, st["rec_f"].at[r].set(st["f"]), st["rec_f"])
            st["rec_round"] = jnp.where(rec, st["rec_round"].at[r].set(st["rounds"]), st["rec_round"])
            st["rec_n"] = st["rec_n"] + rec
            st["next_record"] = jnp.where(rec, st["next_record"] + record_every, st["next_record"])
        return st

    def segment(st):
        # batches up to the next check (or the cap, or an overflow), then the check
        st = jax.lax.while_loop(
            lambda s_: (s_["rounds"] < jnp.minimum(s_["next_check"], max_rounds)) & (s_["status"] == RUNNING),
            batch, st)
        at_check = st["rounds"] == st["next_check"]
        done = at_check & (st["status"] == RUNNING) & finished(st["z"], st["f"])
        st["status"] = jnp.where(done, FINISHED, st["status"])
        st["status"] = jnp.where((st["status"] == RUNNING) & (st["rounds"] >= max_rounds), CAPPED, st["status"])
        st["next_check"] = jnp.where(at_check, st["next_check"] + check_every, st["next_check"])
        return st

    def run(key, start):
        dt = jnp.float64
        z = jnp.zeros((C, 2), dt).at[0].set(jnp.asarray(start, dt))
        f = jnp.zeros(C, dt).at[0].set(1.0)
        st = dict(key=key, z=z, f=f, rounds=jnp.int64(0), status=jnp.int64(RUNNING),
                  next_check=jnp.int64(check_every),
                  next_record=jnp.int64(record_every if n_records else big),
                  n_accepted=jnp.int64(0), n_violations=jnp.int64(0), n_back_to_one=jnp.int64(0),
                  max_violation_s=jnp.float64(-jnp.inf), n_solve_failures=jnp.int64(0),
                  coexist_round=jnp.int64(-1), coexist_z=jnp.zeros((C, 2), dt), coexist_f=jnp.zeros(C, dt))
        if n_records:
            st.update(rec_z=jnp.full((n_records, C, 2), jnp.nan, dt), rec_f=jnp.full((n_records, C), jnp.nan, dt),
                      rec_round=jnp.full(n_records, -1, jnp.int64), rec_n=jnp.int64(0))
        st = jax.lax.while_loop(lambda s_: s_["status"] == RUNNING, segment, st)
        st.pop("key"); st.pop("next_check"); st.pop("next_record")
        return st

    return run
