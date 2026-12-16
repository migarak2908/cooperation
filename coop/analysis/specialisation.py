"""How the runs of a results file end up.

Specialisation: with group shares f_i, d_i = x1_i - x2_i and t_i = x1_i + x2_i (counted groups only),
  individual = sum f_i |d_i| / sum f_i t_i    0: everyone invests equally in both goods, 1: in one only
  population = |sum f_i d_i| / sum f_i t_i    0: the goods are balanced overall (so is division of labour)
Both are NaN where nobody invests: there the split between goods is noise, not "balanced".

Outcomes: what the groups split into (outcome, for runs started at x*) and the (p, q) map's categories
(pq_outcome, for runs from any start).
"""

import numpy as np

LABEL_SHARE_MIN = 0.01               # a group counts if its (rounded) share is above this
NOBODY_INVESTS = 0.01                # share-weighted total below 1% of 2 * investment_scale


def x_star(r):
    """The balanced singular point at every (panel a, panel b, grid row, grid column); NaN where none."""
    P = r["params"]
    with np.errstate(divide="ignore", invalid="ignore"):
        if r["model"] == "exp":
            # x* = ln(b / beta) / (2 / beta - 1), for b > beta and beta < 2
            b, beta = P["b"], P["beta"]
            return np.where((b > beta) & (beta < 2), np.log(b / beta) / (2 / beta - 1), np.nan)
        return (P["b1"] - 1) / (4 * P["b2"] - 2)        # quadratic: x* = (b1' - 1) / (4 b2' - 2)


def investment_scale(r):
    """What "nobody invests" is measured against. Quadratic: x_max; exp with b and beta fixed per panel:
    that panel's x*; exp otherwise: the largest x*."""
    if r["model"] != "exp":
        return r["x_max"]
    if {"b", "beta"} <= set(r["panel_names"]):
        return x_star(r)
    return float(np.nanmax(x_star(r)))


def counted_groups(xs, fs, r):
    """Traits rounded to 3 decimals, shares to 2, and which groups count: share above LABEL_SHARE_MIN and
    no earlier counted group within merge_gap."""
    xs, fs = np.round(xs, 3), np.round(fs, 2)
    counted = fs > LABEL_SHARE_MIN
    K = xs.shape[-2]
    dist = np.linalg.norm(xs[..., :, None, :] - xs[..., None, :, :], axis=-1)
    earlier = np.tri(K, k=-1, dtype=bool)                                     # [j, i]: i < j
    counted &= ~np.any(counted[..., None, :] & earlier & (dist < r["merge_gap"]), axis=-1)
    return xs, fs, counted


def lopsidedness(xs, fs, r):
    """(individual, population), NaN where nobody invests (also catches runs sitting near x_min)."""
    xs, fs, counted = counted_groups(xs, fs, r)
    f = np.where(counted, fs, 0.0)
    d, t = xs[..., 0] - xs[..., 1], xs[..., 0] + xs[..., 1]
    total = np.sum(f * t, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        individual = np.sum(f * np.abs(d), axis=-1) / total
        population = np.abs(np.sum(f * d, axis=-1)) / total
        nobody = (total < 1e-9) | (total < NOBODY_INVESTS * 2 * investment_scale(r))
    return np.where(nobody, np.nan, individual), np.where(nobody, np.nan, population)


def individual(xs, fs, r):
    return lopsidedness(xs, fs, r)[0]


def population(xs, fs, r):
    return lopsidedness(xs, fs, r)[1]


# ---------- what the groups split into (for runs started at the balanced point x*) ----------
# From the counted groups' leans d = x1 - x2 and totals t = x1 + x2:
#   generalists          one group, balanced (|d| < BALANCED_TOL)
#   division of labour   two groups leaning to opposite goods (|d| >= BALANCED_TOL), equal totals
#                        (differing by less than EQUAL_TOTAL_TOL)
#   two levels of total  two groups, both balanced, totals not equal
#   both split           groups leaning to opposite goods and totals not all equal (any number of groups)
#   other                anything else
BALANCED_TOL = 0.02
EQUAL_TOTAL_TOL = 0.02
OUTCOMES = ["generalists", "division of labour", "two levels of total", "both split", "other"]


def outcome(xs, fs, r):
    """Index into OUTCOMES for every run."""
    xs, fs, counted = counted_groups(xs, fs, r)
    d, t = xs[..., 0] - xs[..., 1], xs[..., 0] + xs[..., 1]
    n = counted.sum(axis=-1)
    balanced = ~np.any(counted & (np.abs(d) >= BALANCED_TOL), axis=-1)
    opposite = np.any(counted & (d >= BALANCED_TOL), axis=-1) & np.any(counted & (d <= -BALANCED_TOL), axis=-1)
    spread = np.max(np.where(counted, t, -np.inf), axis=-1) - np.min(np.where(counted, t, np.inf), axis=-1)
    unequal = spread >= EQUAL_TOTAL_TOL
    return np.select([(n == 1) & balanced, (n == 2) & opposite & ~unequal, (n == 2) & balanced & unequal,
                      opposite & unequal], [0, 1, 2, 3], default=4)


# ---------- the (p, q) outcome map (runs from any start; needs the engine's first_branch) ----------
#   x* not reached                  the run never branched (split or saddle push) at x*, and doesn't end
#                                   as one group there: it went somewhere else first
#   generalists                     one group, balanced
#   division of labour              groups leaning to opposite goods, no balanced group
#   division of labour + generalist groups leaning to opposite goods and a balanced group
#   other                           anything else (one good, two levels of total, nobody invests, ...)
# "Balanced" and "leaning" use BALANCED_TOL, as outcome() does.
REACHED_TOL = 0.01                   # first branch (or a final lone group) within this of (x*, x*)
PQ_OUTCOMES = ["generalists", "division of labour", "division of labour + generalist", "other",
               "x* not reached"]


def pq_outcome(r):
    """Index into PQ_OUTCOMES for every run (start, panel a, panel b, grid row, grid column)."""
    if "first_branch" not in r:
        raise SystemExit("this results file has no first_branch (made before it was recorded): "
                         "delete it and run the sweep again")
    xs, fs, counted = counted_groups(r["xs"], r["fs"], r)
    d = xs[..., 0] - xs[..., 1]
    n = counted.sum(axis=-1)
    plus = np.any(counted & (d >= BALANCED_TOL), axis=-1)
    minus = np.any(counted & (d <= -BALANCED_TOL), axis=-1)
    balanced = np.any(counted & (np.abs(d) < BALANCED_TOL), axis=-1)

    xstar = x_star(r)[None]                                             # broadcast over starts
    with np.errstate(invalid="ignore"):
        branched_there = np.max(np.abs(r["first_branch"] - xstar[..., None]), axis=-1) < REACHED_TOL
        lone = np.where(counted, np.max(np.abs(xs - xstar[..., None, None]), axis=-1), np.inf).min(axis=-1)
    reached = branched_there | ((n == 1) & (lone < REACHED_TOL))

    return np.select([~reached, (n == 1) & balanced, plus & minus & ~balanced, plus & minus & balanced],
                     [4, 0, 1, 2], default=3)
