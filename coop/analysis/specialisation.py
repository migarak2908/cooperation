# How specialised individuals and the population are at the end of each run of a results file.
# With group shares f_i, d_i = x1_i - x2_i and t_i = x1_i + x2_i (counted groups only):
#   individual = sum f_i |d_i| / sum f_i t_i    0: everyone invests equally in both goods, 1: in one only
#   population = |sum f_i d_i| / sum f_i t_i    0: the goods are balanced overall (so is division of labour)
# Both are NaN where nobody invests: there the split between goods is noise, not "balanced".

import numpy as np

LABEL_SHARE_MIN = 0.01               # a group counts if its (rounded) share is above this
NOBODY_INVESTS = 0.01                # share-weighted total below 1% of 2 * investment_scale


def x_star(r):
    # the one-good singular point at every (panel a, panel b, grid row, grid column); NaN where none
    P = r["params"]
    with np.errstate(divide="ignore", invalid="ignore"):
        if r["model"] == "exp":
            # x* = ln(b / beta) / (2 / beta - 1), for b > beta and beta < 2
            b, beta = P["b"], P["beta"]
            return np.where((b > beta) & (beta < 2), np.log(b / beta) / (2 / beta - 1), np.nan)
        return (P["b1"] - 1) / (4 * P["b2"] - 2)        # quadratic: x* = (b1' - 1) / (4 b2' - 2)


def investment_scale(r):
    # what "nobody invests" is measured against:
    #   quadratic: x_max;  exp, b and beta fixed per panel: that panel's x*;  exp otherwise: the largest x*
    if r["model"] != "exp":
        return r["x_max"]
    if {"b", "beta"} <= set(r["panel_names"]):
        return x_star(r)
    return float(np.nanmax(x_star(r)))


def counted_groups(xs, fs, r):
    # traits rounded to 3 decimals, shares to 2; a group counts if its share is above LABEL_SHARE_MIN and
    # no earlier counted group is within merge_gap of it
    xs, fs = np.round(xs, 3), np.round(fs, 2)
    counted = fs > LABEL_SHARE_MIN
    K = xs.shape[-2]
    dist = np.linalg.norm(xs[..., :, None, :] - xs[..., None, :, :], axis=-1)
    earlier = np.tri(K, k=-1, dtype=bool)                                     # [j, i]: i < j
    counted &= ~np.any(counted[..., None, :] & earlier & (dist < r["merge_gap"]), axis=-1)
    return xs, fs, counted


def lopsidedness(xs, fs, r):
    # (individual, population), NaN where nobody invests (also catches runs sitting near x_min)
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
