"""What theory expects of an individual-based run, from its parameters: the regime of the total (u) and
the allocation (v) at the balanced singular point (x*, x*), and the outcome table's prediction. Needs
numpy only.

x* = (b1' - 1)/(4 b2' - 2) in each good. Total: b2' > 1 evolutionarily stable, 1/2 < b2' < 1 branching,
b2' < 1/2 not convergence stable. Allocation: convergence stable iff q > p, evolutionarily stable iff
q > (p + 1)/2. Curvatures are measured on the quadratic payoff with the flat benefit (as the simulation
uses).
"""

import numpy as np

NEAR = 0.2          # B2: curvatures within this fraction of each other count as almost equal
BALANCED_TOL = 1e-9  # a start with |x1 - x2| below this is balanced


def _M(r, a, b):
    return ((a**r + b**r) / 2) ** (1 / r)


def _payoff(y, x, b1, b2, p, q):
    m = min(_M(p, x[0] + y[0], x[1] + y[1]), b1 / (2 * b2))
    c = _M(q, y[0], y[1])
    return b1 * m - b2 * m * m - c + c * c


def curvatures(b1, b2, p, q, h=1e-4):
    """At (x*, x*), for e = u and v: (mutant curvature e'H_yy e: ES if < 0, plus e'H_yx e: CS if < 0)."""
    s = (b1 - 1) / (4 * b2 - 2)
    X = np.array([s, s])
    out = {}
    for name, e in (("u", np.array([1, 1]) / np.sqrt(2)), ("v", np.array([1, -1]) / np.sqrt(2))):
        f = lambda a, c: _payoff(X + a * e, X + c * e, b1, b2, p, q)
        yy = (f(h, 0) - 2 * f(0, 0) + f(-h, 0)) / h**2
        yx = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
        out[name] = (yy, yy + yx)
    return out


def expectation(b1, b2, p, q, start, start_sd=0.0, x_max=0.5):
    """dict: x_star, total, allocation, expected, how ("predict" or "simulate"), curv (or None)."""
    b1, b2, p, q = float(b1), float(b2), float(p), float(q)
    x1, x2 = (float(v) for v in start)
    balanced = abs(x1 - x2) < BALANCED_TOL
    start_word = "balanced start" if balanced else "off-balance start"
    mid = (p + 1) / 2
    out = dict(x_star=None, total="", allocation="", expected="", how="", curv=None)

    if b2 == 0.5:
        out.update(total="b2' = 1/2: no singular point", expected="table does not apply", how="simulate")
        return out
    s = (b1 - 1) / (4 * b2 - 2)
    out["x_star"] = s
    if not 0 < s < x_max:
        out.update(total=f"x* = {s:.3g} outside (0, {x_max:g})", expected="table does not apply", how="simulate")
        return out
    curv = curvatures(b1, b2, p, q)
    out["curv"] = curv

    if np.isclose(q, p) or np.isclose(q, mid):
        alloc = "on an allocation boundary (q = p or q = (p+1)/2)"
    else:
        alloc = (("convergence stable" if q > p else "not convergence stable") + ", "
                 + ("evolutionarily stable" if q > mid else "not evolutionarily stable"))
    out["allocation"] = f"allocation: {alloc}"

    if np.isclose(b2, 1):
        out.update(total="total: b2' = 1, on the ES/branching boundary", expected="boundary case", how="simulate")
        return out

    if b2 > 1:
        out["total"] = "total: evolutionarily stable (b2' > 1)"
        if q > p and q > mid:
            out.update(expected="generalists at (x*, x*)", how="predict")
        elif p < q < mid:
            out.update(expected="division of labour", how="predict")
        elif q < p and p < 1:
            out.update(expected="division of labour (types coexist)",
                       how="predict" if balanced else "simulate (off-balance start)")
        elif q < p and p > 1 and q < mid:
            out.update(expected="one good", how="predict")
        elif mid < q < p:
            out.update(expected="stays at (x*, x*)" if balanced else "one good",
                       how=f"simulate ({start_word})")
    elif b2 > 0.5:
        out["total"] = "total: branching (1/2 < b2' < 1)"
        if q > p and q > mid:
            out.update(expected="two levels of total (zero and maximal)", how="predict")
        elif p < q < mid:
            cu, cv = curv["u"][0], curv["v"][0]
            which = "total splits: two levels of total" if cu > cv else "allocation splits: division of labour"
            near = abs(cu - cv) < NEAR * max(cu, cv)
            if near:
                which = "either direction may split"
            out.update(expected=f"{which} (curvature u {cu:.3g} vs v {cv:.3g})",
                       how="simulate (curvatures almost equal)" if near else "predict")
        elif q < p:
            out.update(expected=f"depends on start ({start_word})", how="simulate")
    else:
        out["total"] = "total: not convergence stable (b2' < 1/2)"
        mean = (x1 + x2) / 2
        side = ("zero or maximal investment (start at x*)" if np.isclose(mean, s) else
                "zero investment (start below x*)" if mean < s else "maximal investment (start above x*)")
        spread = "; with spread, possibly two levels of total" if start_sd > 0 else ""
        out.update(expected=side + spread,
                   how="simulate")
    if not out["expected"]:
        out.update(expected="on a boundary of the table", how="simulate")
    return out


def rule(d):
    """The copying rule of a run_individual_sim.py file, with its K or alpha."""
    if "rule" not in d:                                                # older files
        return f"K {float(d['K']) if 'K' in d else float(d.get('selection', 1.0)):g}"
    if str(d["rule"]) == "fermi":
        return f"fermi, K {float(d['K']):g}"
    return f"{d['rule']}, alpha {float(d['alpha']):.3g}"


def caption(d, name=None, replicate=None):
    """Caption lines for a loaded run_individual_sim.py file d, and its expectation."""
    get = lambda k, default: float(d[k]) if k in d else default      # older files lack some settings
    start, sd = d["start"], get("start_sd", 0.0)
    e = expectation(d["b1"], d["b2"], d["p"], d["q"], start, sd, float(d["x_max"]))
    head = (f"b1' = {float(d['b1']):.3g}, b2' = {float(d['b2']):.3g}, p = {float(d['p']):g}, q = {float(d['q']):g}"
            + (f", x* = {e['x_star']:.3g}" if e["x_star"] is not None else ""))
    run = (f"start ({float(start[0]):g}, {float(start[1]):g})"
           + (f" sd {sd:g}" if sd > 0 else "")
           + f", mutation {float(d['mutation_prob']):g} x sd {float(d['mutation_std']):g}"
           + (f", rho {get('rho', 0.0):g}" if get("rho", 0.0) else "")
           + f", {rule(d)}, N {int(d['pop_size'])}")
    if name or replicate is not None:
        head = " ".join(filter(None, [name, f"[replicate {replicate}]" if replicate is not None else None])) + ": " + head
    lines = [head, run, "; ".join(filter(None, [e["total"], e["allocation"]])),
             f"expected: {e['expected']}  [{e['how']}]"]
    return lines, e
