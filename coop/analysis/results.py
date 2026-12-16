"""Results files from run_simulation.py: the final state of every run plus everything needed to read it,
so the analysis needs nothing from the simulation code (and no jax). Arrays are laid out (start, panel a,
panel b, grid row, grid column, ...); the rest is a JSON string under "meta".
"""

import json
import warnings

import numpy as np


def filename(tag):
    return f"results_{tag}.npz"


def save(name, arrays, meta):
    np.savez(name, **arrays, meta=json.dumps(meta))
    print(f"saved {name}")


def read_meta(name):
    with np.load(name) as f:
        return json.loads(str(f["meta"]))


def load(name):
    """A results file as a dict r: its arrays, its meta fields, and
    params: {parameter: value at each (panel a, panel b, grid row, grid column)}."""
    with np.load(name) as f:
        r = {k: f[k] for k in f.files if k != "meta"}
        r.update(json.loads(str(f["meta"])))
    r["grid_axes"] = [np.array(axis) for axis in r["grid_axes"]]
    (a, b), (y, x) = r["panel_names"], r["grid_names"]
    A, B, Y, X = np.meshgrid(*r["panel_values"], *r["grid_axes"], indexing="ij")
    r["params"] = {a: A, b: B, y: Y, x: X}
    print(f"loaded {name} ({r['model']} model, {r['sweep']} sweep)")
    not_converged = int((r["status"] == 2).sum())
    if not_converged:
        print(f"  note: {not_converged} of {r['status'].size} runs stopped at {r['max_steps']} steps "
              f"without converging")
    return r


def panel_index(r, **values):
    """(i, j) of the panel with these panel-parameter values, e.g. panel_index(r, p=1, q=1); None if absent."""
    (a, b), (a_values, b_values) = r["panel_names"], r["panel_values"]
    if set(values) != {a, b} or values[a] not in a_values or values[b] not in b_values:
        return None
    return a_values.index(values[a]), b_values.index(values[b])


def choose_panel(r, panel):
    """(i, j) of the panel named by a --panel string like "b2=1.5" or "b1=1.522,b2=1.5"; a panel parameter
    with a single value may be left out."""
    wanted = {k: float(v) for k, v in (item.split("=") for item in panel.split(",") if item)}
    names, values = r["panel_names"], r["panel_values"]
    for name, vs in zip(names, values):
        if name not in wanted and len(vs) == 1:
            wanted[name] = vs[0]
    options = "; ".join(f"{n} = {', '.join(f'{v:g}' for v in vs)}" for n, vs in zip(names, values))
    if set(wanted) != set(names):
        raise SystemExit(f"--panel: choose one panel, e.g. --panel {names[1]}={values[1][0]:g} ({options})")
    ij = panel_index(r, **wanted)
    if ij is None:
        raise SystemExit(f"--panel: no panel with {', '.join(f'{k} = {v:g}' for k, v in wanted.items())} ({options})")
    return ij


def keep_starts(r, indices):
    """r with only the runs from these starts (indices into r["starts"]); every array's first axis is the
    start. Adds "_starts-0-3" to the tag, so to every figure name."""
    n = len(r["starts"])
    if not indices or any(not 0 <= s < n for s in indices):
        raise SystemExit(f"--starts: indices 0 to {n - 1}, one per start: "
                         + ", ".join(f"{s} = ({a:g}, {b:g})" for s, (a, b) in enumerate(r["starts"])))
    for k, v in r.items():
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == n and k != "grid_axes":
            r[k] = v[indices]
    r["starts"] = [r["starts"][s] for s in indices]
    r["tag"] += "_starts-" + "-".join(str(s) for s in indices)
    print("using starts " + ", ".join(f"{s} = ({a:g}, {b:g})" for s, (a, b) in zip(indices, r["starts"])))
    return r


def average_over_starts(values):
    """Mean over the starts (first axis); NaN only where every start is NaN (e.g. nobody invests)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                 # "Mean of empty slice"
        return np.nanmean(values, axis=0)
