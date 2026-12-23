"""Run a payoff model (coop/sim/models.py) over a parameter sweep (coop/sim/sweeps.py) with the engine
(coop/sim/engine.py), and save the final state of every run to results_<tag>.npz (read it with
coop/analysis/results.py). If that file already exists it is loaded instead. See USAGE.md.

Settings come from, in increasing priority: the engine defaults (Settings in coop/sim/engine.py), the
model's, the sweep's, and the command line.

Usage:  python run_simulation.py --model quadratic --n 10               (quick test)
        python run_simulation.py --model quadratic --flat-benefit
        python run_simulation.py --model exp                            (sweep b_beta, the model's default)
        python run_simulation.py --model exp --sweep p_q --n 20
        python run_simulation.py --model exp --sweep p_q --values beta=0.3,0.5    (other panel values)
        python run_simulation.py --model quadratic --sweep p_q_quadratic --n 20
        python run_simulation.py --model quadratic --sweep p_q_near_one --start 0.11,0.05   (one start)
        python run_simulation.py --model quadratic --flat-benefit --sweep reached --n 41 --start-x-star 0.005
                                                                        (every run from its own x*)
        python run_simulation.py --model quadratic --no-settled-shares --no-share-speed --no-x64
                                                                        (the engine before settled shares)
        in Colab: %run run_simulation.py --model quadratic --n 10
"""

import argparse
import json
import os
import time
from dataclasses import asdict, replace

import jax
import numpy as np

from coop.sim import engine, models, sweeps
from coop.analysis import results

GRID_N = 100                         # grid size per axis
# the engine before settled_shares: files made then have none of these in their meta, and tags name these
# settings relative to it, so the old engine still gives the old file names
LEGACY = dict(settled_shares=False, share_speed=False, x64=False)


def settings_for(model, sweep, **changes):
    """Engine defaults, then the model's settings, the sweep's, and finally changes."""
    return replace(engine.Settings(**{**model.settings, **sweep.settings}), **changes)


def make_tag(model, sweep, s, n, base, x_star_offset=None):
    """Model (with its options), sweep (with any panel values changed from the command line), grid size,
    x_max, every setting changed from the command line (share_speed and x64 when on), and "settled" for runs
    with settled_shares, so no new file has an old file's name."""
    def short(k, v):
        if k == "start" and x_star_offset is not None:  # e.g. start-xstar+0.005
            return f"start-xstar+{x_star_offset:g}"
        if k == "start":                                # e.g. start-0.11-0.05
            return "start-" + "-".join(f"{x:g}" for xs in v for x in xs)
        return k if v is True else f"{k}{v:g}" if isinstance(v, float) else f"{k}-{v}"
    base = replace(base, **LEGACY)
    changed = [short(k, v) for k, v in asdict(s).items() if k not in ("x_max", "settled_shares") and v != getattr(base, k)]
    return "_".join([model.tag, sweep.name] + sweeps.changed_values(sweep) + [f"n{n}", f"xmax{s.x_max:g}"] + changed
                    + (["settled"] if s.settled_shares else []))


def start_at_x_star(model, s, offset):
    """Record hook for engine.simulate: before the first chunk every run moves to (x* + offset, x* + offset)
    with its own x* = (b1' - 1) / (4 b2' - 2) (quadratic), kept inside [x_min, x_max]."""
    started = []

    def record(runs):
        if not started:
            b1, b2 = (runs.params[:, model.params.index(k)] for k in ("b1", "b2"))
            runs.xs[:] = np.clip((b1 - 1) / (4 * b2 - 2) + offset, s.x_min, s.x_max)[:, None, None]
            started.append(True)
    return record


def load_or_simulate(model, sweep, s, n, tag, x_star_offset=None):
    """The results file's arrays if it exists (with the same settings), else simulate and save them."""
    name = results.filename(tag)
    starts = s.starts if x_star_offset is None else [[f"x*+{x_star_offset:g}"] * 2]
    meta = dict(tag=tag, model=model.name, model_options=model.options, labels=model.labels,
                **sweeps.describe(sweep, n), n=n, starts=starts, x_max=s.x_max, x_min=s.x_min,
                merge_gap=s.merge_gap, max_steps=s.max_steps, settings={k: str(v) for k, v in asdict(s).items()})
    if os.path.exists(name):
        old = results.read_meta(name)
        old.pop("seconds", None)
        # options and settings that no longer exist (files made before they were removed) are left out
        for key in ["model_options", "settings"]:
            old[key] = {k: v for k, v in old[key].items() if k in meta[key]}
        # settings added since the file was made were at their defaults then: settled_shares, share_speed
        # and x64 off (LEGACY), the others as today
        defaults = {k: str(v) for k, v in {**asdict(engine.Settings()), **LEGACY}.items()}
        old["settings"] = {**{k: defaults[k] for k in meta["settings"] if k not in old["settings"] and k in defaults},
                           **old["settings"]}
        if old != json.loads(json.dumps(meta)):
            raise SystemExit(f"{name} exists but was made with different settings (e.g. edited sweep values): "
                             f"delete or rename it to re-run")
        print(f"{name} already exists: loading it instead of simulating (delete it to re-run)")
        with np.load(name) as f:
            return {k: f[k] for k in f.files if k != "meta"}
    print(f"simulating {np.prod(sweeps.layout(sweep, n, len(s.starts))[0])} runs ({tag}) ...")
    t = time.time()
    record = None if x_star_offset is None else start_at_x_star(model, s, x_star_offset)
    arrays = engine.simulate(model, sweep, s, n, record)
    meta["seconds"] = time.time() - t
    print(f"simulation took {meta['seconds']:.0f}s")
    results.save(name, arrays, meta)
    return arrays


def print_summary(arrays, sweep, s):
    status, steps = arrays["status"], arrays["steps"]
    print(f"\nruns finished: {int((status == 1).sum())} of {status.size}; "
          f"stopped at max_steps = {s.max_steps}: {int((status == 2).sum())}")
    print(f"steps used: median {int(np.median(steps))}, 90% {int(np.percentile(steps, 90))}, "
          f"99% {int(np.percentile(steps, 99))}, max {int(steps.max())}")
    print("runs that needed more slots: " + ", ".join(f"K={K}: {int((arrays['max_k'] >= K).sum())}" for K in s.k_levels)
          + f"; wanted more than {s.k_levels[-1]}: {int(arrays['overflow'].sum())}")
    print(f"runs pushed off a saddle at least once: {int((arrays['pushes'] > 0).sum())}")
    if s.settled_shares and "died_splits" in arrays:
        print(f"settled shares: split groups that died out before moving cascade_dist away "
              f"{int(arrays['died_splits'].sum())} (in {int((arrays['died_splits'] > 0).sum())} runs); unstable "
              f"shares found {int(arrays['unstable'].sum())} times; solves that did not settle "
              f"{int(arrays['unsettled'].sum())}")
    (a, a_values), (b, b_values) = sweep.panels
    for i, va in enumerate(a_values):
        for j, vb in enumerate(b_values):
            capped, pushed = status[:, i, j] == 2, arrays["pushes"][:, i, j] > 0
            if capped.any() or pushed.any():
                print(f"  {a} = {va:g}, {b} = {vb:g}: {int(capped.sum())} runs not converged, "
                      f"{int(pushed.sum())} pushed off a saddle")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(models.MODELS), default="quadratic")
    parser.add_argument("--sweep", choices=list(sweeps.SWEEPS), help="default: the model's own")
    parser.add_argument("--n", type=int, default=GRID_N, help="grid size per axis")
    parser.add_argument("--values", action="append", default=[], metavar="NAME=V1,V2,...",
                        help="panel values to use instead of the sweep's, e.g. --values b2=0.6,0.8 (repeatable)")
    model_options = parser.add_argument_group("model options")
    for name, text in models.OPTIONS.items():
        model_options.add_argument("--" + name.replace("_", "-"), action="store_true", help=text)
    engine_options = parser.add_argument_group("settings (default: the model's / sweep's)")
    for name in ["x_max", "x_min", "max_dt", "max_steps", "tol"]:
        engine_options.add_argument("--" + name.replace("_", "-"), type=int if name == "max_steps" else float)
    engine_options.add_argument("--x64", action="store_true", default=None, help="64-bit floats (default)")
    engine_options.add_argument("--no-x64", dest="x64", action="store_false", default=None, help="32-bit floats")
    engine_options.add_argument("--share-speed", action="store_true", default=None,
                                help="groups move at speed share x gradient (default)")
    engine_options.add_argument("--no-share-speed", dest="share_speed", action="store_false", default=None,
                                help="groups move at speed gradient")
    engine_options.add_argument("--no-settled-shares", dest="settled_shares", action="store_false", default=None,
                                help="shares and strategies change together each step (the old engine, with "
                                     "--no-share-speed --no-x64)")
    engine_options.add_argument("--start", action="append", metavar="X1,X2",
                                help="start every grid point here instead of the four corners (repeatable)")
    engine_options.add_argument("--start-x-star", type=float, metavar="D",
                                help="quadratic: start every grid point at its own (x* + D, x* + D), "
                                     "x* = (b1' - 1) / (4 b2' - 2)")
    return vars(parser.parse_args())


def main():
    args = parse_args()
    if args["start"]:
        args["start"] = tuple(tuple(float(v) for v in item.split(",")) for item in args["start"])
    x_star_offset = args.pop("start_x_star")
    if x_star_offset is not None:
        if args["model"] != "quadratic" or args["start"]:
            raise SystemExit("--start-x-star is for the quadratic model, and not with --start")
        args["start"] = ((0.0, 0.0),)                  # one start per grid point, moved to its x* when the runs begin

    # 1. the model, the sweep and the settings
    model = models.make_model(args["model"], **{k: True for k in models.OPTIONS if args[k]})
    sweep = sweeps.SWEEPS[args["sweep"] or model.default_sweep]
    values = {name: [float(v) for v in vs.split(",")] for name, vs in (item.split("=") for item in args["values"])}
    sweep = sweeps.with_values(sweep, values)
    if sweep.params != set(model.params):
        raise SystemExit(f"sweep {sweep.name!r} varies {sorted(sweep.params)}, but model {model.name!r} has "
                         f"{sorted(model.params)}; sweeps for it: "
                         + ", ".join(k for k, v in sweeps.SWEEPS.items() if v.params == set(model.params)))
    base = settings_for(model, sweep)
    s = settings_for(model, sweep, **{k: v for k, v in args.items() if k in asdict(base) and v is not None})
    if s.settled_shares and not s.x64:
        raise SystemExit("settled shares need 64-bit floats: drop --no-x64, or add --no-settled-shares")
    jax.config.update("jax_enable_x64", s.x64)
    tag = make_tag(model, sweep, s, args["n"], base, x_star_offset)

    # 2. checks
    print("running on:", jax.devices())
    print("payoff checks:"); models.check_payoff(model)

    # 3. simulate (or load), and summarise
    arrays = load_or_simulate(model, sweep, s, args["n"], tag, x_star_offset)
    print_summary(arrays, sweep, s)


if __name__ == "__main__":
    main()
