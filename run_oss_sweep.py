"""Run the OSS (coop/sim/oss_id.py) over a parameter sweep (coop/sim/sweeps.py), like run_simulation.py does
with the engine: every panel and grid point, R replicates each, all from one start.

Runs go in batches; each finished batch is saved as its own file in the output folder and skipped on a
rerun, so a disconnected session continues where it stopped. When every batch is done they are combined
into DIR/oss.npz, arrays laid out (panel a, panel b, grid row, grid column, replicate), with the sweep
described as in the engine's results files. Plot it with paper/oss_outcomes.py. Run i (in that order) has
random key fold_in(seed, i), so results don't depend on the batch size.

Usage:  python run_oss_sweep.py --flat-benefit --sweep p_q_near_one --out DIR          (start from the sweep)
        python run_oss_sweep.py --flat-benefit --sweep p_q_near_one --n 10 --replicates 1 --out DIR   (test)
        python run_oss_sweep.py --sweep p_q_quadratic --values b2=1.5 --start 0.11,0.05 --out DIR
"""

import argparse
import json
import os
import time
from dataclasses import asdict

import jax

jax.config.update("jax_enable_x64", True)            # before any array is made
import numpy as np

from coop.sim import models, oss_id, sweeps

SAVED = ["label", "reason", "invasions", "t", "attempts", "overshoots", "coexistence", "most_strains",
         "n_groups", "group_share", "group_mean", "z", "f"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (one file per batch, then oss.npz)")
    ap.add_argument("--model", choices=list(models.MODELS), default="quadratic")
    ap.add_argument("--sweep", choices=list(sweeps.SWEEPS), help="default: the model's own")
    ap.add_argument("--n", type=int, default=100, help="grid size per axis")
    ap.add_argument("--values", action="append", default=[], metavar="NAME=V1,V2,...",
                    help="panel values to use instead of the sweep's, e.g. --values b2=1.2,1.5 (repeatable)")
    for name, text in models.OPTIONS.items():
        ap.add_argument("--" + name.replace("_", "-"), action="store_true", help=text)
    ap.add_argument("--start", metavar="X1,X2", help="where every run starts (default: the sweep's one start)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2000, help="runs advanced together (lower it if memory runs out)")
    ap.add_argument("--mutation-std", type=float, default=oss_id.Settings.sigma)
    ap.add_argument("--K", type=float, default=oss_id.Settings.K, help="strength of selection in the Fermi rule")
    ap.add_argument("--seed", type=int, default=0)
    return vars(ap.parse_args())


def check_settings(out, run_settings):
    """Batches saved earlier in out must come from the same settings."""
    path = os.path.join(out, "settings.json")
    if os.path.exists(path):
        with open(path) as fh:
            saved = json.load(fh)
        if saved != run_settings:
            raise SystemExit(f"{out} holds batches made with {saved}; use those settings or another --out")
    else:
        with open(path, "w") as fh:
            json.dump(run_settings, fh)


def main():
    args = parse_args()
    model = models.make_model(args["model"], **{k: True for k in models.OPTIONS if args[k]})
    values = {name: [float(v) for v in vs.split(",")] for name, vs in (item.split("=") for item in args["values"])}
    sweep = sweeps.with_values(sweeps.SWEEPS[args["sweep"] or model.default_sweep], values)
    if sweep.params != set(model.params):
        raise SystemExit(f"sweep {sweep.name!r} varies {sorted(sweep.params)}, but model {model.name!r} has "
                         f"{sorted(model.params)}")
    if args["start"]:
        start = tuple(float(v) for v in args["start"].split(","))
    elif len(sweep.settings.get("start", ())) == 1:
        start = sweep.settings["start"][0]
    else:
        raise SystemExit(f"sweep {sweep.name!r} has no single start: give --start X1,X2")

    s = oss_id.Settings(sigma=args["mutation_std"], z_max=model.settings["x_max"], K=args["K"])
    n, R, out = args["n"], args["replicates"], args["out"]
    os.makedirs(out, exist_ok=True)
    check_settings(out, dict(algorithm="oss_id", model=model.tag, **sweeps.describe(sweep, n), start=list(start), replicates=R,
                             batch=args["batch"], mutation_std=s.sigma, K=s.K, seed=args["seed"]))

    shape, _, prm = sweeps.layout(sweep, n, 1)
    shape = shape[1:] + (R,)                                       # (panel a, panel b, row, column, replicate)
    prm = {k: np.repeat(v, R) for k, v in prm.items()}
    total = len(next(iter(prm.values())))
    n_batches = -(-total // args["batch"])
    print("running on:", jax.devices())
    print(f"{model.tag}, sweep {sweep.name} {dict(sweep.panels)}, {n} x {n} grid, start {start}, {R} replicates: "
          f"{total} runs in {n_batches} batches of {args['batch']}")

    batch_file = lambda b: os.path.join(out, f"batch_{b:03d}.npz")
    t0, done_now = time.time(), 0
    for b in range(n_batches):
        if os.path.exists(batch_file(b)):
            continue
        idx = np.arange(b * args["batch"], min((b + 1) * args["batch"], total))
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(args["seed"]), i))(idx)
        res = oss_id.simulate(model.payoff, {k: v[idx] for k, v in prm.items()}, np.tile(start, (len(idx), 1)), keys, s)
        part = batch_file(b).removesuffix(".npz") + ".part.npz"
        np.savez(part, **{k: res[k] for k in SAVED})
        os.replace(part, batch_file(b))
        done_now += 1
        left = sum(not os.path.exists(batch_file(k)) for k in range(n_batches))
        per = (time.time() - t0) / done_now
        print(f"batch {b + 1}/{n_batches} done ({len(idx)} runs, capped {int((res['reason'] == 'capped').sum())}); "
              f"{per / 60:.1f} min per batch, about {left * per / 60:.0f} min left", flush=True)

    parts = [np.load(batch_file(b)) for b in range(n_batches)]
    arrays = {k: np.concatenate([d[k] for d in parts]).reshape(shape + parts[0][k].shape[1:]) for k in SAVED}
    path = os.path.join(out, "oss.npz")
    np.savez(path, **arrays, describe=json.dumps(sweeps.describe(sweep, n)), model=model.tag, start=np.array(start),
             seed=args["seed"], caption=oss_id.describe(s), **asdict(s))
    print(f"{time.time() - t0:.0f} s this session; saved {path}")
    print("labels: " + ", ".join(f"{k} {int((arrays['label'] == k).sum())}" for k in np.unique(arrays["label"])))
    print("stop reasons: " + ", ".join(f"{k} {int((arrays['reason'] == k).sum())}" for k in np.unique(arrays["reason"])))


if __name__ == "__main__":
    main()
