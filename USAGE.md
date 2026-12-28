# What to run

There are two simulations, each saving a `.npz` file that the analysis scripts read:

1. **`run_simulation.py`**: the adaptive dynamics (groups following the selection gradient, splitting
   where selection is disruptive) for a payoff model over a parameter sweep. Saves `results_<tag>.npz`.
2. **`run_individual_sim.py`**: an individual-based simulation of one parameter point, one update at a
   time in Numba on the CPU. Saves the population (in full, or as summaries).

The analysis needs no JAX, so a file made on Colab can be analysed locally.

## Setup

Locally: `pip install jax diffrax numba numpy scipy matplotlib`, then run from the repo folder. Diffrax solves the
replicator equation for the engine's group shares; on Colab add `!pip install diffrax` before the first run.

On Colab: Runtime → Change runtime type → T4 GPU, then

```
!git clone https://github.com/migarak2908/cooperation.git
%cd cooperation
!pip install -q diffrax
%run run_simulation.py --model quadratic --n 10
```

The first line printed should list a `CudaDevice`; if it shows `CpuDevice`, run
`!pip install -U "jax[cuda12]"`, restart the runtime and run again. Figures are saved as files, not
shown in the notebook.

## run_simulation.py

```
python run_simulation.py --model MODEL [--sweep SWEEP] [--n N] [--values NAME=V1,V2,...] [model options] [settings]
```

### Models and sweeps

| Model | Payoff | Parameters | Default sweep | Model defaults |
|---|---|---|---|---|
| `quadratic` | `b1' Mp - b2' Mp^2 - Mq + Mq^2` | p, q, b1, b2 | `b1_b2` | `x_max = 0.5`, starts at 0.5% and 99.5% of `x_max` |
| `exp` | `b (1 - exp(-Mp / beta)) - (1 - exp(-Mq))` | p, q, b, beta | `b_beta` | `x_max = 10`, starts at 0.01 and 4, `max_dt = 1` |

`Mp = M_p(x1 + y1, x2 + y2)` (the pair's totals per good), `Mq = M_q(y1, y2)` (own investments),
with the power mean `M_r(a, b) = ((a^r + b^r) / 2)^(1/r)`.

| Sweep | For model | Panels | Grid | Sweep defaults |
|---|---|---|---|---|
| `b1_b2` | quadratic | p, q ∈ {0.8, 1, 1.25} | b1' and b2' from 0 to 4 | |
| `b_beta` | exp | p, q ∈ {0.8, 1, 1.25} | b' from 0 to 6, beta' from 0.017 to 1.7 | |
| `p_q` | exp | b' = 2, beta' ∈ {0.5, 0.75, 0.9} | p and q from 0.3 to 1.5 | `x_min = 1e-3` |
| `p_q_quadratic` | quadratic | b1' = 2, b2' ∈ {1.2, 1.5, 2} | p and q from 0.3 to 1.5 | `x_min = 1e-3` |
| `p_q_near_one` | quadratic | b1' = 1.522, b2' = 1.5 | p and q from 0.8 to 1.2 | `x_min = 1e-3`, one start (0.11, 0.05), `tol = 1e-5`: the paper's run (which was `--n 41`) (use with `--flat-benefit`) |
| `reached` | quadratic | p = 0.9, b1' = 1.35 | q from 0.9 to 1, b2' from 0.7 to 1.5 (around q = (p+1)/2 and b2' = 1) | `x_min = 1e-3`; run with `--start-x-star` |

The grid is `--n` × `--n` (default 100; use `--n 10` for a quick test). `--values NAME=V1,V2,...`
replaces a sweep's panel values (repeat it for the other panel parameter), e.g.
`--sweep p_q_quadratic --values b2=0.7`. Grid ranges are changed in `coop/sim/sweeps.py`.

Unless the sweep sets its own start (`p_q_near_one`), each grid point is run from four starts, the corners `(lo, lo)`, `(lo, hi)`, `(hi, lo)`, `(hi, hi)`.
`--start X1,X2` (repeatable) replaces them with the given start(s). `--start-x-star D` (quadratic)
starts every grid point once, at its own balanced point (x* + D, x* + D), x* = (b1' − 1)/(4 b2' − 2).

### Options

| Flag | Effect |
|---|---|
| `--flat-benefit` | quadratic: the benefit stays at its maximum past its peak `Mp = b1'/(2 b2')` instead of falling |
| `--flat-cost` | quadratic: the cost stays at its maximum past `Mq = 1/2`; no effect while `x_max <= 0.5` |
| `--start-x-star D` | quadratic: every grid point starts once, at its own (x* + D, x* + D) |
| `--no-settled-shares` | shares and strategies change together in each step, instead of the shares being at their replicator equilibrium every step |
| `--no-share-speed` | each group moves at its gradient instead of its share × its gradient |
| `--no-x64` | 32-bit floats (needs `--no-settled-shares`) |
| `--x-max`, `--x-min`, `--max-dt`, `--max-steps`, `--tol` | engine settings for this run |

By default the engine follows the standard assumptions of adaptive dynamics after branching (mutations
rare): every step the groups' shares are solved for the current strategies (`coop/sim/replicator.py`;
a group that is dying out is removed by running the replicator equation until it settles), then each
group moves at its share × its gradient, in 64-bit. Unstable share equilibria are checked for after each
chunk and settled away from. The summary prints how often that happened, solves that did not settle, and
splits where one new group died out before moving `cascade_dist` away (the engine won't split there again).
The engine before this is `--no-settled-shares --no-share-speed --no-x64`; it gives exactly the old
results and file names. (`--share-speed` and `--x64` are still accepted, and are now the defaults.)

Everything else (time step, chunk size, batch sizes, split and merge distances, …) is in `Settings` in
`coop/sim/engine.py`. Priority, lowest first: `Settings` defaults → the model's → the sweep's → the
command line.

### Output

It prints payoff checks for the model and a summary (runs finished and capped at `max_steps`, steps
used, runs that needed more group slots or were pushed off a saddle), and saves `results_<tag>.npz`:
the final traits `xs` and shares `fs` of every run, laid out (start, panel a, panel b, grid row, grid
column, group, good), plus everything needed to read them. The tag names the model and its options,
the sweep, changed panel values, `n`, `x_max`, every setting changed on the command line (with
`share_speed` and `x64` named when on), and ends in `settled` for runs with settled shares, e.g.
`results_quadratic_flat_p_q_near_one_n100_xmax0.5_share_speed_x64_settled.npz` (the default) or
`results_quadratic_flat_p_q_near_one_n100_xmax0.5_share_speed.npz` (an old run). If the file already
exists it is loaded instead of re-run (delete it to re-run); if it was made with different settings the
run stops. Files made before settled shares were made with `settled_shares` and `share_speed` off unless
their settings say otherwise.

Read it with `coop.analysis.results.load(name)`, and measure how specialised the runs end up with
`coop.analysis.specialisation.individual` / `population` (as `paper/pq_specialisation.py` does).

## run_individual_sim.py

A population of `POP_SIZE` individuals, each with two traits (its investment in each good), updated
one at a time in Numba. One update: a focal individual i, picked uniformly at random, gets payoff P_i
from one interaction with a random partner (never itself); another random individual j gets P_j from its
own random partner; i takes j's whole strategy with a probability set by gap = P_j − P_i and the rule
(`--rule`):

| Rule | Copy probability | Strength |
|---|---|---|
| `fermi` (default) | 1 / (1 + exp(−K gap)) | K (`--K`, default 5) |
| `doebeli` | max(0, gap) / α, Doebeli, Hauert & Killingback (2004) | 1 / α |
| `linear` | (1 + gap / α) / 2, the local update of Traulsen, Claussen & Hauert (2005) | 1 / α |

α is the largest minus the smallest payoff over every own and partner strategy on a 21 × 21 grid of
[0, `X_MAX`]². Whether or not it copied, with probability `MUTATION_PROB` both of i's traits mutate in
one event: steps σ z1 and σ (ρ z1 + √(1−ρ²) z2), z1, z2 standard normal, so each trait gets sd σ and the
two steps have correlation ρ (`--rho`); ρ > 0 favours changes in total investment, ρ < 0 in allocation.
Traits are clipped to [0, `X_MAX`]. Time is updates / N, so each individual is updated once per unit of
time on average. This follows Doebeli, Hauert & Killingback (2004), except for the two goods and, with
`fermi` or `linear`, the copying rule, under which a lower payoff can also be copied. The payoff is the
quadratic model with the flat benefit. Settings are at the top of the script.

Replicates run in parallel threads (`--workers`), each with its own random generator from the seed, so
the output does not depend on the number of workers. One run of 75,000 units at N = 10,000 takes about
3 minutes on one core (a little less with `doebeli` or `linear`). `tests/ibs_takeoff.py` checks each rule
against the take-off probability of a single mutant.

```
python run_individual_sim.py                                     # individual_sim.npz
python run_individual_sim.py --b1 1.1 --b2 0.8 --p 0.5 --q 0.6 --replicates 3 --out sim.npz
```

| Flag | Default | Effect |
|---|---|---|
| `--b1`, `--b2`, `--p`, `--q` | 7/4.6, 1.5, 0.98, 0.984 | payoff parameters |
| `--rule` | `fermi` | copying rule: `fermi`, `doebeli` or `linear` |
| `--K` | 5 | selection strength, `fermi` only (an error with another rule) |
| `--generations` | 75,000 | units of time; one is N updates |
| `--start X1 X2` | 0.1 0.4 | every individual's starting traits |
| `--start-sd`, `--start-rho` | 0, 0 | start each individual at `--start` plus normal deviations (sd, correlation), clipped to [0, `X_MAX`] |
| `--mutation-prob`, `--mutation-std`, `--rho` | 0.01, 0.005, 0 | mutation |
| `--pop-size` | 10,000 | |
| `--record-every` | 100 | units of time between records |
| `--record` | `full` | `full`: the whole population every record; `summary`: per record `mean_u`, `mean_v`, `var_u`, `var_v`, `cov_uv` (u = (x1 + x2)/√2 total, v = (x1 − x2)/√2 allocation), `n_zero`, `n_max` (individuals at 0 and `X_MAX`, per good) and 50-bin histograms `hist_u`, `hist_v` |
| `--replicates` | 1 | independent runs; arrays get a leading replicate axis when > 1 |
| `--workers` | CPU cores | replicates run at once |
| `--seed`, `--out` | 0, `individual_sim.npz` | |

The file always has `pop0`, `final` (the last population, in full) and every setting, including `rule`,
`K` (nan unless `fermi`) and `alpha` (nan for `fermi`). With
`--record full` the script warns above 1 GB of history and refuses above 4 GB.

## analyse_individual.py

```
python analyse_individual.py FILE.npz [...] [--out-dir DIR] [--replicate R] [--video [--fps 25]]
```

- `--record full` files: `<name>.png`, each good's investment distribution over time (good 1
  blue, good 2 red, shading the square root of the share), for replicate `--replicate` (default 0).
  `--video` also makes `<name>.mp4`: every individual in the (x1, x2) plane, coloured by lean, one frame
  per record (needs ffmpeg, which Colab has).
- `--record summary` files: `<name>.pdf`, one row per replicate (u and v histograms, var u and var v,
  the fractions at 0 and `x_max`), and a table of the direction (total or allocation) in which each
  replicate split first: the first record where either sd passes `--sd-threshold` (default 0.05).
- Full-file figures and videos carry a caption: the parameters, start and mutation settings, the regime of
  the total and the allocation at (x*, x*), and the outcome table's expectation with "predict" or "simulate"
  (`coop/analysis/regimes.py`); x* is marked (a cross in the video, a dotted line in the png).
- For full files it also prints whether each replicate has settled: individuals grouped by lean (towards
  good 1, balanced, towards good 2), each group's share and mean (x1, x2), and the 10/50/90% quantiles
  of x1 + x2, compared between the two halves of the last 10% of records.

`coop.analysis.individual.load(name)` reads any such file with a replicate axis even for one replicate.

## Paper figures

Each script in `paper/` makes one figure, drawn at printed size with the settings in `paper/style.py`
(`journal()` for the house style, `use_font()` for the journal figures, `SINGLE` / `DOUBLE` column
widths, `letter()` for panel labels):

| Script | Input | Figure |
|---|---|---|
| `pq_specialisation.py RESULTS.npz --panel b2=1.5 [--starts 0 3]` | a `p_q_near_one` results file | specialisation of individuals and of the population over (p, q), next to the results file |
| `pq_outcomes.py RESULTS.npz [--width single\|double] [--slice [P]] [--letter] [--panel b2=1.5] [--start 0]` | a `p_q_near_one` results file made since the engine records `first_branch` | (p, q) coloured by outcome: generalists, division of labour, division of labour + generalist, other, x\* not reached (the run's first split or saddle push wasn't at x\*); journal size (85 mm, or 174 mm as panel a), unused categories left out, optional dotted line at panel b's p; vector PDF + PNG next to the results file, caption parameters printed |
| `ibs_regimes.py [A.npz B.npz C.npz]` | three `--record full` files, q = 0.65, 0.75, 0.9 | `paper/figures/ibs_regimes.pdf`: final populations in the three q regimes |
| `transect.py [--transect DIR --pilot DIR]` | `--record summary` files `q*.npz` | `paper/figures/transect*.pdf`: leans against q, final populations, var v over time |
| `invasion_heatmap.py [--points p,q ...] [--b1 --b2]` | none (runs the engine itself; needs jax, diffrax, scipy) | `paper/figures/invasion_heatmap.pdf`: invasion fitness of every mutant into a converged single specialist, for (p, q) with q < p, full domain and zoomed on the resident; prints whether the invadable region touches the resident and its distance (gap); `--path K`: the same map at K states along the engine's path from `--start` to the specialist, with the local curvature λ |
| `reached_region.py RESULTS.npz [--ibs A B C D]` | a `reached` results file and four `--record full` files | `paper/figures/reached_region.pdf`: the engine's outcome over (q, b2') (`specialisation.outcome`) and the individual-based populations at four points |
| `run_outcome_grid.py --out-dir DIR [--s0 ...] [--p ...] [--status] [--dry-run]` | none (runs `run_individual_sim.py`) | `DIR/outcome_p{p}_s{s0}.npz`: individual-based runs over p and the starting allocation s0; existing files are skipped |
| `classify_outcomes.py DIR [--check]` | the `outcome_p*_s*.npz` files | `DIR/outcome_classification.csv`: each replicate's outcome; `--check`: how much each run still changed over its last 10% |
| `make_outcome_grid.py DIR/outcome_classification.csv [--width double]` | that CSV | `outcome_grid.pdf/.png` next to it: the outcome of every replicate over (p, s0) |
| `basin_maps.py [--n 50] [--out-dir DIR] [--compare-x-min]` | none (runs the engine; needs jax, diffrax, scipy) | `basin_maps_*.csv` and `basin_maps_settings.json`: where the monomorphic dynamics converge from each start |
| `compare_engine_shares.py [--n 41]` | none (runs the engine four times; needs jax, diffrax) | prints, for the p_q_near_one sweep from two starts, how the final labels change with settled shares and share speed switched on and off, against the old engine |
| `plot_basin_maps.py [--dir DIR]` | those files | `basin_maps.pdf/.png` and `basin_maps_caption.txt` |
| `oss_outcomes.py DIR/oss.npz [--panel b2=1.5] [--replicate K]` | `oss.npz` from `run_oss_sweep.py` | one panel's grid coloured by OSS label (most common over replicates), as `pq_outcomes.py`, legend below; `oss_outcomes_<panel>.pdf/.png` next to it |
| `run_oss_leans.py --out-dir DIR [--test] [--workers N]` | none (runs `coop/sim/oss_numba.py` on all CPU cores) | `DIR/oss_leans.csv`: OSS outcome of every run on a (θ, b2') grid from a clear and a near-balanced lean, saved every minute and resumable; prints the outcomes per point |

## Adding things

| To add | Where | How |
|---|---|---|
| a model | `coop/sim/models.py` | write a function returning a `Model` (payoff, parameter names, checks, default sweep and settings) and add it to `MODELS`; options are its keyword arguments, listed in `OPTIONS` to get a command-line flag |
| a sweep | `coop/sim/sweeps.py` | add an entry to `SWEEPS`: two panel parameters with values, two grid parameters with an `Axis`, and which panel parameter runs down the figure |

## Layout

```
run_simulation.py         adaptive dynamics over a sweep -> results_<tag>.npz
run_individual_sim.py     individual-based simulation (Numba) -> .npz
run_oss.py                oligomorphic stochastic simulation (coop/sim/oss_id.py), one parameter set -> .npz
run_oss_sweep.py          the OSS over a sweep (like run_simulation.py), batched and resumable -> DIR/oss.npz
analyse_individual.py     figures from individual-based files
coop/
  sim/                    the simulation (needs jax)
    models.py             payoff models and their checks
    sweeps.py             parameter sweeps
    engine.py             the adaptive dynamics (Settings, simulate)
    oss_id.py             the oligomorphic stochastic simulation: Ito & Dieckmann 2007's algorithm, Fermi-rule invasion probability (Settings, simulate)
    oss_numba.py          the same OSS one run at a time on a CPU core, in Numba (run_one)
    numba_payoff.py       the quadratic payoff (flat benefit) in Numba, for run_individual_sim.py and oss_numba.py
    groups.py             groups of strains and the outcome labels (classify), for the OSS
    replicator.py         shares of coexisting groups: equal payoffs, and the replicator equation run until it settles (Diffrax)
  analysis/               reading files, measures and figures (numpy and matplotlib only)
    results.py            saving and loading results files
    specialisation.py     how specialised runs end up, and what their groups split into
    individual.py         loading individual-based files; population plot and video
    regimes.py            what theory expects of an individual-based run (its caption)
paper/                    the paper's figures and the runs behind them (style.py: shared settings)
tests/ibs_takeoff.py      checks run_individual_sim.py's copying rules against a single mutant's take-off probability
archive/                  code no longer in use (see archive/README.md)
```
