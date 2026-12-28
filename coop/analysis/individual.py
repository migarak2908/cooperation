"""Files from run_individual_sim.py, and the figures every script draws from them. Needs numpy and
matplotlib only (no jax)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

GOOD_COLOURS = ["#378ADD", "#E24B4A"]   # good 1 blue, good 2 red
LEAN = LinearSegmentedColormap.from_list("lean", ["#E24B4A", "#7F77DD", "#378ADD"])   # lean -1, 0, +1

# arrays with a replicate axis when there are several replicates (run_individual_sim.py drops it for one)
PER_REPLICATE = {"history", "pop0", "final", "mean_u", "mean_v", "var_u", "var_v", "cov_uv",
                 "n_zero", "n_max", "hist_u", "hist_v"}


def load(name, record=None):
    """Every array in the file, with a leading replicate axis even for a single replicate. record: "full"
    or "summary" to insist on that kind of file."""
    with np.load(name) as f:
        d = {k: f[k] for k in f.files}
    if record and str(d["record"]) != record:
        raise SystemExit(f"{name}: not a --record {record} file")
    if int(d["replicates"]) == 1:
        for k in PER_REPLICATE & d.keys():
            d[k] = d[k][None]
    return d


def lean(x):
    """(x1 - x2) / (x1 + x2): -1 all good 2, 0 equal, +1 all good 1."""
    total = x[..., 0] + x[..., 1]
    return np.where(total > 0, (x[..., 0] - x[..., 1]) / np.where(total > 0, total, 1), 0.0)


def plot_population(history, record_every, x_max, filename, bins=100, caption=None, x_star=None):
    """For each good, the share of the population at each investment against generation, good 1 blue and
    good 2 red, translucent so they blend to purple where they overlap; shading is the square root of the
    share, so small groups still show. history: (record, individual, trait), from generation 0; caption:
    lines of text above the plot; x_star: dotted line at the balanced singular point."""
    extent = [-record_every / 2, (len(history) - 0.5) * record_every, 0, x_max]
    edges = np.linspace(0, x_max, bins + 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for good, colour in enumerate(GOOD_COLOURS):
        counts = np.array([np.histogram(pop[:, good], edges)[0] for pop in history])
        image = np.zeros((bins, len(history), 4))
        image[..., :3] = to_rgb(colour)
        image[..., 3] = np.sqrt(counts.T / history.shape[1])
        ax.imshow(image, origin="lower", extent=extent, aspect="auto", interpolation="nearest")
    if x_star is not None:
        ax.axhline(x_star, color="k", ls=":", lw=0.8, label="x*")
    ax.set(xlim=extent[:2], xlabel="Time (updates / N)", ylabel="investment")
    if caption:
        ax.set_title("\n".join(caption), loc="left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=c, label=f"good {g + 1}") for g, c in enumerate(GOOD_COLOURS)],
              frameon=False, fontsize=9)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {filename}")


def population_video(history, record_every, x_max, filename, fps=25, caption=None, x_star=None):
    """One frame per record: every individual as a small translucent dot in the (x1, x2) plane, coloured
    by lean, so dense clusters look solid. history: (record, individual, trait), from generation 0;
    caption: lines of text above the plot; x_star: the balanced singular point, marked with a cross."""
    from matplotlib.animation import FuncAnimation
    from matplotlib.cm import ScalarMappable
    fig, ax = plt.subplots(figsize=(7.5, 6.6) if caption else (6.2, 5.2))
    ax.set(xlim=(0, x_max), ylim=(0, x_max), aspect="equal", xlabel="x1 (good 1)", ylabel="x2 (good 2)")
    ax.plot([0, x_max], [0, x_max], color="grey", linewidth=0.5, alpha=0.5)
    if x_star is not None:
        ax.plot(x_star, x_star, "+", color="k", ms=10, mew=1.2, zorder=3)
        ax.annotate("x*", (x_star, x_star), xytext=(5, -10), textcoords="offset points", fontsize=8)
    if caption:
        fig.text(0.02, 0.99, "\n".join(caption), ha="left", va="top", fontsize=8, family="monospace")
        fig.subplots_adjust(top=0.84)
    dots = ax.scatter(*history[0].T, c=lean(history[0]), cmap=LEAN, vmin=-1, vmax=1, s=3, alpha=0.4, linewidths=0)
    counter = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    bar = fig.colorbar(ScalarMappable(cmap=LEAN, norm=plt.Normalize(-1, 1)), ax=ax, shrink=0.8)
    bar.set_ticks([-1, 0, 1], labels=["all good 2", "equal", "all good 1"])
    bar.set_label("lean", fontsize=9)
    bar.outline.set_visible(False)

    def frame(k):
        dots.set_offsets(history[k])
        dots.set_array(lean(history[k]))
        counter.set_text(f"time {k * record_every} (updates / N)")

    FuncAnimation(fig, frame, frames=len(history)).save(filename, fps=fps, dpi=120)
    plt.close(fig)
    print(f"saved {filename}")
