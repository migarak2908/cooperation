"""Figure settings and helpers shared by the paper scripts.

journal():      the journal style most figures use (Arial-metric sans-serif, figures drawn at printed size)
use_font(**rc): the first installed of FONTS for text and mathtext, fonts embedded in PDFs, plus rc
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CM, MM = 1 / 2.54, 1 / 25.4              # inches per cm, per mm
SINGLE, DOUBLE = 8.5 * CM, 17.5 * CM
GREY = "#8c8c8c"
FIG_DIR = os.path.join(REPO, "paper", "figures")
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]

JOURNAL = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
}


def journal():
    plt.rcParams.update(JOURNAL)


def use_font(**rc):
    """Text and mathtext in the first installed font of FONTS, fonts embedded in PDFs, then rc."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, **rc})
    return font


def letter(ax, s, x=-0.02, y=1.0):
    """Bold panel letter at the top left, outside the axes."""
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold")


def edges(v):
    """Cell edges of an evenly spaced axis: halfway between neighbours, half a step beyond the ends."""
    v = np.asarray(v, float)
    mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])
