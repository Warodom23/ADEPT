# -*- coding: utf-8 -*-
"""One figure style for every chart in the kit (static PNG + PDF for the thesis).

Colors come from a validated categorical palette (checked on a white surface):
slots are assigned in fixed order and never cycled. Light slots (aqua, yellow)
sit below 3:1 contrast on white, so charts that use them always carry direct
labels or a legend, and every figure has a table next to it in the report.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#0b0b0b"        # primary text
INK2 = "#52514e"       # secondary text
MUTED = "#898781"      # axis labels, notes
GRID = "#e1e0d9"       # hairline grid
AXIS = "#c3c2b7"       # baseline / axis

# categorical slots, fixed order (blue, orange, aqua, yellow, magenta, green, violet, red)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# sequential blue ramp, light -> dark
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

# entity types of BioHopR always get the same color, in this fixed order
TYPE_ORDER = ["drug", "disease", "gene/protein", "effect/phenotype"]
TYPE_COLOR = {t: CAT[i] for i, t in enumerate(TYPE_ORDER)}
SPLIT_ORDER = ["train", "dev", "test"]
SPLIT_COLOR = {s: CAT[i] for i, s in enumerate(SPLIT_ORDER)}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "legend.frameon": False, "legend.fontsize": 9, "text.color": INK,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def fig(w=6.4, h=3.6):
    setup()
    f, ax = plt.subplots(figsize=(w, h))
    return f, ax


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, zorder=0)
        ax.set_axisbelow(True)


def note(f, text):
    f.text(0.01, -0.02, text, fontsize=8, color=MUTED, ha="left", va="top")


def subtitle(ax, title, text):
    """Title plus a muted one-line subtitle above the plot area."""
    ax.set_title(title, pad=18)
    ax.text(0.0, 1.015, text, transform=ax.transAxes, fontsize=8.5, color=MUTED, ha="left", va="bottom")


def hboxplot(ax, data, **kw):
    """Horizontal box plot on both old (vert=) and new (orientation=) Matplotlib."""
    try:
        return ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:
        return ax.boxplot(data, vert=False, **kw)


def save(f, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, name + ".png")
    f.savefig(png, dpi=200, bbox_inches="tight")
    f.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    plt.close(f)
    return png


def compact(n):
    n = float(n)
    for unit, div in (("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            v = n / div
            return ("%.1f" % v).rstrip("0").rstrip(".") + unit
    return "%d" % n if n == int(n) else "%.2f" % n
