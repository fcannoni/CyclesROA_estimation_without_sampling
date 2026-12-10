"""Common style of the paper figures (Computer Modern fonts, red cycle, green dash-dot estimates)."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

RED = (1.0, 0.0, 0.0)
BLUE = (0.0, 0.0, 1.0)
GREEN = (0.0, 0.5, 0.0)
PURPLE = (0.494, 0.184, 0.556)
LW = 1.8
EST = dict(color=GREEN, ls=(0, (4.5, 1.6, 1.0, 1.6)), lw=LW)   # estimate of the ROA: dash-dot

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 14,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "0.15",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.color": "0.15",
    "ytick.color": "0.15",
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "legend.fontsize": 13,
    "legend.fancybox": False,
    "legend.edgecolor": "0.15",
    "legend.framealpha": 1.0,
    "legend.handlelength": 1.15,
    "legend.handletextpad": 0.15,
    "legend.columnspacing": 0.35,
    "legend.borderpad": 0.2,
    "legend.labelspacing": 0.15,
    "legend.borderaxespad": 0.35,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

XL = r"$\mathbf{x_1}$"
YL = r"$\mathbf{x_2}$"
ZXL = r"$\mathbf{z_1}$"
ZYL = r"$\mathbf{z_2}$"


def style_axes(ax, xlabel=XL, ylabel=YL, lim=None):
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=17)
    ax.set_ylabel(ylabel, fontsize=17)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    if lim is not None:
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal", adjustable="box")


def legend_rows(ax, ncol, **kw):
    """Fill a multi-column legend row by row."""
    h, lab = ax.get_legend_handles_labels()
    nrow = int(np.ceil(len(h) / ncol))
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < len(h)]
    return ax.legend([h[i] for i in order], [lab[i] for i in order], ncol=ncol, **kw)


def ticks(ax, step):
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MultipleLocator(step))


def origin_dot(ax):
    ax.plot(0, 0, "k.", ms=3, zorder=5)
