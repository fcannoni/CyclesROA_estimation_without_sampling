"""
Fig. 2 of the paper: ROA estimates for the template system (Sec. 5.1).
  (a) n = 2: Theorem 1 (V = C^2) and Theorem 2 (V_I = -C, V_O = C)        <- result/template2d_sos.json
  (b) n = 3: 3D view of the Theorem 2 estimate, Gamma, Sigma               <- result/template3d_sos_stage3.json
  (c) n = 3: section x2 = 0 with the true ROA boundary, Theorem 1 and Theorem 2 estimates
Run: python src/plot_template.py   ->  images/template_nd_{2d,3d_view,3d_section}.pdf
"""
import json
from pathlib import Path

import numpy as np

import template3d_helpers as p3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
RES = HERE / "result"
OUT = HERE / "images"

RED, BLUE, GREEN, ORANGE = (1, 0, 0), (0, 0, 1), (0, 0.5, 0), (0.85, 0.325, 0.098)
LW = 1.8
EST2 = dict(color=GREEN, ls=(0, (4.5, 1.6, 1.0, 1.6)), lw=LW)      # Theorem 2 (as the estimates of Fig. 3)
EST1 = dict(color=ORANGE, ls=(0, (2.2, 1.4)), lw=LW)               # Theorem 1

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 14,
    "axes.linewidth": 0.6, "axes.edgecolor": "0.15",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.color": "0.15", "ytick.color": "0.15",
    "grid.color": "0.85", "grid.linewidth": 0.5,
    "legend.fontsize": 12, "legend.fancybox": False, "legend.edgecolor": "0.15", "legend.framealpha": 1.0,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.3, "legend.columnspacing": 0.6,
    "legend.borderpad": 0.25, "legend.labelspacing": 0.15, "legend.borderaxespad": 0.35,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
BOLD = [r"$\mathbf{x_1}$", r"$\mathbf{x_2}$", r"$\mathbf{x_3}$"]
SPAN = 3.6                     # half-width of the square 2D panels (same grid cells in (a) and (c))


def style_axes(ax, xl, yl):
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel(xl, fontsize=17)
    ax.set_ylabel(yl, fontsize=17)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlim(-SPAN, SPAN)
    ax.set_ylim(-SPAN, SPAN)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_aspect("equal", adjustable="box")


def save(fig, name, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight" if tight else fig.bbox_inches)
    plt.close(fig)
    print("saved", path)


def ell(a, b, r, n=600):
    t = np.linspace(0, 2 * np.pi, n)
    return r * a * np.cos(t), r * b * np.sin(t)


def legend(ax, handles):
    ax.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995))


H_CYC = Line2D([], [], color=RED, lw=LW, label="limit cycle")
H_ROA = Line2D([], [], color=BLUE, lw=LW, label="ROA")
H_E1 = Line2D([], [], **EST1, label="estimate, Th.~1")
H_E2 = Line2D([], [], **EST2, label="estimate, Th.~2")


# ---------------------------------------------------------------- (a) n = 2
def fig_2d():
    d = json.load(open(RES / "template2d_sos.json"))
    a, b = d["params"]["a"]
    rin, rout = d["params"]["r_in"], d["params"]["r_out"]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(*ell(a, b, 1), color=RED, lw=LW)
    for r in (rin, rout):
        ax.plot(*ell(a, b, r), color=BLUE, lw=LW)
    for E in d["th2"]["E_range"]:
        ax.plot(*ell(a, b, np.sqrt(E)), **EST2)
    for E in d["th1"]["E_range"]:
        ax.plot(*ell(a, b, np.sqrt(E)), **EST1)
    ax.plot(0, 0, "k.", ms=3)
    style_axes(ax, BOLD[0], BOLD[1])
    legend(ax, [H_CYC, H_ROA, H_E1, H_E2])
    save(fig, "template_nd_2d")


# ---------------------------------------------------------------- n = 3 estimates
def estimates_3d():
    S1 = json.load(open(RES / "template3d_sos_stage1.json"))
    S3 = json.load(open(RES / "template3d_sos_stage3.json"))
    C = p3.Poly(S1["C"])
    b1 = max(S1["stage1"], key=lambda r: r["check"]["vol_ratio"])
    V1, l1 = p3.Poly(b1["V"]), b1["l"]
    rI, rO = S3["I_dh4_c0.73_eta0.95"], S3["O_dh4_c1.22_eta0.95"]
    VI, VO, lI, lO = p3.Poly(rI["V"]), p3.Poly(rO["V"]), rI["l"], rO["l"]
    th1 = lambda U: V1(U) / l1 - 1.0                                   # <= 0 inside
    th2 = lambda U: np.where(C(U) <= 0, VI(U) / lI, VO(U) / lO) - 1.0
    info = dict(th1=b1["check"]["vol_ratio"], I=rI["check"]["vol_ratio"], O=rO["check"]["vol_ratio"])
    return th1, th2, info


# ---------------------------------------------------------------- (c) section x2 = 0
def fig_section(th1, th2):
    A, rin, rout = p3.A, p3.RIN, p3.ROUT
    n = 900
    g = np.linspace(-SPAN, SPAN, n)
    X1, X3 = np.meshgrid(g, g)
    U = np.stack([X1 / A[0], 0 * X1, X3 / A[2]], -1)
    E = (U**2).sum(-1)
    shell = (E > rin**2 * 0.98) & (E < rout**2 * 1.02)          # the estimates live in the shell
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(*ell(A[0], A[2], 1), color="0.55", lw=0.9, ls=(0, (1, 1.5)))      # Sigma
    for r in (rin, rout):
        ax.plot(*ell(A[0], A[2], r), color=BLUE, lw=LW)
    ax.plot([0, 0], [rin * A[2], rout * A[2]], color=BLUE, lw=LW)     # Z is not in the ROA
    ax.plot([0, 0], [-rout * A[2], -rin * A[2]], color=BLUE, lw=LW)
    for F, st in ((th2, EST2), (th1, EST1)):
        Z = np.where(shell, F(U), 1.0)
        ax.contour(X1, X3, Z, levels=[0.0], colors=[st["color"]], linestyles=[st["ls"]], linewidths=st["lw"])
    G = p3.cycle_x(4000)
    idx = np.where(np.diff(np.sign(G[:, 1])) != 0)[0]
    ax.plot(G[idx, 0], G[idx, 2], "o", color=RED, ms=5, zorder=5)
    ax.plot([0, 0], [A[2], -A[2]], "k.", ms=7, zorder=5)
    ax.plot(0, 0, "k.", ms=3)
    style_axes(ax, BOLD[0], BOLD[2])
    hc = Line2D([], [], color=RED, marker="o", ls="none", ms=5, label=r"$\Gamma\cap\{x_2=0\}$")
    legend(ax, [hc, H_ROA, H_E1, H_E2])
    save(fig, "template_nd_3d_section")


# ---------------------------------------------------------------- (b) 3D view
def fig_3d(th2):
    A, rin, rout = p3.A, p3.RIN, p3.ROUT
    member = lambda U: th2(U) <= 0
    d, smin, smax = p3.radial_extent(member, nth=90, nph=180, ns=500)
    fig = plt.figure(figsize=(293.3 / 72, 294.3 / 72))      # same final size as the 2D panels (no tight bbox)
    ax = fig.add_axes([-0.10, 0.01, 1.0, 0.94], projection="3d", computed_zorder=False)
    # cut-away: outer boundary of the estimate only behind the cycle (x2 >= 0; the viewer is on the side x2 < 0)
    Xo = A * d * smax[..., None]
    Xo[Xo[..., 1] < 0] = np.nan
    ax.plot_surface(*np.moveaxis(Xo, -1, 0), color=GREEN, alpha=0.18, lw=0, antialiased=True, zorder=1)
    # Sigma (middle ellipsoid) as a light wireframe
    th, ph = np.meshgrid(np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 25), indexing="ij")
    ax.plot_wireframe(A[0] * np.sin(th) * np.cos(ph), A[1] * np.sin(th) * np.sin(ph), A[2] * np.cos(th),
                      color="0.6", lw=0.35, zorder=2)
    G = p3.cycle_x(1000)
    ax.plot(*G.T, color=RED, lw=2.4, zorder=4)
    ax.plot([0, 0], [0, 0], [A[2], -A[2]], "k.", ms=7, zorder=5)
    ax.set_box_aspect(A * rout, zoom=1.08)
    lim = A * rout
    ax.set(xlim=(-lim[0], lim[0]), ylim=(-lim[1], lim[1]), zlim=(-lim[2], lim[2]))
    ax.set_xlabel(BOLD[0], fontsize=15, labelpad=-2)
    ax.set_ylabel(BOLD[1], fontsize=15, labelpad=0)
    ax.text2D(0.97, 0.64, BOLD[2], transform=ax.transAxes, fontsize=15)
    ax.tick_params(labelsize=11, pad=-1)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([-2, 0, 2])
    ax.view_init(elev=22, azim=-62)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.set_facecolor((1, 1, 1, 0))
        a_._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1)
        a_._axinfo["grid"]["linewidth"] = 0.5
    hs = Line2D([], [], color="0.6", lw=0.8, label=r"$\Sigma$")
    hg = Line2D([], [], color=GREEN, lw=6, alpha=0.3, label="estimate, Th.~2")
    fig.legend(handles=[H_CYC, hs, hg], loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.995),
              handlelength=1.3, columnspacing=0.5, fontsize=12)
    save(fig, "template_nd_3d_view", tight=False)


def main():
    fig_2d()
    th1, th2, info = estimates_3d()
    print("3D volume ratios:", info, "Th2 total", info["I"] + info["O"])
    fig_section(th1, th2)
    fig_3d(th2)


if __name__ == "__main__":
    main()
