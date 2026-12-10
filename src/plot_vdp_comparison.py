"""Fig. 4 of the paper: estimate of the ROA of the van der Pol oscillator vs the MOC-based method [Ahbe et al. 2023].
Reads result/vdp_radial_<tag>.json and result/cp_moc_ee2.npz. Writes images/vdp_radial_<tag>_comparison_moc.pdf.
Run: python src/plot_vdp_comparison.py s240 0.0576 6   (tag, half-width of the zoomed window, axes limit)
By default the tube of Theorem 3(b) is the one of the paper (bound of c_R evaluated on a grid, saved in
result/vdp_radial_<tag>.json). With --rigorous-tube it is the tube certified by src/vdp_rigorous.jl
(result/vdp_rigorous_<tag>.json); this tube is wider, so use a larger zoomed window, e.g. 0.25."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import paper_style as pf

HERE = Path(__file__).resolve().parent
RIGOROUS = "--rigorous-tube" in sys.argv
sys.argv = [a for a in sys.argv if a != "--rigorous-tube"]
tag = sys.argv[1] if len(sys.argv) > 1 else "default"
d = json.load(open(HERE / "result" / f"vdp_radial_{tag}.json"))
cv = d["curves"]
rig = HERE / "result" / f"vdp_rigorous_{tag}.json"      # tube of Theorem 3(b) with the rigorous bound of c_R
if RIGOROUS:
    rj = json.load(open(rig))
    for k in "IO":
        cv[k]["tube_x1"], cv[k]["tube_x2"] = rj[k]["tube_x1"], rj[k]["tube_x2"]
bars = np.load(HERE / "result" / "cp_moc_ee2.npz")
fig, ax = plt.subplots(figsize=(4.6, 4.6))
segs = [(bars["inner"][:, i], bars["outer"][:, i]) for i in range(bars["cyc"].shape[1])]
ax.add_collection(LineCollection(segs, colors=[pf.PURPLE], linewidths=1.0, zorder=2))
ax.plot([], [], color=pf.PURPLE, lw=pf.LW, label="MOC-based estimation")
ax.plot(cv["cycle"]["x1"] + cv["cycle"]["x1"][:1], cv["cycle"]["x2"] + cv["cycle"]["x2"][:1],
        color=pf.RED, lw=pf.LW, label="limit cycle", zorder=3)
for k, lab in (("O", "estimated ROA"), ("I", None)):
    x1, x2 = cv[k]["x1"], cv[k]["x2"]
    ax.plot(x1 + x1[:1], x2 + x2[:1], **pf.EST, label=lab, zorder=4)
TUBE = dict(color="0.25", lw=0.7, ls="-")
for k in "IO":
    if "tube_x1" in cv[k]:
        ax.plot(cv[k]["tube_x1"] + cv[k]["tube_x1"][:1], cv[k]["tube_x2"] + cv[k]["tube_x2"][:1], **TUBE, zorder=4,
                label="tube" if k == "O" else None)
# inset: zoom on the right-most part of the cycle, where the tube is visible
xs, ys = np.array(cv["cycle"]["x1"]), np.array(cv["cycle"]["x2"])
k0 = int(np.argmax(xs)); xc, yc = xs[k0], ys[k0]
hw = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35      # half-width of the zoomed window (x units)
LIM = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0      # axes limits [-LIM, LIM]
INSET = [0.73, 0.03, 0.24, 0.24]
axin = ax.inset_axes(INSET)
axin.plot(xs, ys, color=pf.RED, lw=1.2)
for k in "IO":
    if "tube_x1" in cv[k]:
        axin.plot(cv[k]["tube_x1"], cv[k]["tube_x2"], **TUBE)
    axin.plot(cv[k]["x1"], cv[k]["x2"], **pf.EST)
axin.set_xlim(xc - hw, xc + hw); axin.set_ylim(yc - hw, yc + hw)
axin.set_xticks([]); axin.set_yticks([]); axin.set_aspect("equal")
mag = INSET[2] * 2 * LIM / (2 * hw)
axin.text(0.04, 0.95, rf"zoom $\times{mag:.0f}$", transform=axin.transAxes, ha="left", va="top", fontsize=9)
ax.indicate_inset_zoom(axin, edgecolor="0.3")
pf.origin_dot(ax)
pf.style_axes(ax, lim=(-LIM, LIM, -LIM, LIM))
pf.ticks(ax, 2)
pf.legend_rows(ax, 2, loc="upper center", fontsize=12)
out = HERE / "images" / f"vdp_radial_{tag}_comparison_moc.pdf"
fig.savefig(out)
print("saved", out.name)
