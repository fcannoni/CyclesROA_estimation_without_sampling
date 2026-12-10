"""Fig. 3 of the paper: true dynamics vs surrogate of the van der Pol oscillator, before (x) and after (z) the change
of coordinates. Reads result/vdp_radial_<tag>_traj.json, writes images/vdp_radial_<tag>_dynamics_{before,after}.pdf
(the paper shows the 'after' one). Run: python src/plot_vdp_dynamics.py s240"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import paper_style as pf

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "default"
d = json.load(open(HERE / "result" / f"vdp_radial_{tag}_traj.json"))
# Same layout as the original paper figure: square equal-aspect panels of identical
# physical size in both figures; equal spans (7 in x, 3.5 in z) and steps (1 in x, 0.5 in z),
# so every panel shows the same 7x7 grid and the grid cells look the same size.
LIMS = {"x": [(-3.5, 3.5, -3.5, 3.5), (-4, 3, -4.5, 2.5)], "z": [(-1.75, 1.75, -1.75, 1.75), (-1.75, 1.75, -2.25, 1.25)]}
STEP = {"x": 1.0, "z": 0.5}
W, H, SIDE, B = 8.4, 4.85, 3.45, 0.75         # inches
for space, name, xl, yl, cyc in (("x", "before", pf.XL, pf.YL, d["cycle_x"]), ("z", "after", pf.ZXL, pf.ZYL, d["cycle_z"])):
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([l / W, B / H, SIDE / W, SIDE / H]) for l in (0.75, 0.75 + SIDE + 0.75)]
    for ax, tr, lim in zip(axes, d["trajectories"], LIMS[space]):
        k1, k2 = (space + "1", space + "2")
        ax.plot(cyc[0], cyc[1], color="0.6", lw=0.8, zorder=1)
        ax.plot(tr["true"][k1], tr["true"][k2], color=pf.RED, lw=pf.LW, label="original dynamics", zorder=2)
        ax.plot(tr["surrogate"][k1], tr["surrogate"][k2], **pf.EST, label="approximated dynamics", zorder=3)
        p0 = tr["x0"] if space == "x" else tr["z0"]
        ax.plot(*p0, "ko", ms=5, zorder=5)
        pf.style_axes(ax, xlabel=xl, ylabel=yl, lim=lim)
        pf.ticks(ax, STEP[space])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=16)
    out = HERE / "images" / f"vdp_radial_{tag}_dynamics_{name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.name)
