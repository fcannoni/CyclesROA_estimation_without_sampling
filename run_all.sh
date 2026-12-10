#!/usr/bin/env bash
# Reproduces all the results and figures of the paper (see README.md).
# Usage: ./run_all.sh [all|template|vdp|moc|figures|rigorous]     (default: all)
# "all" runs the method, the comparison and the figures. The rigorous check of the error bounds of Theorem 3 is a
# separate a-posteriori step ("rigorous"); its certificate is already saved in src/result/vdp_rigorous_s240.json.
set -euo pipefail
cd "$(dirname "$0")"
what="${1:-all}"
JL="julia --project=."

if [[ "$what" == "all" || "$what" == "template" ]]; then
    echo "== Sec. 5.1: template system, n = 2 (Theorems 1 and 2)"
    $JL src/template2d_sos.jl
    echo "== Sec. 5.1: template system, n = 3 (Theorem 1, Theorem 2 with polynomial weights)"
    $JL src/template3d_sos.jl 1
    $JL src/template3d_sos_weights.jl
fi
if [[ "$what" == "all" || "$what" == "vdp" ]]; then
    echo "== Sec. 5.2: van der Pol oscillator (proposed method, Table 1)"
    $JL src/vdp_radial.jl src/vdp_radial_s240_cfg.json s240
fi
if [[ "$what" == "all" || "$what" == "moc" ]]; then
    echo "== Sec. 5.2: MOC-based method of Ahbe et al. (2023) on the van der Pol oscillator (Table 1)"
    python3 src/moc_ahbe.py
fi
if [[ "$what" == "rigorous" ]]; then
    echo "== Sec. 5.2: rigorous bounds of Theorem 3 (interval arithmetic, multi-threaded)"
    $JL -t auto src/vdp_rigorous.jl s240 0.76 0.337 0.98 0.34 5.4e-5 | tee src/result/vdp_rigorous_s240.log
fi
if [[ "$what" == "all" || "$what" == "figures" ]]; then
    echo "== Figures 2-4"
    python3 src/plot_template.py
    python3 src/plot_vdp_dynamics.py s240
    python3 src/plot_vdp_comparison.py s240 0.0576 6
fi
