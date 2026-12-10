# ROA estimation for the n-D template (paper, Sec. 5.1, Eq. (19)), case n = 2:
#     x' = kappa C_in C C_out x + omega nu,   nu = (-dE/dx2, dE/dx1),   E = x1^2/a1^2 + x2^2/a2^2.
# Normalized coordinates u_i = x_i / a_i (E = |u|^2, true ROA = {r_in^2 < E < r_out^2}).
#
#   Theorem 1: program (9) with R = R^2, V = C^2,  w = C^2.
#   Theorem 2: program (9) with R = I / O,  V_I = -C, V_O = C,  w_R = V_R,  g_R = -+C.
# Same acceptance rule as template3d_sos.jl: status OPTIMAL and max eps >= EPS_MIN, bisection on l.
#
# Run: julia --project=. src/template2d_sos.jl     ->  result/template2d_sos.json

using LinearAlgebra, Printf
using JSON
using DynamicPolynomials, SumOfSquares, JuMP, MosekTools
import MultivariatePolynomials as MP

const HERE = @__DIR__
const A = [2.0, 1.0]
const RIN, ROUT = 0.5, 1.5
const KAP, OM = 1.0, 1.0
const EPS_MIN = 1e-4
const TOL = 1e-7

@polyvar u[1:2]

function build()
    E = sum(u .^ 2)
    C = E - 1
    p = KAP * (E / RIN^2 - 1) * C * (E / ROUT^2 - 1)
    # x' = p x + omega nu(x), nu = (-2 x2/a2^2, 2 x1/a1^2)  ->  u' = p u + (2 omega/(a1 a2)) (-u2, u1)
    w0 = 2OM / (A[1] * A[2])
    f = [p * u[1] - w0 * u[2], p * u[2] + w0 * u[1]]
    return (f = f, E = E, C = C)
end

lie(V, f) = sum(differentiate(V, u[i]) * f[i] for i in 1:2)

function sosmodel()
    m = SOSModel(Mosek.Optimizer)
    set_silent(m)
    for k in ("MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS", "MSK_DPAR_INTPNT_CO_TOL_REL_GAP")
        set_optimizer_attribute(m, k, TOL)
    end
    return m
end

"max eps s.t. -(eps w + LfV) + s1 (V - l) - s2 g in SOS, s1 = sigma'Q sigma vanishing on Gamma; compactness if asked"
function unified(S, V, w, l; g = nothing, k = 2, d2 = 4, compact = true, rho2 = 9.0)
    m = sosmodel()
    sig = S.C .* monomials(u, 0:k)
    N = length(sig)
    Q = @variable(m, [1:N, 1:N], PSD)
    s1 = sum(Q[i, j] * sig[i] * sig[j] for i in 1:N, j in 1:N)
    @variable(m, eps)
    expr = -(eps * w + lie(V, S.f)) + s1 * (V - l)
    if g !== nothing
        @variable(m, s2, SOSPoly(monomials(u, 0:d2)))
        expr = expr - s2 * g
    end
    @constraint(m, expr >= 0)
    if compact
        @variable(m, s3, SOSPoly(monomials(u, 0:2)))
        @constraint(m, rho2 - sum(u .^ 2) + s3 * (V - l) >= 0)
    end
    @constraint(m, eps <= 1)
    @objective(m, Max, eps)
    t = @elapsed optimize!(m)
    ok = termination_status(m) == MOI.OPTIMAL && primal_status(m) == MOI.FEASIBLE_POINT
    return ok ? value(eps) : -Inf, t
end

function bisect(S, V, w, lhi; nit = 14, kw...)
    lo, hi, tt, ee = 0.0, lhi, 0.0, -Inf
    for _ in 1:nit
        l = (lo + hi) / 2
        e, t = unified(S, V, w, l; kw...)
        tt += t
        e >= EPS_MIN ? (lo = l; ee = e) : (hi = l)
    end
    return lo, ee, tt, nit
end

function main()
    S = build()
    out = Dict{String, Any}("params" => Dict("a" => A, "r_in" => RIN, "r_out" => ROUT, "kappa" => KAP,
                                             "omega" => OM, "eps_min" => EPS_MIN, "mosek_tol" => TOL),
                            "note" => "normalized coordinates u = x ./ a; E = |u|^2; area ratios w.r.t. the true ROA")
    span = ROUT^2 - RIN^2
    # Theorem 1, V = C^2 (V = 1 at the equilibrium u = 0, so l < 1)
    l, e, t, n = bisect(S, S.C^2, S.C^2, 1.0)
    out["th1"] = Dict("l" => l, "eps" => e, "t_sos" => t, "n_sos" => n,
                      "E_range" => [1 - sqrt(l), 1 + sqrt(l)], "area_ratio" => 2sqrt(l) / span)
    @printf("[Th1] l*=%.5f eps=%.2e  E in [%.4f, %.4f]  area ratio %.3f  (%.2fs, %d SDP)\n",
            l, e, 1 - sqrt(l), 1 + sqrt(l), 2sqrt(l) / span, t, n)
    # Theorem 2, V_I = -C on I, V_O = C on O
    for (side, sg) in (("I", -1.0), ("O", 1.0))
        V = sg * S.C
        l, e, t, n = bisect(S, V, V, side == "I" ? 1.0 : 3.0; g = V, compact = side == "O")
        out["th2_" * side] = Dict("l" => l, "eps" => e, "t_sos" => t, "n_sos" => n)
        @printf("[Th2 %s] l*=%.5f eps=%.2e  (%.2fs, %d SDP)\n", side, l, e, t, n)
    end
    lI, lO = out["th2_I"]["l"], out["th2_O"]["l"]
    out["th2"] = Dict("E_range" => [1 - lI, 1 + lO], "area_ratio" => (lI + lO) / span)
    @printf("[Th2] E in [%.4f, %.4f]  area ratio %.3f\n", 1 - lI, 1 + lO, (lI + lO) / span)
    open(joinpath(HERE, "result", "template2d_sos.json"), "w") do io
        JSON.print(io, out, 1)
    end
end

main()
