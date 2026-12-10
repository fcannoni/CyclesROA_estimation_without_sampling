# ROA estimation for the 3D NON-PLANAR template (paper, Sec. 5.1, Eq. (20), n = 3).
#
# Normalized coordinates u_i = x_i / a_i  (E = |u|^2, true ROA = {r_in < |u| < r_out} \ Z).
#   C = E - 1,   D = u3 E - c H(u1,u2),   C_vec = (C, D).
#
# Stage 1  Theorem 1 / program (9) with R = R^3:  V = C_vec' M C_vec, M constant, bisection on l.
# Stage 2  Theorem 2 / program (9): V_I = -C + m D^2 on I = {C <= 0},
#                                               V_O =  C + m D^2 on O = {C >= 0}.
# Multipliers that must vanish on Gamma (property (i)):  s1 = sigma' Q sigma, sigma = C_vec (x) monomials.
#
# Run: julia --project=. src/template3d_sos.jl [stage]

using LinearAlgebra, Printf, Random
using JSON
using DynamicPolynomials, SumOfSquares, JuMP, MosekTools
import MultivariatePolynomials as MP

const HERE = @__DIR__
const A = [2.0, 1.0, 1.5]
const RIN, ROUT = 0.5, 1.5
const KAP, GAM, OM, CC = 1.0, 1.0, 1.0, 0.5
const VOL_TRUE_U = 4pi / 3 * (ROUT^3 - RIN^3)           # true ROA volume in u (x: times prod(A))

@polyvar x[1:3]
@polyvar u[1:3]

cross3(a, b) = [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]

function build()
    Ex = sum(x[i]^2 / A[i]^2 for i in 1:3)
    v1, v2 = x[1] / A[1], x[2] / A[2]
    Dx = x[3] / A[3] * Ex - CC * (v1^3 - 3v1 * v2^2)
    p = KAP * (Ex / RIN^2 - 1) * (Ex - 1) * (Ex / ROUT^2 - 1)
    gE = [differentiate(Ex, xi) for xi in x]
    gD = [differentiate(Dx, xi) for xi in x]
    nu = cross3(gE, gD)
    fx = p .* x .+ OM .* nu .+ (GAM * Dx) .* cross3(gE, nu)
    fu = [MP.polynomial(subs(fx[i], x => A .* u) / A[i]) for i in 1:3]
    E = sum(u .^ 2)
    D = u[3] * E - CC * (u[1]^3 - 3u[1] * u[2]^2)
    return (f = fu, E = E, C = E - 1, D = D)
end

lie(V, f) = sum(differentiate(V, u[i]) * f[i] for i in 1:3)

# ------------------------------------------------------------------ fast evaluation ----
struct CPoly
    ex::Matrix{Int}
    c::Vector{Float64}
end
function CPoly(p)
    p = MP.polynomial(p)
    ts = collect(MP.terms(p))
    ex = [MP.degree(MP.monomial(t), u[j]) for t in ts, j in 1:3]
    return CPoly(ex, [Float64(MP.coefficient(t)) for t in ts])
end
"evaluate at the columns of P (3 x N)"
function (q::CPoly)(P::AbstractMatrix)
    N = size(P, 2)
    dmax = maximum(q.ex; init = 0)
    pw = [ones(N) for _ in 1:3, _ in 0:dmax]
    for j in 1:3, k in 1:dmax
        pw[j, k + 1] = pw[j, k] .* view(P, j, :)
    end
    out = zeros(N)
    for t in eachindex(q.c)
        out .+= q.c[t] .* pw[1, q.ex[t, 1] + 1] .* pw[2, q.ex[t, 2] + 1] .* pw[3, q.ex[t, 3] + 1]
    end
    return out
end

const RNG = MersenneTwister(1)
const NMC = 2_000_000
const PMC = ROUT .* (2 .* rand(RNG, 3, NMC) .- 1)          # uniform in the box [-ROUT, ROUT]^3
const VOL_BOX = (2ROUT)^3

"serialize a polynomial in u: exponents (nterms x 3), coefficients, and a readable string"
function polyjson(p)
    q = CPoly(p)
    return Dict("vars" => ["u1", "u2", "u3"], "exps" => [q.ex[i, :] for i in 1:size(q.ex, 1)],
                "coeffs" => q.c, "str" => string(MP.polynomial(p)))
end

# ------------------------------------------------------------------ SOS --------------------
function sosmodel(; tol = 1e-8)
    m = SOSModel(Mosek.Optimizer)
    set_silent(m)
    for k in ("MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS", "MSK_DPAR_INTPNT_CO_TOL_REL_GAP")
        set_optimizer_attribute(m, k, tol)
    end
    return m
end

"PSD-Gram multiplier vanishing on Gamma: sigma' Q sigma, sigma = C_vec (x) monomials(u, 0:k)."
function gamma_multiplier(m, Cv, k)
    mons = monomials(u, 0:k)
    sig = vcat([c .* mons for c in Cv]...)
    N = length(sig)
    Q = @variable(m, [1:N, 1:N], PSD)
    return sum(Q[i, j] * sig[i] * sig[j] for i in 1:N, j in 1:N), Q
end

"""Unified program for a fixed V and level l: maximise eps subject to
   -(eps w + LfV) + s1 (V - l) - s2 g in SOS   (s2 = 0 if g === nothing)
   rho2 - |u|^2 + s3 (V - l) in SOS            (only if compact == true)"""
function unified(S, V, w, l; g = nothing, k = 1, d2 = 0, compact = true, k3 = 2, rho2 = 4.0, tol = TOL)
    m = sosmodel(; tol)
    LfV = lie(V, S.f)
    s1, Q1 = gamma_multiplier(m, [S.C, S.D], k)
    @variable(m, eps)
    expr = -(eps * w + LfV) + s1 * (V - l)
    s2 = nothing
    if g !== nothing
        @variable(m, s2, SOSPoly(monomials(u, 0:d2)))
        expr = expr - s2 * g
    end
    cmain = @constraint(m, expr >= 0)
    c3 = nothing
    if compact
        @variable(m, s3, SOSPoly(monomials(u, 0:k3)))
        c3 = @constraint(m, rho2 - sum(u .^ 2) + s3 * (V - l) >= 0)
    end
    @constraint(m, eps <= 1)
    @objective(m, Max, eps)
    t = @elapsed optimize!(m)
    st = string(termination_status(m))
    ok = st == "OPTIMAL" && string(primal_status(m)) == "FEASIBLE_POINT"
    e = ok ? value(eps) : -Inf
    diag = ok ? diagnostics(cmain, expr, Q1, s2, c3) : nothing
    return st, e, t, diag
end

"numerical quality of an accepted certificate: min eigenvalues of the Gram matrices, coefficient residual"
function diagnostics(cmain, expr, Q1, s2, c3)
    G = gram_matrix(cmain)
    ev = MP.map_coefficients(JuMP.value, expr)
    res = MP.coefficients(MP.polynomial(ev - MP.polynomial(G)))
    d = Dict{String, Any}("main_gram_size" => size(G.Q, 1),
                          "main_gram_eigmin" => eigmin(Symmetric(Matrix(G.Q))),
                          "main_gram_eigmax" => eigmax(Symmetric(Matrix(G.Q))),
                          "main_residual_inf" => isempty(res) ? 0.0 : maximum(abs.(res)),
                          "s1_gram_eigmin" => eigmin(Symmetric(value.(Q1))))
    if s2 !== nothing
        d["s2_gram_eigmin"] = eigmin(Symmetric(Matrix(value(s2).Q)))
    end
    if c3 !== nothing
        d["compact_gram_eigmin"] = eigmin(Symmetric(Matrix(gram_matrix(c3).Q)))
    end
    return d
end

const EPS_MIN = 1e-4
const TOL = 1e-7

"bisection on l: largest l whose program is solved to OPTIMAL with eps* >= EPS_MIN (SLOW_PROGRESS = infeasible)"
function bisect(S, V, w, lhi; nit = 14, kw...)
    lo, hi = 0.0, lhi
    tsos = 0.0; nsos = 0; best = (st = "", eps = -Inf, diag = nothing)
    log = []
    for _ in 1:nit
        l = (lo + hi) / 2
        st, e, t, dg = unified(S, V, w, l; kw...)
        tsos += t; nsos += 1
        push!(log, Dict("l" => l, "status" => st, "eps" => e, "t" => t))
        if e >= EPS_MIN
            lo = l; best = (st = st, eps = e, diag = dg)
        else
            hi = l
        end
    end
    return lo, merge(best, (log = log,)), tsos, nsos
end

"pointwise check of L_fV < 0 on {V <= l} \\ Gamma (restricted to region mask), and MC volume fraction"
function check(S, V, l; region = nothing)
    Vc = CPoly(V)(PMC)
    mask = Vc .<= l
    if region !== nothing
        mask .&= region
    end
    Lc = CPoly(lie(V, S.f))(PMC[:, mask])
    wc = CPoly(S.C^2 + S.D^2)(PMC[:, mask])
    far = wc .> 1e-6
    Ec = vec(sum(PMC[:, mask] .^ 2, dims = 1))
    return (vol_ratio = count(mask) / NMC * VOL_BOX / VOL_TRUE_U,
            max_LfV = isempty(Lc[far]) ? NaN : maximum(Lc[far]),
            n_in = count(mask),
            E_range = isempty(Ec) ? [NaN, NaN] : [minimum(Ec), maximum(Ec)])
end

# ------------------------------------------------------------------ stages -----------------
function stage1(S; k = 1)
    res = []
    w = S.C^2 + S.D^2
    for (m22, rho) in [(0.3, 0.0), (1.0, 0.0), (0.1, 0.0), (3.0, 0.0), (0.3, 0.3), (0.3, -0.3), (1.0, 0.5), (1.0, -0.5)]
        m12 = rho * sqrt(m22)
        V = S.C^2 + 2m12 * S.C * S.D + m22 * S.D^2
        lhi = min(m22, 1.0)                     # poles: V = m22 (C = 0, D = +-1)
        l, best, t, n = bisect(S, V, w, lhi; k = k)
        ck = check(S, V, l)
        r = Dict("M" => [1.0 m12; m12 m22], "V" => polyjson(V), "l" => l, "eps" => best.eps, "status" => best.st,
                 "t_sos" => t, "n_sos" => n, "check" => ck, "diag" => best.diag, "bisection" => best.log)
        @printf("[Th1 k=%d] m22=%.2f m12=%+.3f  l*=%.4f eps=%.2e  vol ratio=%.3f  max LfV=%.2e  (%.1fs, %d SDP)\n",
                k, m22, m12, l, best.eps, ck.vol_ratio, ck.max_LfV, t, n)
        flush(stdout)
        push!(res, r)
    end
    return res
end

function stage2(S; k = 1)
    res = []
    for m in [0.03, 0.1, 0.3, 1.0, 3.0]
        out = Dict{String, Any}("m" => m)
        for side in (:I, :O)
            sg = side == :I ? -1 : 1
            V = sg * S.C + m * S.D^2
            w = sg * S.C + S.D^2
            g = sg * S.C
            l, best, t, n = bisect(S, V, w, side == :I ? min(m, 1 - RIN^2) : m; g = g, k = k, d2 = 5 + k,
                                   compact = side == :O)
            Cc = CPoly(S.C)(PMC)
            ck = check(S, V, l; region = sg .* Cc .>= 0)
            out[string(side)] = Dict("V" => polyjson(V), "w" => polyjson(w), "g" => polyjson(g), "l" => l, "eps" => best.eps, "status" => best.st, "t_sos" => t, "n_sos" => n, "check" => ck,
                                         "diag" => best.diag, "bisection" => best.log)
            @printf("[Th2 %s k=%d] m=%.2f  l*=%.4f eps=%.2e  vol ratio(part)=%.3f max LfV=%.2e E=[%.3f,%.3f] (%.1fs)\n",
                    side, k, m, l, best.eps, ck.vol_ratio, ck.max_LfV, ck.E_range..., t)
            flush(stdout)
        end
        out["vol_ratio"] = out["I"]["check"].vol_ratio + out["O"]["check"].vol_ratio
        @printf("   -> total vol ratio %.3f\n", out["vol_ratio"]); flush(stdout)
        push!(res, out)
    end
    return res
end

function main()
    stage = length(ARGS) > 0 ? ARGS[1] : "all"
    S = build()
    @printf("deg f = %d, terms = %s\n", maximum(MP.maxdegree.(S.f)), string(length.(MP.terms.(S.f))))
    out = Dict{String, Any}("f" => [polyjson(fi) for fi in S.f], "C" => polyjson(S.C), "D" => polyjson(S.D),
                            "note" => "all polynomials in normalized coordinates u_i = x_i / a_i",
                            "params" => Dict("a" => A, "r_in" => RIN, "r_out" => ROUT, "kappa" => KAP,
                                             "gamma" => GAM, "omega" => OM, "c" => CC, "eps_min" => EPS_MIN,
                                             "vol_true_x" => VOL_TRUE_U * prod(A), "mosek_tol" => TOL,
                                             "acceptance" => "status OPTIMAL and eps >= eps_min"))
    if stage in ("1", "all")
        out["stage1"] = stage1(S)
    end
    if stage in ("2", "all")
        out["stage2"] = stage2(S)
    end
    mkpath(joinpath(HERE, "result"))
    open(joinpath(HERE, "result", "template3d_sos_stage$(stage).json"), "w") do io
        JSON.print(io, out, 1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
