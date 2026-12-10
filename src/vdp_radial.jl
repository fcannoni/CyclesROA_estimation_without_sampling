# Van der Pol oscillator (paper, Sec. 5.2, Eq. (21)), fully in Julia.
#
#   1. limit cycle (RK4), mu = 0.5;
#   2. z = Psi(x): linear normalisation L of the linearisation at 0, then radial map
#      x' -> x'/rho_b(theta', r'), rho_b = Fourier series rho(theta) of the cycle near the
#      cycle and a constant near the origin (C^2 blend). Psi(Gamma) = S^1 up to the Fourier
#      truncation. Inverse in closed form outside the blend, Newton inside;
#   3. TRUE dynamics g(z) (non-polynomial), evaluated pointwise;
#   4. surrogate f~ = (p/2) z C + alpha nu (Lemma 1), least squares, separately for I and O;
#   5. SOS weight h (V_O = C h, V_I = -C h), linear in h; pass 1 maximises eps, pass 2 keeps
#      eps >= target and makes h as flat as possible near the outer boundary (rounder level set);
#   6. unified program (9), eps maximised for the chosen level;
#   7. (two_programs) l_R slightly below min V_R on the circle |z| = s_lim, and one more SOS program per region
#      certifies Omega_{V_R,l_R,R} ⊆ A_R (containment, as the compactness constraint of the paper);
#   8. Theorem 3 on the TRUE dynamics, on a grid (indicative only; the rigorous check is vdp_rigorous.jl).
# All polynomials are in the scaled variable y = z / SIG (region inside the unit disk).
#
# Run:  julia --project=. src/vdp_radial.jl src/vdp_radial_s240_cfg.json s240   (writes src/result/vdp_radial_s240*.json)

using LinearAlgebra, Printf
using JSON
using DynamicPolynomials, SumOfSquares, JuMP, MosekTools
import MultivariatePolynomials as MP

const MU = 0.5
const HERE = @__DIR__

# ---------------------------------------------------------------- cycle -------------
vdp(x1, x2) = (x2, MU * (1 - x1^2) * x2 - x1)

function rk4(x1, x2, dt)
    k1 = vdp(x1, x2)
    k2 = vdp(x1 + dt / 2 * k1[1], x2 + dt / 2 * k1[2])
    k3 = vdp(x1 + dt / 2 * k2[1], x2 + dt / 2 * k2[2])
    k4 = vdp(x1 + dt * k3[1], x2 + dt * k3[2])
    return (x1 + dt / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1]), x2 + dt / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2]))
end

function limit_cycle(; dt = 1e-3, t_transient = 200.0)
    x = (0.1, 0.1)
    for _ in 1:round(Int, t_transient / dt)
        x = rk4(x..., dt)
    end
    # start at an upward crossing of x2 = 0
    while true
        xn = rk4(x..., dt)
        if x[2] < 0 && xn[2] >= 0
            x = xn
            break
        end
        x = xn
    end
    X1 = [x[1]]; X2 = [x[2]]; t = 0.0
    while true
        xn = rk4(x..., dt); t += dt
        if x[2] < 0 && xn[2] >= 0 && t > 1
            break
        end
        x = xn; push!(X1, x[1]); push!(X2, x[2])
    end
    return X1, X2, t
end

# ---------------------------------------------------------------- coordinates ------
struct Coords
    L::Matrix{Float64}; Li::Matrix{Float64}
    c::Vector{Float64}; K::Int
    rbar::Float64; rmin::Float64; r0::Float64; r1::Float64
    ferr::Float64
end

function Coords(X1, X2, K; blend = (0.3, 0.75))
    A = [0.0 1.0; -1.0 MU]
    ev = eigen(A)
    k = argmax(imag.(ev.values)); v = ev.vectors[:, k]
    M = hcat(real(v), imag(v)); M ./= sqrt(abs(det(M)))
    L = inv(M)
    P = L * vcat(X1', X2')
    r = vec(sqrt.(sum(P .^ 2, dims = 1))); th = vec(atan.(P[2, :], P[1, :]))
    B = zeros(length(th), 2K + 1); B[:, 1] .= 1
    for kk in 1:K
        B[:, 2kk] .= cos.(kk .* th); B[:, 2kk + 1] .= sin.(kk .* th)
    end
    c = B \ r
    ferr = maximum(abs.(B * c .- r))
    rmin = minimum(r)
    return Coords(L, M, c, K, c[1], rmin, blend[1] * rmin, blend[2] * rmin, ferr)
end

function rho(co::Coords, t)
    R = co.c[1]; dR = 0.0
    e = cis(t); ek = one(e)
    @inbounds for k in 1:co.K
        ek *= e
        a, b = co.c[2k], co.c[2k + 1]
        R += a * real(ek) + b * imag(ek)
        dR += k * (-a * imag(ek) + b * real(ek))
    end
    return R, dR
end

@inline function smooth_step(co::Coords, r)
    u = (r - co.r0) / (co.r1 - co.r0)
    if u <= 0
        return 0.0, 0.0
    elseif u >= 1
        return 1.0, 0.0
    end
    return u^3 * (10 - 15u + 6u^2), 30u^2 * (1 - u)^2 / (co.r1 - co.r0)
end

@inline function rho_b(co::Coords, R, dR, r)
    S, dS = smooth_step(co, r)
    return co.rbar + (R - co.rbar) * S, dR * S, (R - co.rbar) * dS
end

"r' from s (z radius) and theta: closed form outside the blend, Newton inside."
function r_of_s(co::Coords, s, R, dR)
    s * R >= co.r1 && return s * R
    s * co.rbar <= co.r0 && return s * co.rbar
    r = clamp(s * R, co.r0, co.r1)
    for _ in 1:30
        rb, _, drb = rho_b(co, R, dR, r)
        F = r - s * rb
        r -= F / (1 - s * drb)
        abs(F) < 1e-15 && break
    end
    return r
end

"true dynamics in z at (z1,z2): returns (g1, g2, s, sdot, tdot)."
function gz(co::Coords, z1, z2)
    s = hypot(z1, z2); t = atan(z2, z1)
    R, dR = rho(co, t)
    r = r_of_s(co, s, R, dR)
    xp1, xp2 = r * cos(t), r * sin(t)
    x1 = co.Li[1, 1] * xp1 + co.Li[1, 2] * xp2
    x2 = co.Li[2, 1] * xp1 + co.Li[2, 2] * xp2
    f1, f2 = vdp(x1, x2)
    fp1 = co.L[1, 1] * f1 + co.L[1, 2] * f2
    fp2 = co.L[2, 1] * f1 + co.L[2, 2] * f2
    rdot = (xp1 * fp1 + xp2 * fp2) / r
    tdot = (xp1 * fp2 - xp2 * fp1) / r^2
    rb, drt, drr = rho_b(co, R, dR, r)
    sdot = rdot / rb - r * (drt * tdot + drr * rdot) / rb^2
    return sdot * cos(t) - s * tdot * sin(t), sdot * sin(t) + s * tdot * cos(t), s, sdot, tdot
end

function x_of_z(co::Coords, z1, z2)
    s = hypot(z1, z2); t = atan(z2, z1)
    R, dR = rho(co, t)
    r = r_of_s(co, s, R, dR)
    xp1, xp2 = r * cos(t), r * sin(t)
    return co.Li[1, 1] * xp1 + co.Li[1, 2] * xp2, co.Li[2, 1] * xp1 + co.Li[2, 2] * xp2
end

# ---------------------------------------------------------------- polynomials ------
@polyvar y[1:2]
monos(d) = [y[1]^i * y[2]^(k - i) for k in 0:d for i in k:-1:0]

"fast evaluation of a polynomial at many points via its (exponent, coefficient) list."
function compile(p)
    ts = MP.terms(MP.polynomial(p))
    E = [(MP.degree(MP.monomial(t), y[1]), MP.degree(MP.monomial(t), y[2])) for t in ts]
    C = [Float64(MP.coefficient(t)) for t in ts]
    return E, C
end
const PA = zeros(64); const PB = zeros(64)
"fill the power tables for the point (a, b); then use pv(pc) for every polynomial at that point."
function setpoint!(a, b)
    PA[1] = 1.0; PB[1] = 1.0
    @inbounds for k in 2:64
        PA[k] = PA[k - 1] * a; PB[k] = PB[k - 1] * b
    end
end
function pv(pc)
    E, C = pc
    v = 0.0
    @inbounds for i in eachindex(C)
        v += C[i] * PA[E[i][1] + 1] * PB[E[i][2] + 1]
    end
    return v
end
peval(pc, a, b) = (setpoint!(a, b); pv(pc))

polar_grid(s_lo, s_hi, ns, nt) = [(s, t) for s in range(s_lo, s_hi, length = ns) for t in range(-pi, pi, length = nt + 1)[1:end-1]]

"surrogate fit in y: p ~ q/|z|^2, alpha ~ theta_dot (Sec. IV-A, transverse/tangential split)."
function fit_surrogate(co, SIG, rng, dp, da; ns = 160, nt = 256, gap = 2e-3)
    pts = [(s, t) for (s, t) in polar_grid(rng..., ns, nt) if abs(s - 1) > gap]
    n = length(pts)
    tp = zeros(n); ta = zeros(n); Y = zeros(n, 2)
    for (i, (s, t)) in enumerate(pts)
        z1, z2 = s * cos(t), s * sin(t)
        _, _, ss, sdot, tdot = gz(co, z1, z2)
        tp[i] = 2 * ss * sdot / (ss^2 - 1) / ss^2
        ta[i] = tdot
        Y[i, 1] = z1 / SIG; Y[i, 2] = z2 / SIG
    end
    mp = monos(dp); ma = monos(da)
    Bp = [MP.degree(m, y[1]) for m in mp]; Cp = [MP.degree(m, y[2]) for m in mp]
    Ba = [MP.degree(m, y[1]) for m in ma]; Ca = [MP.degree(m, y[2]) for m in ma]
    Ap = [Y[i, 1]^Bp[j] * Y[i, 2]^Cp[j] for i in 1:n, j in eachindex(mp)]
    Aa = [Y[i, 1]^Ba[j] * Y[i, 2]^Ca[j] for i in 1:n, j in eachindex(ma)]
    cp = Ap \ tp; ca = Aa \ ta
    p = sum(cp .* mp); al = sum(ca .* ma)
    Cy = SIG^2 * (y[1]^2 + y[2]^2) - 1
    f1 = p / 2 * y[1] * Cy - al * y[2]
    f2 = p / 2 * y[2] * Cy + al * y[1]
    return (p = p, alpha = al, f = (f1, f2), err_p = maximum(abs.(Ap * cp .- tp)), err_a = maximum(abs.(Aa * ca .- ta)))
end

# ---------------------------------------------------------------- SOS ---------------
function sosmodel(tol)
    m = SOSModel(Mosek.Optimizer)
    set_silent(m)
    for k in ("MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS", "MSK_DPAR_INTPNT_CO_TOL_REL_GAP")
        set_optimizer_attribute(m, k, tol)
    end
    return m
end

"""weight search. side=+1 (O) / -1 (I). Region (scaled): annulus [ys_in, ys_out] intersected with R.
mode=:eps maximises eps; mode=:flat keeps eps >= eps_tgt and minimises max h on the outer band."""
function weight(fit, side, SIG, s_in, s_out, dh, dsig, hmax; mode = :eps, eps_tgt = 0.0, band = 0.3, tol = 1e-7, dbox = -1)
    Cy = SIG^2 * (y[1]^2 + y[2]^2) - 1
    r2 = y[1]^2 + y[2]^2
    qt = fit.p * SIG^2 * r2
    m = sosmodel(tol)
    @variable(m, eps)
    @variable(m, sh, SOSPoly(monos(dh ÷ 2)))          # h = 1 + SOS  =>  h >= 1 on R^2 by construction
    h = 1 + sh
    Lh = differentiate(h, y[1]) * fit.f[1] + differentiate(h, y[2]) * fit.f[2]
    sm = monos(dsig)
    yi, yo = s_in / SIG, s_out / SIG
    if side > 0
        g1 = Cy; g2 = yo^2 - r2
    else
        g1 = -Cy; g2 = r2 - yi^2
    end
    wfac = SIG^2 * r2
    @variable(m, a1, SOSPoly(sm)); @variable(m, a2, SOSPoly(sm))
    @constraint(m, -eps * wfac - Lh - h * qt - a1 * g1 - a2 * g2 >= 0)
    smb = dbox < 0 ? sm : monos(dbox)                # multipliers of the bound h <= hmax (degree of h suffices)
    @variable(m, c1, SOSPoly(smb)); @variable(m, c2, SOSPoly(smb))
    @constraint(m, hmax - h - c1 * g1 - c2 * g2 >= 0)
    @constraint(m, eps <= 10)
    if mode == :flat
        @variable(m, tt)
        yb = side > 0 ? (s_out - band) / SIG : yi
        @variable(m, d1, SOSPoly(smb)); @variable(m, d2, SOSPoly(smb))
        @constraint(m, tt - h - d1 * (r2 - yb^2) - d2 * (yo^2 - r2) >= 0)
        @constraint(m, eps >= eps_tgt)
        @objective(m, Min, tt)
    else
        @objective(m, Max, eps)
    end
    optimize!(m)
    st = string(termination_status(m))
    return st, value(eps), MP.polynomial(1 + value(sh))
end

"unified program (9), V fixed, level l fixed, eps maximised; s1 = C^2 sigma1."
function unified(fit, V, w, gR, l, d1, d2, SIG; tol = 1e-7)
    Cy = SIG^2 * (y[1]^2 + y[2]^2) - 1
    LfV = differentiate(V, y[1]) * fit.f[1] + differentiate(V, y[2]) * fit.f[2]
    m = sosmodel(tol)
    @variable(m, eps)
    @variable(m, s1, SOSPoly(monos(d1)))
    @variable(m, s2, SOSPoly(monos(d2)))
    @constraint(m, -(eps * w + LfV) + Cy^2 * s1 * (V - l) - s2 * gR >= 0)
    @constraint(m, eps <= 10)
    @objective(m, Max, eps)
    optimize!(m)
    return string(termination_status(m)), value(eps)
end

"""containment Omega_{V,l,R} ⊆ A_R, certified as the compactness constraint (8) of the paper:
gA - tau + s3 (V - l) - s4 gR ∈ SOS, s3, s4 SOS, tau maximised (tau > 0 => strict containment).
gA >= 0 describes the annulus side to be certified (|z| <= s_out for O, |z| >= s_in for I)."""
function containment(V, gA, gR, l, d3, d4; tol = 1e-7)
    m = sosmodel(tol)
    @variable(m, tau)
    @variable(m, s3, SOSPoly(monos(d3)))
    @variable(m, s4, SOSPoly(monos(d4)))
    @constraint(m, gA - tau + s3 * (V - l) - s4 * gR >= 0)
    @constraint(m, tau <= 1)
    @objective(m, Max, tau)
    optimize!(m)
    return string(termination_status(m)), value(tau)
end

"(exponent of y1, exponent of y2, coefficient) of every term, for the rigorous check (vdp_rigorous.jl)."
polydump(p) = [[MP.degree(MP.monomial(t), y[1]), MP.degree(MP.monomial(t), y[2]), Float64(MP.coefficient(t))] for t in MP.terms(MP.polynomial(p))]

# ---------------------------------------------------------------- checks ------------
"level l = min of V on the circle |z| = s_lim; boundary s(theta) of {V <= l} along rays."
function level_and_boundary(Vc, SIG, s_lim; nt = 1440, ns = 3000)
    ts = range(-pi, pi, length = nt + 1)[1:end-1]
    l = minimum(peval(Vc, s_lim * cos(t) / SIG, s_lim * sin(t) / SIG) for t in ts)
    sb = zeros(nt); mono = true
    ss = range(1.0, s_lim, length = ns)
    for (i, t) in enumerate(ts)
        prev = -Inf; found = false
        for s in ss
            v = peval(Vc, s * cos(t) / SIG, s * sin(t) / SIG)
            if !found
                if v < prev - 1e-12
                    mono = false
                end
                if v >= l
                    sb[i] = s; found = true
                end
                prev = v
            end
        end
        found || (sb[i] = s_lim)
    end
    return l, collect(ts), sb, mono
end

"boundary of {V <= level} along rays from the cycle (first crossing), for the tube."
function boundary_at(Vc, SIG, level, s_far; nt = 1440, ns = 40000)
    ts = range(-pi, pi, length = nt + 1)[1:end-1]
    sb = [begin
              ss = range(1.0, s_far, length = ns)
              k = findfirst(s -> peval(Vc, s * cos(t) / SIG, s * sin(t) / SIG) >= level, ss)
              k === nothing ? s_far : ss[k]
          end for t in ts]
    return collect(ts), sb
end

"Theorem 3 on the TRUE dynamics: mu for a given eta, and the resulting tube."
function theorem3(co, fit, V, w, eps, l, side, SIG, s_lim, eta_list; ns = 500, nt = 720)
    Vc = compile(V); wc = compile(w)
    dV1 = compile(differentiate(V, y[1])); dV2 = compile(differentiate(V, y[2]))
    f1c = compile(fit.f[1]); f2c = compile(fit.f[2])
    # radial grid refined geometrically near the cycle (|s-1| from 1e-7), so that the tube T_eta is resolved
    gs(a, b) = exp.(range(log(a), log(b), length = ns))
    s_rng = side > 0 ? 1 .+ gs(1e-7, sqrt(1 + l) + 0.05 - 1) : 1 .- reverse(gs(1e-7, 1 - 1e-3))
    ts = range(-pi, pi, length = nt + 1)[1:end-1]
    mis = Float64[]; gn = Float64[]; ww = Float64[]; vv = Float64[]; sv = Float64[]; Lg = Float64[]; Lf = Float64[]
    LfVc = compile(differentiate(V, y[1]) * fit.f[1] + differentiate(V, y[2]) * fit.f[2])
    for s in s_rng, t in ts
        z1, z2 = s * cos(t), s * sin(t); a, b = z1 / SIG, z2 / SIG
        setpoint!(a, b)
        v = pv(Vc)
        v > l && continue
        g1, g2, = gz(co, z1, z2)
        gy1, gy2 = g1 / SIG, g2 / SIG                      # dynamics in y
        d1, d2 = pv(dV1), pv(dV2)
        push!(mis, abs(d1 * (gy1 - pv(f1c)) + d2 * (gy2 - pv(f2c))))
        push!(gn, hypot(d1, d2)); push!(ww, pv(wc)); push!(vv, v); push!(sv, s)
        push!(Lg, d1 * gy1 + d2 * gy2); push!(Lf, pv(LfVc))
    end
    tcs = range(-pi, pi, length = 8193)[1:end-1]
    eta0 = maximum(abs(gz(co, cos(t), sin(t))[4]) for t in tcs) / SIG   # radial residual on S^1 (y units)
    out = []
    for eta in vcat([eta0], eta_list)
        eta < eta0 && continue
        mu = maximum(max.(mis .- eta .* gn, 0) ./ ww)
        tube = (eps - mu) .* ww .<= eta .* gn
        c = any(tube) ? maximum(vv[tube]) : 0.0
        tube_s = any(tube) ? maximum(abs.(sv[tube] .- 1)) : 0.0
        outside = vv .> c
        ok_direct = any(outside) && all(Lg[outside] .< 0)
        push!(out, Dict("eta" => eta, "mu" => mu, "ok" => mu < eps && c < l, "c" => c,
                        "tube_s" => tube_s, "direct_decrease_outside_tube" => ok_direct))
    end
    surrogate_margin = maximum(Lf ./ ww)          # should be <= -eps if the SOS certificate is exact
    for d in out
        d["surrogate_max_LfV_over_w"] = surrogate_margin
        d["true_max_LgV_over_w_outside_tube"] = any(vv .> d["c"]) ? maximum((Lg ./ ww)[vv .> d["c"]]) : NaN
    end
    return eta0, out
end

shoelace(x, y) = 0.5 * abs(sum(x .* circshift(y, -1) .- y .* circshift(x, -1)))

# ---------------------------------------------------------------- pipeline ---------
const DEFAULT = Dict(
    "K" => 32, "s_in" => 0.05, "s_out" => 2.3, "tube_target" => 1e-3, "tol" => 1e-7, "two_programs" => true,
    "I" => Dict("rng" => [0.03, 1.3], "dp" => 12, "da" => 10, "dh" => 6, "hmax" => 3.0, "flat" => false, "d1" => 7, "dsig" => 9, "dbox" => 2),
    "O" => Dict("rng" => [1.0, 2.6], "dp" => 14, "da" => 12, "dh" => 6, "hmax" => 4.0, "flat" => false, "d1" => 7, "SIG" => 1.0, "dsig" => 10, "dbox" => 2),
)

function run(cfg = DEFAULT; verbose = true)
    log(a...) = verbose && println(a...)
    T = Dict{String, Float64}()
    tol = cfg["tol"]
    t0 = time()
    X1, X2, period = limit_cycle()
    co = Coords(X1, X2, cfg["K"])
    T["cycle_and_map"] = time() - t0
    log(@sprintf("period %.6f, Fourier order %d (max err %.1e)", period, cfg["K"], co.ferr))
    res = Dict{String, Any}("period" => period, "fourier_err" => co.ferr, "cfg" => cfg)
    curves = Dict{String, Any}()
    T["fit"] = 0.0; T["sos"] = 0.0; T["check"] = 0.0; nsos = 0
    for (name, side) in (("I", -1), ("O", +1))
        c = cfg[name]
        SIG = get(c, "SIG", c["rng"][2])                   # scaling of the variables (y = z / SIG)
        Cy = SIG^2 * (y[1]^2 + y[2]^2) - 1
        r2z = SIG^2 * (y[1]^2 + y[2]^2)
        t0 = time()
        fit = fit_surrogate(co, SIG, Tuple(c["rng"]), c["dp"], c["da"])
        T["fit"] += time() - t0
        dsig = get(c, "dsig", (c["dh"] + c["dp"] + 2) ÷ 2 + 1)
        t0 = time()
        st1, e1, h = weight(fit, side, SIG, cfg["s_in"], cfg["s_out"], c["dh"], dsig, c["hmax"]; tol = tol, dbox = get(c, "dbox", -1))
        nsos += 1
        T["sos"] += time() - t0
        V = side * Cy * h; w = side * Cy * r2z
        s_lim = side > 0 ? cfg["s_out"] : cfg["s_in"]
        # Theorem 3 with pass-1 weight to obtain mu, then (O) flatten h keeping eps >= factor * mu
        t0 = time()
        l, ts, sb, mono = level_and_boundary(compile(V), SIG, s_lim)
        T["check"] += time() - t0
        if get(c, "flat", false)
            t0 = time()
            _, th3 = theorem3(co, fit, V, w, e1, l, side, SIG, s_lim, [cfg["tube_target"]]; ns = 300, nt = 480)
            mu1 = minimum(d["mu"] for d in th3)
            st1, e1, h = weight(fit, side, SIG, cfg["s_in"], cfg["s_out"], c["dh"], dsig, c["hmax"];
                                mode = :flat, eps_tgt = min(c["eps_factor"] * mu1, 0.9 * e1), tol = tol)
            nsos += 1
            T["sos"] += time() - t0
            V = side * Cy * h
            l, ts, sb, mono = level_and_boundary(compile(V), SIG, s_lim)
        end
        # unified program on the sublevel set
        degL = MP.maxdegree(differentiate(V, y[1]) * fit.f[1])
        d1 = get(c, "d1", max(1, (degL - MP.maxdegree(V) - 4) ÷ 2 + 2)); d2 = (degL + 1) ÷ 2
        l0 = l; st3, tau = "not solved", NaN
        if get(cfg, "two_programs", false)
            # the weight search is the certificate (decrease on the annulus A_R); l_R is set slightly below the
            # minimum of V_R on the circle |z| = s_lim, and one more SOS program certifies Omega_{V_R,l_R,R} ⊆ A_R
            l = (1 - get(cfg, "l_margin", 1e-4)) * l0
            ts, sb = boundary_at(compile(V), SIG, l, s_lim)
            r2 = y[1]^2 + y[2]^2
            gA = side > 0 ? (s_lim / SIG)^2 - r2 : r2 - (s_lim / SIG)^2
            t0 = time()
            st3, tau = containment(V, gA, side * Cy, l, get(c, "d3", 2), get(c, "d4", 5); tol = tol)
            nsos += 1
            T["sos"] += time() - t0
            (st3 == "OPTIMAL" && tau > 0) || @warn "containment Omega ⊆ A_$name NOT certified" st3 tau
            st2, eps = "not solved (weight search is the certificate)", e1
        else
            t0 = time()
            st2, eps = unified(fit, V, w, side * Cy, l, d1, d2, SIG; tol = tol)
            nsos += 1
            T["sos"] += time() - t0
        end
        # pointwise check of the surrogate certificate on the annulus where it is claimed
        t0 = time()
        LfVc = compile(differentiate(V, y[1]) * fit.f[1] + differentiate(V, y[2]) * fit.f[2]); wcc = compile(w)
        ann = side > 0 ? range(1.0005, cfg["s_out"], length = 400) : range(cfg["s_in"], 0.9995, length = 400)
        ann_max = maximum(begin setpoint!(s * cos(t) / SIG, s * sin(t) / SIG); pv(LfVc) / pv(wcc) end
                          for s in ann, t in range(-pi, pi, length = 721)[1:end-1])
        T["check"] += time() - t0
        t0 = time()
        eta0, th3 = theorem3(co, fit, V, w, eps, l, side, SIG, s_lim,
                             [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3])
        T["check"] += time() - t0
        best = nothing
        for d in th3
            if d["ok"] && d["direct_decrease_outside_tube"] && ann_max < 0 && d["tube_s"] <= cfg["tube_target"] && (best === nothing || d["tube_s"] < best["tube_s"])   # smallest certified tube
                best = d
            end
        end
        log(@sprintf("[%s] fit err p %.3f a %.3f | weight %s eps %.4f | annulus max L_fV/w %.4f | l = %.4f mono %s | containment %s tau %.2e | unified: %s | eps = %.4f",
                     name, fit.err_p, fit.err_a, st1, e1, ann_max, l, mono, st3, tau, st2, eps))
        for d in th3
            log(@sprintf("      eta %.1e: mu %.4f ok %s tube |s-1| <= %.2e | direct check: %s (max L_gV/w %.3f) | surrogate max L_fV/w %.3f",
                         d["eta"], d["mu"], d["ok"], d["tube_s"], d["direct_decrease_outside_tube"], d["true_max_LgV_over_w_outside_tube"], d["surrogate_max_LfV_over_w"]))
        end
        res[name] = Dict("status" => [st1, st2], "eps" => eps, "annulus_max_LfV_over_w" => ann_max, "l" => l, "monotone" => mono, "eta0" => eta0,
                         "theorem3" => th3, "chosen" => best, "fit_err_p" => fit.err_p, "fit_err_alpha" => fit.err_a,
                         "deg_f" => MP.maxdegree(fit.f[1]), "deg_V" => MP.maxdegree(V), "h" => string(h),
                         "l_circle_min" => l0, "containment" => [st3, tau], "side" => side, "SIG" => SIG, "s_lim" => s_lim,
                         "poly" => Dict("p" => polydump(fit.p), "alpha" => polydump(fit.alpha), "h" => polydump(h)))
        xb = [x_of_z(co, s * cos(t), s * sin(t)) for (s, t) in zip(sb, ts)]
        curves[name] = Dict("x1" => first.(xb), "x2" => last.(xb), "s" => sb, "t" => ts, "SIG" => SIG)
        if best !== nothing && best["c"] > 0
            tt, st = boundary_at(compile(V), SIG, best["c"], side > 0 ? cfg["s_out"] : 1e-3)
            xt = [x_of_z(co, s * cos(t), s * sin(t)) for (s, t) in zip(st, tt)]
            curves[name]["tube_x1"] = first.(xt); curves[name]["tube_x2"] = last.(xt)
        end
    end
    xi, xo = curves["I"], curves["O"]
    res["area_x"] = shoelace(xo["x1"], xo["x2"]) - shoelace(xi["x1"], xi["x2"])
    tc = range(-pi, pi, length = 2049)[1:end-1]
    xc = [x_of_z(co, cos(t), sin(t)) for t in tc]
    curves["cycle"] = Dict("x1" => first.(xc), "x2" => last.(xc))
    curves["cycle_sim"] = Dict("x1" => X1[1:5:end], "x2" => X2[1:5:end])
    res["n_sos"] = nsos
    # data that define Psi (x' = M^{-1} x, radial map with the Fourier radius and its blend), for vdp_rigorous.jl
    res["coords"] = Dict("M" => co.Li, "L" => co.L, "c" => co.c, "K" => co.K, "rbar" => co.rbar, "rmin" => co.rmin,
                         "r0" => co.r0, "r1" => co.r1, "beta" => MU)
    T["total"] = T["cycle_and_map"] + T["fit"] + T["sos"]          # the a-posteriori check is reported separately
    res["times"] = T
    log(@sprintf("area %.2f | SOS programs %d | times: map %.2f s, fit %.2f s, SOS %.2f s, total %.2f s (a-posteriori check %.2f s, not included)",
                 res["area_x"], nsos, T["cycle_and_map"], T["fit"], T["sos"], T["total"], T["check"]))
    return res, curves
end

"trajectories of the TRUE z-dynamics and of the surrogate from the same initial condition (Fig. 3 of the paper)."
function trajectories(cfg; ics = ((0.0, 0.6), (0.0, -4.1)), Tend = 20.0, dt = 1e-3)
    X1, X2, _ = limit_cycle()
    co = Coords(X1, X2, cfg["K"])
    out = []
    for x0 in ics
        # side of the initial condition decides which surrogate is used
        A = co.L * [x0[1], x0[2]]
        r = hypot(A...); t = atan(A[2], A[1]); R, dR = rho(co, t)
        rb, = rho_b(co, R, dR, r); s0 = r / rb
        name = s0 < 1 ? "I" : "O"; c = cfg[name]
        SIG = get(c, "SIG", c["rng"][2])
        fit = fit_surrogate(co, SIG, Tuple(c["rng"]), c["dp"], c["da"])
        f1c, f2c = compile(fit.f[1]), compile(fit.f[2])
        sur(z1, z2) = (setpoint!(z1 / SIG, z2 / SIG); (SIG * pv(f1c), SIG * pv(f2c)))
        tru(z1, z2) = gz(co, z1, z2)[1:2]
        z0 = (s0 * cos(t), s0 * sin(t))
        traj = Dict{String, Any}("side" => name, "x0" => collect(x0), "z0" => collect(z0))
        for (lab, F) in (("true", tru), ("surrogate", sur))
            z = z0; Z1 = [z[1]]; Z2 = [z[2]]
            for k in 1:round(Int, Tend / dt)
                k1 = F(z...); k2 = F((z .+ dt / 2 .* k1)...); k3 = F((z .+ dt / 2 .* k2)...); k4 = F((z .+ dt .* k3)...)
                z = z .+ dt / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
                if k % 10 == 0
                    push!(Z1, z[1]); push!(Z2, z[2])
                end
            end
            xs = [x_of_z(co, a, b) for (a, b) in zip(Z1, Z2)]
            traj[lab] = Dict("z1" => Z1, "z2" => Z2, "x1" => first.(xs), "x2" => last.(xs))
        end
        push!(out, traj)
    end
    tc = range(-pi, pi, length = 1025)
    xc = [x_of_z(co, cos(t), sin(t)) for t in tc]
    return Dict("trajectories" => out, "cycle_x" => [first.(xc), last.(xc)], "cycle_z" => [cos.(tc), sin.(tc)])
end

function main()
    cfg = DEFAULT
    if length(ARGS) > 0
        cfg = merge(DEFAULT, JSON.parsefile(ARGS[1]))
    end
    tag = length(ARGS) > 1 ? ARGS[2] : "default"
    println("warm-up (compilation) ...")
    run(cfg; verbose = false)
    res, curves = run(cfg)
    mkpath(joinpath(HERE, "result"))
    open(joinpath(HERE, "result", "vdp_radial_$(tag).json"), "w") do io
        JSON.print(io, Dict("results" => res, "curves" => curves))
    end
    println("saved result/vdp_radial_$(tag).json")
    open(joinpath(HERE, "result", "vdp_radial_$(tag)_traj.json"), "w") do io
        JSON.print(io, trajectories(cfg))
    end
    println("saved result/vdp_radial_$(tag)_traj.json")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
