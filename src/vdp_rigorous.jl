# Rigorous check of Theorem 3 (paper, Sec. 4.4, Eq. (18)) for the van der Pol example (paper, Sec. 5.2),
# by interval arithmetic. Reads result/vdp_radial_<tag>.json (polynomials and map exported by vdp_radial.jl).
#
# For R in {I, O}: V_R = side*C*h_R, w_R = side*C*|z|^2, C = |z|^2 - 1 (side = -1 for I, +1 for O), surrogate
# f~_R = (p/2) C y + alpha J y in y = z/SIG. With outward-rounded interval arithmetic (IntervalArithmetic.jl) and
# adaptive bisection, it proves
#     |J_V(z) (f_z(z) - f~(z))| <= mu_R w_R(z) + eta ||J_V(z)||    for all z in Omega_R = {z in R | V_R(z) <= l_R},
# where f_z is the TRUE van der Pol vector field in z = Psi(x) (not polynomial), and it bounds
#     c_R = max V_R on T_{eta,R} = {z in Omega_R | (eps_R - mu_R) w_R(z) <= eta ||J_V(z)||}
# and the width of the tube. It also proves that Psi is a diffeomorphism (r -> s strictly increasing on every ray).
#
# Polar coordinates z = s (cos θ, sin θ); x' = M^{-1} x = r (cos θ, sin θ); s = r / rho_b(θ, r); rho_b = R(θ)
# (Fourier series) for r >= r1. For s >= 0.75 (hence r >= r1) the true dynamics is explicit:
#     s' = c1(θ) s + c3(θ) s^3,   θ' = t0(θ) + t2(θ) s^2.
# With u = s - 1 and e(θ) = c1 + c3 (radial velocity on S^1), the mismatch is exactly m = a + u B with a = V_s e,
# and (18) reads |a + u B| <= mu side u q + eta ||J_V||, q = (s+1) s^2: affine in u, so u is kept as an
# independent interval and the coefficients a, B, q, ||J_V|| are enclosed by mean-value forms (no 0/0 at the cycle).
# For s < 0.75 (inner region only, where rho is blended into its mean) (18) is checked directly in (r, θ).
#
# The SOS certificates are re-proved with intervals too (check_sos): the surrogate decrease (paper, Eq. (17))
# with eps_R on Omega_R, h_R > 0 on the annulus A_R, and V_R > l_R on R minus A_R (Omega_R ⊆ A_R, compact).
#
# Far from the cycle (|y_i| > 1.1) the polynomials are re-expanded around the centre of each box (exact Taylor shift in
# interval arithmetic) and evaluated in the offsets: same polynomials, much tighter enclosures, far fewer boxes.
#
# Run:  julia -t auto --project=. src/vdp_rigorous.jl s240 [mu_I mu_O eps_I eps_O eta [regions]]
#       values of the certificate in src/result: s240 0.76 0.337 0.98 0.34 5.4e-5   (regions: IO (default), I or O)

using IntervalArithmetic, ForwardDiff, JSON, Printf, LinearAlgebra
const Iv = Interval{Float64}
ival(x) = interval(x)
ival(a, b) = interval(a, b)

const HERE = @__DIR__
const TAG = length(ARGS) > 0 ? ARGS[1] : "s240"
const RES = JSON.parsefile(joinpath(HERE, "result", "vdp_radial_$(TAG).json"))["results"]
const CO = RES["coords"]
const Mf = Float64.(reduce(hcat, CO["M"]))            # JSON stores matrices by columns
const M11, M12, M21, M22 = ival(Mf[1, 1]), ival(Mf[1, 2]), ival(Mf[2, 1]), ival(Mf[2, 2])
const DETM = M11 * M22 - M12 * M21
const L11, L12, L21, L22 = M22 / DETM, -M12 / DETM, -M21 / DETM, M11 / DETM     # enclosure of the exact M^{-1}
const FC = Float64.(CO["c"]); const KF = Int(CO["K"])
const BETA = ival(Float64(CO["beta"]))
const RBAR = ival(Float64(CO["rbar"])); const R0 = Float64(CO["r0"]); const R1 = Float64(CO["r1"])
const DR = ival(R1) - ival(R0)

# ------------------------------------------------------------------ polynomials ------------------------------
struct Poly
    i::Vector{Int}; j::Vector{Int}; c::Vector{Iv}; n1::Int; n2::Int
end
Poly(i, j, c) = Poly(i, j, c, maximum(i; init = 0), maximum(j; init = 0))
Poly(L::Vector) = Poly([Int(t[1]) for t in L], [Int(t[2]) for t in L], [ival(Float64(t[3])) for t in L])
dy1(p::Poly) = (k = findall(>(0), p.i); Poly(p.i[k] .- 1, p.j[k], p.c[k] .* p.i[k]))   # exact up to outward rounding
dy2(p::Poly) = (k = findall(>(0), p.j); Poly(p.i[k], p.j[k] .- 1, p.c[k] .* p.j[k]))

function powers(y, n)
    P = Vector{typeof(y)}(undef, n + 1)
    P[1] = one(y)
    for k in 1:n
        P[k + 1] = y^k                       # tight for even powers of intervals that contain 0
    end
    return P
end
function peval(p::Poly, P1, P2)
    v = zero(P1[1] * P2[1])
    @inbounds for t in eachindex(p.c)
        v += p.c[t] * (P1[p.i[t] + 1] * P2[p.j[t] + 1])
    end
    return v
end

struct Region
    name::String; side::Int; SIG::Iv; l::Float64
    p::Poly; a::Poly; h::Poly; h1::Poly; h2::Poly; n::Int
end
function Region(name)
    d = RES[name]; P = d["poly"]
    h = Poly(P["h"]); p = Poly(P["p"]); a = Poly(P["alpha"]); h1 = dy1(h); h2 = dy2(h)
    n = maximum((p.n1, p.n2, a.n1, a.n2, h.n1, h.n2))
    Region(name, Int(d["side"]), ival(Float64(d["SIG"])), Float64(d["l"]), p, a, h, h1, h2, n)
end

# ------------------------------------------------------------------ map and true dynamics -------------------
"Fourier radius R(θ) and R'(θ)."
function Rfun(θ)
    R = FC[1] + zero(θ); dR = zero(θ)
    for k in 1:KF
        kθ = k * θ
        ck = cos(kθ); sk = sin(kθ)
        R += FC[2k] * ck + FC[2k + 1] * sk
        dR += k * (FC[2k + 1] * ck - FC[2k] * sk)
    end
    return R, dR
end

"van der Pol in x' polar coordinates: r' = r ub + r^3 ud, θ' = upb + r^2 upd (x = M x', x' = r (cos θ, sin θ))."
function vdp_polar(θ)
    c = cos(θ); sn = sin(θ)
    a1 = M11 * c + M12 * sn; a2 = M21 * c + M22 * sn                    # a = M u
    Aa1 = a2; Aa2 = -a1 + BETA * a2                                      # linear part [0 1; -1 beta] a
    b1 = L11 * Aa1 + L12 * Aa2; b2 = L21 * Aa1 + L22 * Aa2               # b = M^{-1} A a
    qd = -BETA * (a1 * a1) * a2                                          # cubic part (0, -beta a1^2 a2)
    d1 = L12 * qd; d2 = L22 * qd
    ub = c * b1 + sn * b2; upb = -sn * b1 + c * b2
    ud = c * d1 + sn * d2; upd = -sn * d1 + c * d2
    return ub, upb, ud, upd
end

"explicit true dynamics for s >= 0.75: s' = c1 s + c3 s^3, θ' = t0 + t2 s^2."
function true_coeffs(θ)
    R, dR = Rfun(θ)
    ub, upb, ud, upd = vdp_polar(θ)
    c1 = ub - dR / R * upb
    c3 = R * R * ud - R * dR * upd
    return c1, c3, upb, R * R * upd
end

"""coefficient matrix (interval) of p(c + d) in powers of d = (d1, d2): exact Taylor shift in interval arithmetic."""
function shift_coeffs(p::Poly, c1::Float64, c2::Float64, n::Int)
    Q = fill(ival(0.0), n + 1, n + 1)
    for t in eachindex(p.c)
        Q[p.i[t] + 1, p.j[t] + 1] += p.c[t]
    end
    C1, C2 = ival(c1), ival(c2)
    for j in 1:n + 1, k in 0:n - 1, i in n - 1:-1:k        # shift in d1 (repeated Horner), column by column
        Q[i + 1, j] += C1 * Q[i + 2, j]
    end
    for i in 1:n + 1, k in 0:n - 1, j in n - 1:-1:k        # shift in d2, row by row
        Q[i, j + 1] += C2 * Q[i, j + 2]
    end
    return Q
end

"p(y) evaluated as sum_ab Q[a,b] d1^a d2^b, d = y - c, a + b <= deg (tight when the box of y is small and far from 0)."
function peval_shift(Q, D1, D2, deg)
    n = size(Q, 1) - 1
    v = zero(D1[1] * D2[1])
    @inbounds for a in 0:min(n, deg), b in 0:min(n, deg - a)
        v += Q[a + 1, b + 1] * (D1[a + 1] * D2[b + 1])
    end
    return v
end

_center(y::Iv) = mid(y)
_center(y::ForwardDiff.Dual) = mid(ForwardDiff.value(y))
_far(y::Iv) = diam(y) > 0 && mag(y) > SHIFT_R
_far(y::ForwardDiff.Dual) = _far(ForwardDiff.value(y))
_far(y) = false
const SHIFT_R = 1.1      # use the centred (Taylor-shifted) evaluation when |y_i| may exceed this value

"h, ∂h/∂s, (∂h/∂θ)/s, p, alpha at z = s (cos θ, sin θ)."
function polyparts(rg::Region, s, θ)
    c = cos(θ); sn = sin(θ)
    y1 = s * c / rg.SIG; y2 = s * sn / rg.SIG
    if _far(y1) || _far(y2)
        c1, c2 = _center(y1), _center(y2)
        D1 = powers(y1 - c1, rg.n); D2 = powers(y2 - c2, rg.n)
        ev(q) = peval_shift(shift_coeffs(q, c1, c2, rg.n), D1, D2, isempty(q.i) ? 0 : maximum(q.i .+ q.j))
        h = ev(rg.h); hy1 = ev(rg.h1); hy2 = ev(rg.h2); p = ev(rg.p); al = ev(rg.a)
    else
        P1 = powers(y1, rg.n); P2 = powers(y2, rg.n)
        h = peval(rg.h, P1, P2); hy1 = peval(rg.h1, P1, P2); hy2 = peval(rg.h2, P1, P2)
        p = peval(rg.p, P1, P2); al = peval(rg.a, P1, P2)
    end
    hs = (hy1 * c + hy2 * sn) / rg.SIG
    hts = (-hy1 * sn + hy2 * c) / rg.SIG
    return h, hs, hts, p, al
end

"near-cycle form (s = 1 + u >= 0.75): returns (a, B, q, gn, V) with m = a + u B, w = side u q, gn = ||J_V||."
function bform(rg::Region, u, θ)
    s = 1 + u
    c1, c3, t0, t2 = true_coeffs(θ)
    h, hs, hts, p, al = polyparts(rg, s, θ)
    σ = rg.side
    sp1 = s + 1
    C = u * sp1
    Vs = σ * (2 * s * h + C * hs)
    Vts = σ * C * hts                                   # (∂V/∂θ) / s
    Dd = (c1 + 3 * c3) + 3 * c3 * u + c3 * u^2          # (s'(s) - s'(1)) / (s - 1), exact (cubic in s)
    B = Vs * (Dd - p / 2 * sp1 * s) + σ * sp1 * s * hts * ((t0 + t2 * s^2) - al)
    q = sp1 * s^2
    gn = sqrt(Vs^2 + Vts^2)
    return Vs * (c1 + c3), B, q, gn, σ * C * h
end

"general form in (r, θ), piece 1: r <= r0 (rho_b = rbar), 2: blend, 3: r >= r1 (rho_b = R). Returns (m, w, gn, V, s)."
function dform(rg::Region, r, θ, piece::Int)
    ub, upb, ud, upd = vdp_polar(θ)
    rdot = r * ub + r^3 * ud
    thdot = upb + r^2 * upd
    if piece == 1
        ρb = RBAR + zero(r); dρθ = zero(r); dρr = zero(r)
    else
        R, dR = Rfun(θ)
        if piece == 3
            ρb = R; dρθ = dR; dρr = zero(r)
        else
            v = (r - R0) / DR
            S = v^3 * (10 - 15 * v + 6 * v^2)
            Sp = 30 * v^2 * (1 - v)^2 / DR
            ρb = RBAR + (R - RBAR) * S; dρθ = dR * S; dρr = (R - RBAR) * Sp
        end
    end
    s = r / ρb
    sdot = rdot / ρb - r * (dρθ * thdot + dρr * rdot) / ρb^2
    h, hs, hts, p, al = polyparts(rg, s, θ)
    σ = rg.side
    C = s^2 - 1
    Vs = σ * (2 * s * h + C * hs)
    Vts = σ * C * hts
    m = Vs * (sdot - p / 2 * C * s) + Vts * s * (thdot - al)
    w = σ * C * s^2
    gn = sqrt(Vs^2 + Vts^2)
    return m, w, gn, σ * C * h, s
end

"ds/dr numerator on the blend: rho_b - r ∂rho_b/∂r (> 0 <=> Psi is a diffeomorphism there)."
function blend_monotone(r, θ)
    R, _ = Rfun(θ)
    v = (r - R0) / DR
    S = v^3 * (10 - 15 * v + 6 * v^2)
    Sp = 30 * v^2 * (1 - v)^2 / DR
    return RBAR + (R - RBAR) * S - r * (R - RBAR) * Sp
end

# ------------------------------------------------------------------ enclosures ---------------------------------
"value and gradient enclosures of f(u, θ) on the box U × Θ, combined into mean-value forms."
function mv(f, U::Iv, Θ::Iv)
    um = mid(U); θm = mid(Θ)
    v0 = f(ival(um), ival(θm))
    du = ForwardDiff.Dual{Nothing}(U, ival(1.0), ival(0.0))
    dθ = ForwardDiff.Dual{Nothing}(Θ, ival(0.0), ival(1.0))
    vd = f(du, dθ)
    enc = map(v0, vd) do a, b
        if b isa ForwardDiff.Dual
            g = ForwardDiff.partials(b)
            intersect_interval(ForwardDiff.value(b), a + g[1] * (U - um) + g[2] * (Θ - θm))
        else
            b
        end
    end
    grads = map(b -> b isa ForwardDiff.Dual ? (mag(ForwardDiff.partials(b)[1]), mag(ForwardDiff.partials(b)[2])) : (0.0, 0.0), vd)
    return enc, grads
end

# ------------------------------------------------------------------ branch and bound -------------------------
struct Box
    a::Float64; b::Float64; ta::Float64; tb::Float64; piece::Int     # piece 0: near-cycle (u, θ); 1-3: (r, θ)
end
mutable struct Acc
    nboxes::Int; nverified::Int; ndiscarded::Int; fails::Vector{Box}; cbar::Float64; maxratio::Float64
end
Acc() = Acc(0, 0, 0, Box[], 0.0, -Inf)

const MIN_DU = 1e-11; const MIN_DT = 1e-8

"checks one box; returns :discard, :done, or the dimension to split (1 radial, 2 angular)."
function assess(rg::Region, μ, ε, η, bx::Box, tol_c, acc::Acc)
    U = ival(bx.a, bx.b); Θ = ival(bx.ta, bx.tb)
    σ = rg.side
    if bx.piece == 0
        (A, Bb, Q, Gn, Vv), gr = mv((u, θ) -> bform(rg, u, θ), U, Θ)
        inf(Vv) > rg.l && return :discard
        F1 = A + U * (Bb - σ * μ * Q) - η * Gn
        F2 = -A - U * (Bb + σ * μ * Q) - η * Gn
        Gt = U * ((ε - μ) * σ * Q) - η * Gn
        ok = sup(F1) <= 0 && sup(F2) <= 0
        wu = (gr[1][1] + mag(Bb) + μ * mag(Q) + mag(U) * (gr[2][1] + μ * gr[3][1]) + η * gr[4][1]) * diam(U)
        wt = (gr[1][2] + mag(U) * (gr[2][2] + μ * gr[3][2]) + η * gr[4][2]) * diam(Θ)
    else
        (m, w, Gn, Vv, S), gr = mv((r, θ) -> dform(rg, r, θ, bx.piece), U, Θ)
        inf(Vv) > rg.l && return :discard
        inf(S) >= 0.75 && return :discard              # covered by the near-cycle form
        F1 = m - μ * w - η * Gn
        F2 = -m - μ * w - η * Gn
        Gt = (ε - μ) * w - η * Gn
        ok = sup(F1) <= 0 && sup(F2) <= 0
        wu = (gr[1][1] + μ * gr[2][1] + η * gr[3][1]) * diam(U)
        wt = (gr[1][2] + μ * gr[2][2] + η * gr[3][2]) * diam(Θ)
    end
    if !ok
        dim = wu >= wt ? 1 : 2
        if (dim == 1 && diam(U) < MIN_DU) || (dim == 2 && diam(Θ) < MIN_DT)
            dim = 3 - dim
            if (dim == 1 && diam(U) < MIN_DU) || (dim == 2 && diam(Θ) < MIN_DT)
                push!(acc.fails, bx); return :done
            end
        end
        return dim
    end
    if inf(Gt) <= 0                                    # the box may contain points of T_eta
        if sup(Gt) > 0 && diam(U) > tol_c && bx.piece == 0
            return 1                                   # localise the outer edge of T_eta
        end
        acc.cbar = max(acc.cbar, sup(Vv))
    end
    acc.nverified += 1
    return :done
end

function bnb(rg::Region, μ, ε, η, boxes::Vector{Box}; tol_c = 2e-6)
    accs = [Acc() for _ in eachindex(boxes)]
    Threads.@threads :greedy for k in eachindex(boxes)
        acc = accs[k]; stack = [boxes[k]]
        while !isempty(stack)
            bx = pop!(stack); acc.nboxes += 1
            r = assess(rg, μ, ε, η, bx, tol_c, acc)
            if r === :discard
                acc.ndiscarded += 1
            elseif r isa Int
                if r == 1
                    m = (bx.a + bx.b) / 2
                    push!(stack, Box(bx.a, m, bx.ta, bx.tb, bx.piece), Box(m, bx.b, bx.ta, bx.tb, bx.piece))
                else
                    m = (bx.ta + bx.tb) / 2
                    push!(stack, Box(bx.a, bx.b, bx.ta, m, bx.piece), Box(bx.a, bx.b, m, bx.tb, bx.piece))
                end
            end
        end
    end
    tot = Acc()
    for a in accs
        tot.nboxes += a.nboxes; tot.nverified += a.nverified; tot.ndiscarded += a.ndiscarded
        append!(tot.fails, a.fails); tot.cbar = max(tot.cbar, a.cbar)
    end
    return tot
end

"tube width: sup |u| over Omega_R ∩ {V_R <= cbar} near the cycle (|u| <= 0.05)."
function tube_width(rg::Region, cbar; nθ = 4096, tol = 1e-7)
    σ = rg.side
    widths = zeros(nθ)
    Threads.@threads :greedy for k in 1:nθ
        ta = -π + 2π * (k - 1) / nθ; tb = -π + 2π * k / nθ
        stack = [(σ > 0 ? (0.0, 0.05) : (-0.05, 0.0))]
        best = 0.0
        while !isempty(stack)
            a, b = pop!(stack)
            V = bform(rg, ival(a, b), ival(ta, tb))[5]
            inf(V) > cbar && continue
            if sup(V) <= cbar || b - a < tol
                best = max(best, max(abs(a), abs(b))); continue
            end
            m = (a + b) / 2
            push!(stack, (a, m), (m, b))
        end
        widths[k] = best
    end
    return maximum(widths)
end

"rho_b - r d(rho_b)/dr > 0 on the blend (Psi is a C^2 diffeomorphism)."
function check_blend(; nθ = 1024)
    ok = Threads.Atomic{Bool}(true)
    lo = Threads.Atomic{Float64}(Inf)
    Threads.@threads :greedy for k in 1:nθ
        Θ = ival(-π + 2π * (k - 1) / nθ, -π + 2π * k / nθ)
        stack = [(R0, R1)]
        while !isempty(stack)
            a, b = pop!(stack)
            g = blend_monotone(ival(a, b), Θ)
            if inf(g) > 0
                Threads.atomic_min!(lo, inf(g)); continue
            end
            if b - a < 1e-9
                ok[] = false; continue
            end
            m = (a + b) / 2; push!(stack, (a, m), (m, b))
        end
    end
    return ok[], lo[]
end

# ------------------------------------------------------------------ SOS certificates, verified a posteriori ---
# The SOS programs are solved in floating point, so their certificates are re-proved here with intervals:
#   (D) surrogate decrease (paper, Eq. (17)) on Omega_R, in the divided form
#       D = -L_f~V_R / w_R - eps_R = -(p h + (p/2) C h_s / s + h_θ al / s^2) - eps_R >= 0  (w_R = side C s^2 >= 0 on R);
#   (P) h_R > 0 on the annulus A_R, hence V_R = side C h_R > 0 on A_R minus the circle;
#   (C) V_R > l_R on R minus A_R, hence Omega_R ⊆ A_R (compact): for I on the disk s <= s_in, for O on s >= s_out
#       through v = 1/s: v^(nh+2) (V_O - l_O) = (1 - v^2) sum_k v^(nh-k) H_k(θ) - l_O v^(nh+2), H_k = degree-k part of h.

"(D, V, h) at z = s (cos θ, sin θ), s > 0."
function sform(rg::Region, s, θ, ε)
    h, hs, hts, p, al = polyparts(rg, s, θ)
    C = s^2 - 1
    D = -(p * h + p / 2 * C * hs / s + hts * al / s) - ε
    return D, rg.side * C * h, h
end

"homogeneous parts of h_R: degree nh and the term indices of each degree."
function hparts(rg::Region)
    nh = maximum(rg.h.i .+ rg.h.j)
    H = [Int[] for _ in 0:nh]
    for t in eachindex(rg.h.c)
        push!(H[rg.h.i[t] + rg.h.j[t] + 1], t)
    end
    return nh, H
end

"v^(nh+2) (V_O(s, θ) - l_O) with v = 1/s (side = +1)."
function gform_out(rg::Region, v, θ, nh, H)
    c = cos(θ); sn = sin(θ)
    Pc = powers(c, nh); Ps = powers(sn, nh)
    tot = zero(v * c)
    for k in 0:nh
        Hk = zero(c)
        for t in H[k + 1]
            Hk += rg.h.c[t] * (Pc[rg.h.i[t] + 1] * Ps[rg.h.j[t] + 1])
        end
        tot += v^(nh - k) * Hk / rg.SIG^k
    end
    return ((1 - v^2) * tot - rg.l * v^(nh + 2),)
end

"proves g > 0 on every box [a, b] × [ta, tb] (f(x, θ) returns (g,) or (g, V, ...)); with V, the boxes with
 inf V > lmax (outside Omega) are discarded. Returns (ok, boxes, discarded, certified lower bound of g, failures)."
function prove_pos(f, boxes::Vector{NTuple{4, Float64}}; lmax = Inf, minw = 1e-11)
    out = Vector{Any}(undef, length(boxes))
    Threads.@threads :greedy for k in eachindex(boxes)
        nb = 0; nd = 0; lo = Inf; fails = NTuple{4, Float64}[]
        stack = [boxes[k]]
        while !isempty(stack)
            a, b, ta, tb = pop!(stack); nb += 1
            enc, gr = mv(f, ival(a, b), ival(ta, tb))
            if length(enc) > 1 && inf(enc[2]) > lmax
                nd += 1; continue
            end
            if inf(enc[1]) > 0
                lo = min(lo, inf(enc[1])); continue
            end
            if b - a < minw && tb - ta < minw
                push!(fails, (a, b, ta, tb)); continue
            end
            if (gr[1][1] * (b - a) >= gr[1][2] * (tb - ta) && b - a >= minw) || tb - ta < minw
                m = (a + b) / 2; push!(stack, (a, m, ta, tb), (m, b, ta, tb))
            else
                m = (ta + tb) / 2; push!(stack, (a, b, ta, m), (a, b, m, tb))
            end
        end
        out[k] = (nb, nd, lo, fails)
    end
    fails = reduce(vcat, [o[4] for o in out])
    return isempty(fails), sum(o[1] for o in out), sum(o[2] for o in out), minimum(o[3] for o in out), fails
end

"all the a-posteriori checks of the SOS certificates of region rg, with decrease margin ε."
function check_sos(rg::Region, ε; nθ = 512)
    θe = collect(range(-π, π, length = nθ + 1))
    grid(e) = [(e[i], e[i + 1], θe[k], θe[k + 1]) for i in 1:length(e) - 1 for k in 1:nθ]
    s_in, s_out = Float64(RES["cfg"]["s_in"]), Float64(RES["cfg"]["s_out"])
    ann = rg.side > 0 ? collect(range(1.0, s_out, length = 15)) : collect(range(s_in, 1.0, length = 11))
    t = time()
    okD, nD, _, loD, fD = prove_pos((s, θ) -> sform(rg, s, θ, ε), grid(ann); lmax = rg.l)
    okP, nP, _, loP, fP = prove_pos((s, θ) -> (sform(rg, s, θ, ε)[3],), grid(ann))
    if rg.side < 0
        okC, nC, _, loC, fC = prove_pos((s, θ) -> (sform(rg, s, θ, ε)[2] - rg.l,), grid(collect(range(0.0, s_in, length = 5))))
    else
        nh, H = hparts(rg)
        vmax = sup(1 / ival(s_out))                     # v in [0, 1/s_out] covers every s >= s_out
        okC, nC, _, loC, fC = prove_pos((v, θ) -> gform_out(rg, v, θ, nh, H), grid(collect(range(0.0, vmax, length = 9))))
    end
    r = Dict{String, Any}("decrease_on_Omega" => okD, "eps" => ε, "boxes_decrease" => nD, "h_positive_on_A" => okP,
                          "h_lower_bound" => loP, "containment" => okC, "boxes" => nD + nP + nC, "seconds" => time() - t)
    @printf("[%s] SOS certificates: decrease (17) on Omega with eps = %.4f: %s (%d boxes) | h > 0 on A: %s (h >= %.3f) | V > l off A: %s | %d boxes, %.0f s\n",
            rg.name, ε, okD, nD, okP, loP, okC, nD + nP + nC, time() - t)
    flush(stdout)
    for f in [fD; fP; fC][1:min(5, end)]
        println("   failed box: ", f)
    end
    return okD && okP && okC, r
end

# ------------------------------------------------------------------ driver -------------------------------------
function main()
    μI = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 0.76
    μO = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 0.337
    εI = length(ARGS) > 3 ? parse(Float64, ARGS[4]) : 0.98
    εO = length(ARGS) > 4 ? parse(Float64, ARGS[5]) : 0.344
    η = length(ARGS) > 5 ? parse(Float64, ARGS[6]) : 5.4e-5
    # eps_R is not taken from the SDP output: the decrease (17) with eps_R is re-proved below by intervals
    out = Dict{String, Any}("tag" => TAG, "eta" => η, "threads" => Threads.nthreads())
    t0 = time()
    okb, lob = check_blend()
    out["psi_diffeo"] = Dict("ok" => okb, "min_drho" => lob)
    @printf("Psi: r -> s strictly increasing on the blend: %s (min of rho_b - r drho_b/dr >= %.3f)\n", okb, lob)
    flush(stdout)
    nθ0 = 512
    θs = range(-π, π, length = nθ0 + 1)
    REG = length(ARGS) > 6 ? ARGS[7] : "IO"
    for (name, μ, ε) in (("I", μI, εI), ("O", μO, εO))
        occursin(name, REG) || continue
        rg = Region(name)
        t1 = time()
        oks, sos = check_sos(rg, ε)
        uedges = rg.side > 0 ? [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 0.9, 1.4] : [-0.25, -0.1, -0.05, -1e-2, -1e-3, -1e-4, 0.0]
        boxes = [Box(uedges[i], uedges[i + 1], θs[k], θs[k + 1], 0) for i in 1:length(uedges) - 1 for k in 1:nθ0]
        if rg.side < 0
            Rmax = maximum(sup(Rfun(ival(θs[k], θs[k + 1]))[1]) for k in 1:nθ0)
            redges = [[0.0, R0 / 2, R0], [R0, (R0 + R1) / 2, R1], [R1, (R1 + 0.75 * Rmax) / 2, 0.75 * Rmax * 1.001]]
            for (pc, e) in enumerate(redges), i in 1:length(e) - 1, k in 1:nθ0
                push!(boxes, Box(e[i], e[i + 1], θs[k], θs[k + 1], pc))
            end
        end
        acc = bnb(rg, μ, ε, η, boxes)
        cbar = acc.cbar
        δ = tube_width(rg, cbar)
        # distance (in x) between the tube and Psi^{-1}(S^1): |u| R(θ) |M (cos θ, sin θ)| <= δ max_θ R |M u|
        Rm = maximum(sup(Rfun(ival(θs[k], θs[k + 1]))[1] * sqrt((M11 * cos(ival(θs[k], θs[k + 1])) + M12 * sin(ival(θs[k], θs[k + 1])))^2 +
                                                                 (M21 * cos(ival(θs[k], θs[k + 1])) + M22 * sin(ival(θs[k], θs[k + 1])))^2)) for k in 1:nθ0)
        ok = isempty(acc.fails) && cbar < rg.l && oks
        @printf("[%s] mu = %.4f, eps = %.4f, eta = %.2e: %s | boxes %d (verified %d, outside Omega %d, failed %d) | c <= %.4e (l = %.4f, c/l = %.2e) | tube |s-1| <= %.2e, in x <= %.2e | %.0f s\n",
                name, μ, ε, η, ok ? "VERIFIED" : "NOT verified", acc.nboxes, acc.nverified, acc.ndiscarded, length(acc.fails), cbar, rg.l, cbar / rg.l, δ, δ * Rm, time() - t1)
        flush(stdout)
        if !isempty(acc.fails)
            for f in acc.fails[1:min(5, end)]
                println("   failed box: ", f)
            end
        end
        out[name] = Dict{String, Any}("mu" => μ, "eps" => ε, "verified" => ok, "boxes" => acc.nboxes, "failed" => length(acc.fails),
                         "cbar" => cbar, "l" => rg.l, "tube_s" => δ, "tube_x" => δ * Rm, "seconds" => time() - t1, "sos_checks" => sos)
        # tube boundary {V_R = cbar} along rays, for the figure (floating point)
        ts = range(-π, π, length = 1441)[1:end-1]
        tx1 = Float64[]; tx2 = Float64[]
        for t in ts
            a, b = rg.side > 0 ? (0.0, 0.05) : (-0.05, 0.0)
            f(u) = mid(bform(rg, ival(u), ival(t))[5]) - cbar
            for _ in 1:60
                m = (a + b) / 2
                (f(m) > 0) == (rg.side > 0) ? (b = m) : (a = m)
            end
            u = rg.side > 0 ? b : a
            R = mid(Rfun(ival(t))[1]); r = (1 + u) * R
            push!(tx1, Mf[1, 1] * r * cos(t) + Mf[1, 2] * r * sin(t)); push!(tx2, Mf[2, 1] * r * cos(t) + Mf[2, 2] * r * sin(t))
        end
        out[name]["tube_x1"] = tx1; out[name]["tube_x2"] = tx2
    end
    out["seconds"] = time() - t0
    @printf("total %.0f s with %d threads\n", out["seconds"], Threads.nthreads())
    open(joinpath(HERE, "result", "vdp_rigorous_$(TAG).json"), "w") do io
        JSON.print(io, out)
    end
    println("saved result/vdp_rigorous_$(TAG).json")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
