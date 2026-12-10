# Stage 3: richer Lyapunov functions with polynomial weights searched by SOS (linear program in the weights).
#
#   Theorem 2, side R in {I, O}, sg = -1 (I) / +1 (O):
#       V_R = sg*C*h1(u) + D^2*h2(u),   h_i = delta + z' Q_i z  (>= delta > 0 globally)
#       w_R = sg*C + D^2
#   Weight search (heuristic, linear): target region  T_R = {sg*C >= 0, sg*C <= c_R, eta*E^3 - D^2 >= 0}
#       (a) -(eps0 w_R + L_f V_R) - a1 g1 - a2 g2 - a3 g3 in SOS          (decrease on T_R)
#       (b) V_R - t >= 0 on R \\ T_R (S-procedure; faces only was not enough)
#       (c) normalisation  int_{T_R} V_R = 1 (Monte Carlo moments), maximise t
#   Then the RIGOROUS certificate: unified program (9) with V_R fixed, bisection on l,
#   followed by pointwise check of L_f V_R < 0 on the certified set and Monte Carlo volume.
#
# Run: julia --project=. src/template3d_sos_weights.jl

include(joinpath(@__DIR__, "template3d_sos.jl"))

"MC moments: mean over samples in mask of phi_k * z_i * z_j, returned as matrix per phi"
function gram_moments(phi_vals, zvals)
    # zvals: nz x N ; phi_vals: N
    Zw = zvals .* phi_vals'
    return (Zw * zvals') ./ size(zvals, 2)
end

function weight_search(S, side; dh = 4, cR = 0.6, eta = 0.8, eps0 = 1e-3, delta = 1e-3, tol = TOL, dfree = 2)
    sg = side == :I ? -1.0 : 1.0
    E, C, D = S.E, S.C, S.D
    g1 = sg * C
    g2 = cR - sg * C
    g3 = eta * E^3 - D^2
    z = monomials(u, 0:(dh ÷ 2))
    nz = length(z)
    m = sosmodel(; tol)
    Q1 = @variable(m, [1:nz, 1:nz], PSD)
    Q2 = @variable(m, [1:nz, 1:nz], PSD)
    h1 = delta + sum(Q1[i, j] * z[i] * z[j] for i in 1:nz, j in 1:nz)
    h2 = delta + sum(Q2[i, j] * z[i] * z[j] for i in 1:nz, j in 1:nz)
    V = sg * C * h1 + D^2 * h2
    w = sg * C + D^2
    LfV = sg * (lie(C, S.f) * h1 + C * lie(h1, S.f)) + lie(D^2, S.f) * h2 + D^2 * lie(h2, S.f)
    dV = MP.maxdegree(MP.polynomial(lie(D^2, S.f))) + dh
    ma(dg) = monomials(u, 0:max(0, (dV - dg) ÷ 2))
    @variable(m, a1, SOSPoly(ma(2)))
    @variable(m, a2, SOSPoly(ma(2)))
    @variable(m, a3, SOSPoly(ma(6)))
    @constraint(m, -(eps0 * w + LfV) - a1 * g1 - a2 * g2 - a3 * g3 >= 0)
    # (b) V >= t on R \ T  (not only on the faces: otherwise {V <= t} can have extra components)
    #     piece 1: {sg*C >= cR}               piece 2: {sg*C >= 0} cap {D^2 >= eta E^3}
    @variable(m, t)
    dVV = 6 + dh
    mb(dg) = monomials(u, 0:max(0, (dVV - dg) ÷ 2))
    @variable(m, b11, SOSPoly(mb(2)))
    @constraint(m, V - t - b11 * (sg * C - cR) >= 0)
    @variable(m, b21, SOSPoly(mb(6)))
    @variable(m, b22, SOSPoly(mb(2)))
    @constraint(m, V - t + b21 * g3 - b22 * g1 >= 0)
    # (c) normalisation via MC moments over T_R
    Cc = CPoly(C)(PMC); Dc = CPoly(D)(PMC); Ec = vec(sum(PMC .^ 2, dims = 1))
    mask = (sg .* Cc .>= 0) .& (sg .* Cc .<= cR) .& (eta .* Ec .^ 3 .- Dc .^ 2 .>= 0)
    P = PMC[:, mask][:, 1:min(200_000, count(mask))]
    zc = reduce(vcat, [CPoly(zi)(P)' for zi in z])
    Cm, Dm = CPoly(C)(P), CPoly(D)(P)
    M1 = gram_moments(sg .* Cm, zc)
    M2 = gram_moments(Dm .^ 2, zc)
    intV = delta * (mean_(sg .* Cm) + mean_(Dm .^ 2)) + sum(M1 .* Q1) + sum(M2 .* Q2)
    @constraint(m, intV == 1)
    @objective(m, Max, t)
    tt = @elapsed optimize!(m)
    st = string(termination_status(m))
    if !(st in ("OPTIMAL", "ALMOST_OPTIMAL", "SLOW_PROGRESS"))
        return (status = st, time = tt)
    end
    h1v = MP.polynomial(delta + z' * value.(Q1) * z)
    h2v = MP.polynomial(delta + z' * value.(Q2) * z)
    Vv = MP.polynomial(sg * C * h1v + D^2 * h2v)
    return (status = st, time = tt, t = value(t), V = Vv, w = MP.polynomial(w), g = MP.polynomial(g1),
            h1 = h1v, h2 = h2v)
end
mean_(v) = sum(v) / length(v)

function certify(S, ws, side; k = 2, lhi = nothing)
    lhi = lhi === nothing ? 1.5 * ws.t : lhi
    degV = MP.maxdegree(ws.V)
    d2 = (max(MP.maxdegree(MP.polynomial(lie(ws.V, S.f))), 2 * (3 + k) + degV) - 2) ÷ 2
    l, best, t, n = bisect(S, ws.V, ws.w, lhi; g = ws.g, k = k, d2 = d2, compact = side == :O, rho2 = 4.0)
    sg = side == :I ? -1 : 1
    ck = check(S, ws.V, l; region = sg .* CPoly(S.C)(PMC) .>= 0)
    return (l = l, eps = best.eps, status = best.st, t_sos = t, n_sos = n, check = ck, diag = best.diag, log = best.log)
end

function run_stage3()
    S = build()
    results = Dict{String, Any}("C" => polyjson(S.C), "D" => polyjson(S.D), "f" => [polyjson(fi) for fi in S.f],
                                "note" => "normalized coordinates u_i = x_i / a_i; V_R = sg*C*h1 + D^2*h2")
    configs = [(:O, 4, 1.0, 0.8), (:I, 4, 0.6, 0.8), (:O, 4, 1.15, 0.9), (:I, 4, 0.7, 0.9),
               (:O, 4, 1.22, 0.95), (:I, 4, 0.73, 0.95), (:O, 6, 1.15, 0.9), (:I, 6, 0.7, 0.9),
               (:O, 6, 1.22, 0.95), (:I, 6, 0.73, 0.95)]
    for (side, dh, cR, eta) in configs
        key = "$(side)_dh$(dh)_c$(cR)_eta$(eta)"
        @printf("[Th2 weights %s] searching weights ...\n", key); flush(stdout)
        ws = weight_search(S, side; dh = dh, cR = cR, eta = eta)
        if !hasproperty(ws, :V)
            @printf("   weight search failed: %s (%.1fs)\n", ws.status, ws.time); flush(stdout)
            results[key] = Dict("status" => ws.status, "time" => ws.time)
            continue
        end
        @printf("   weights: %s t=%.4f (%.1fs); certifying ...\n", ws.status, ws.t, ws.time); flush(stdout)
        cert = certify(S, ws, side)
        @printf("   certified l=%.4f (t=%.4f) eps=%.2e  vol ratio(part)=%.3f  max LfV=%.2e  E=[%.3f,%.3f]  (%.1fs, %d SDP)\n",
                cert.l, ws.t, cert.eps, cert.check.vol_ratio, cert.check.max_LfV, cert.check.E_range..., cert.t_sos, cert.n_sos)
        flush(stdout)
        results[key] = Dict("side" => string(side), "dh" => dh, "cR" => cR, "eta" => eta,
                            "weight_status" => ws.status, "weight_time" => ws.time, "t" => ws.t,
                            "V" => polyjson(ws.V), "w" => polyjson(ws.w), "g" => polyjson(ws.g),
                            "h1" => polyjson(ws.h1), "h2" => polyjson(ws.h2),
                            "l" => cert.l, "eps" => cert.eps, "cert_status" => cert.status, "k" => 2,
                            "t_sos" => cert.t_sos, "n_sos" => cert.n_sos, "check" => cert.check,
                            "diag" => cert.diag, "bisection" => cert.log)
        open(joinpath(HERE, "result", "template3d_sos_stage3.json"), "w") do io
            JSON.print(io, results, 1)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_stage3()
end
