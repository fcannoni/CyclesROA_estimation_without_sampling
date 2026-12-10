#=
Faithful implementation (n = 2, scalar transverse coordinate rho) of the
EE-d(r)_m option of Algorithm 1 in Ahbe, Iannelli & Smith (J. Comput. Dyn.
2023), program (58):

    min  sum_i tr(B_i)
    s.t. -Vdot_i - l(rho) - (1 - V_i) s1_i      in Sigma      (58b)
          eta_i - (1 - V_i) s2_i                in Sigma      (58c)
         -(1 - b_i) s3_i + (1 - V_i)            in Sigma      (58d)
          s1_i, s2_i, s3_i in Sigma,  B_i >= 0                (58e,f)

with V_i(rho) = rho^2 sigma_i(rho), sigma_i SOS of degree r-2, b_i = B_i rho^2,
and, after clearing the positive denominator eta_i of tau_dot,
    eta_i * Vdot_i = V_i'(rho) G_i(rho) + (V_{i+1} - V_i)/dtau * mu_i(rho)
(V piecewise linear in tau between samples, Ahbe Eq. (57)).

Polynomials in rho are passed as dense coefficient vectors c[k] <-> rho^(k-1).
=#
using SumOfSquares, MosekTools, JuMP, DynamicPolynomials

_up(rho, c) = sum(Float64(c[k]) * rho^(k - 1) for k in 1:length(c))

function _coeffs(p, rho, maxdeg)
    out = zeros(maxdeg + 1)
    for t in terms(p)
        out[DynamicPolynomials.degree(DynamicPolynomials.monomial(t)) + 1] += DynamicPolynomials.coefficient(t)
    end
    return out
end

function _model()
    m = SOSModel(Mosek.Optimizer)
    set_silent(m)
    return m
end

_ok(st) = st in ("OPTIMAL", "ALMOST_OPTIMAL")

# Step 1: V fixed. For sample i, find multipliers s1, s2, s3 maximising a common margin t.
function ee_step1(Vc, Vnc, Gc, muc, etac, B, dtau, eps, d1, d2, d3)
    @polyvar rho
    V = _up(rho, Vc); Vn = _up(rho, Vnc)
    G = _up(rho, Gc); mu = _up(rho, muc); eta = _up(rho, etac)
    dV = differentiate(V, rho)
    m = _model()
    @variable(m, q1, SOSPoly(monomials(rho, 0:div(d1 - 2, 2))))
    s1 = rho^2 * q1   # s1 must vanish to 2nd order at rho = 0 (expression (58b) vanishes there)
    @variable(m, s2, SOSPoly(monomials(rho, 0:div(d2, 2))))
    @variable(m, s3, SOSPoly(monomials(rho, 0:div(d3, 2))))
    @variable(m, t <= 1.0)
    @constraint(m, -(dV * G + (Vn - V) / dtau * mu) - eps * rho^2 - (1 - V) * s1 - t * rho^2 >= 0)
    @constraint(m, eta - (1 - V) * s2 - t >= 0)
    @constraint(m, -(1 - B * rho^2) * s3 + (1 - V) - t * rho^2 >= 0)
    @objective(m, Max, t)
    optimize!(m)
    st = string(termination_status(m))
    if !_ok(st)
        return (st, NaN, nothing, nothing, nothing)
    end
    D = 12
    return (st, value(t), _coeffs(polynomial(value(s1)), rho, D), _coeffs(polynomial(value(s2)), rho, D),
            _coeffs(polynomial(value(s3)), rho, D))
end

# Step 2: multipliers fixed; jointly optimise sigma_1..N and B_1..N (all samples coupled through
# the finite-difference tau-derivative of V). r = degree of V. Returns sigma coefficient vectors and B.
function ee_step2(N, r, Gl, mul, etal, s1l, s2l, s3l, dtau, eps, delta, Bcap, sig0, trust)
    @polyvar rho
    m = _model()
    h = div(r - 2, 2)
    sig = [@variable(m, variable_type = SOSPoly(monomials(rho, 0:h))) for i in 1:N]
    @variable(m, B[1:N] >= 0)
    V = [rho^2 * sig[i] for i in 1:N]
    for i in 1:N
        @constraint(m, sig[i] - delta >= 0)
        # trust region on the leading (rho^2) coefficient of V_i, avoids numerically degenerate steps
        c0 = DynamicPolynomials.coefficient(polynomial(sig[i]), rho^0)
        @constraint(m, c0 >= sig0[i] / trust)
        @constraint(m, c0 <= sig0[i] * trust)
        j = i == N ? 1 : i + 1
        G = _up(rho, Gl[i]); mu = _up(rho, mul[i]); eta = _up(rho, etal[i])
        s1 = _up(rho, s1l[i]); s2 = _up(rho, s2l[i]); s3 = _up(rho, s3l[i])
        dV = differentiate(V[i], rho)
        @constraint(m, -(dV * G + (V[j] - V[i]) / dtau * mu) - eps * rho^2 - (1 - V[i]) * s1 >= 0)
        @constraint(m, eta - (1 - V[i]) * s2 >= 0)
        @constraint(m, -(1 - B[i] * rho^2) * s3 + (1 - V[i]) >= 0)
        @constraint(m, B[i] <= Bcap)
    end
    @objective(m, Min, sum(B))
    optimize!(m)
    st = string(termination_status(m))
    if !_ok(st)
        return (st, nothing, nothing)
    end
    sc = [_coeffs(polynomial(value(sig[i])), rho, r - 2) for i in 1:N]
    return (st, sc, value.(B))
end
