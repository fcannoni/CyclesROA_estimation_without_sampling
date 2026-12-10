"""
Reimplementation of the MOC-based method of Ahbe, Iannelli & Smith, J. Comput. Dyn. 10(1) (2023) 75-104, used for
the comparison of Sec. 5.2 of the paper (Fig. 4, Table 1): Algorithm 1 with option EE-d(r)_m and the centre-point MOC
(cp-MOC, x_c = 0), for the planar van der Pol oscillator (n = 2, scalar transverse coordinate rho).
One transverse Lyapunov function V(tau, rho), piecewise linear in tau between the N samples (their Eq. (57)), one
common level (= 1), the well-definedness constraint eta > 0 on {V <= 1} (58c), and the estimate grown by the
Step 1 / Step 2 alternation of Algorithm 1, maximising the inscribed intervals {B_i rho^2 <= 1} (58d).
The SOS programs are in moc_ahbe_sos.jl. Setting of the paper: mu = 0.5, N = 50 samples (49 distinct), r = 2
(quadratic V), multiplier degrees 6/2/2.

Run: python src/moc_ahbe.py   ->  result/cp_moc_ee2.npz (estimate, number of SOS programs, times, area)
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
_JL = None


def vdp_rhs(t, x, mu):
    x1, x2 = x
    return [x2, mu * (1 - x1 ** 2) * x2 - x1]


def compute_limit_cycle(mu, n_points):
    """N points of the limit cycle, uniformly spaced in time, and its period."""
    sol = solve_ivp(vdp_rhs, [0, 200], [0.1, 0.1], args=(mu,), max_step=0.01)
    x_ss = sol.y[:, -1]

    def event(t, x, mu=mu):
        return x[1]
    event.direction = 1
    sol2 = solve_ivp(vdp_rhs, [0, 20], x_ss, args=(mu,), max_step=0.005, dense_output=True, events=event)
    t0, t1 = sol2.t_events[0][0], sol2.t_events[0][1]
    ts = np.linspace(t0, t1, n_points, endpoint=False)
    return sol2.sol(ts), t1 - t0


def cp_moc_frame(cyc, x_c=(0.0, 0.0)):
    """cp-MOC (their Eqs. (20)-(21), n = 2): Z(tau) is the unit vector from x_c to the cycle point omega(tau)."""
    x_c = np.asarray(x_c, dtype=float)
    vcu = -cyc + x_c[:, None]
    return vcu / np.linalg.norm(vcu, axis=0, keepdims=True)


def _dZ_dtau(Z, period):
    """centred finite difference of the (periodic, uniformly sampled in time) frame Z with respect to tau."""
    N = Z.shape[1]
    dtau = period / N
    return (np.roll(Z, -1, axis=1) - np.roll(Z, 1, axis=1)) / (2 * dtau)


def shoelace(x, y):
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


rho = sp.Symbol("rho")
_jl_loaded = False


def _jl():
    """Start Julia through juliacall (project = repository root) and load the SOS programs of the MOC method."""
    global _jl_loaded, _JL
    if not _jl_loaded:
        if "PYTHON_JULIACALL_PROJECT" not in os.environ:      # use the Julia on the PATH and this repository's environment
            os.environ["PYTHON_JULIACALL_PROJECT"] = str(HERE.parent)
            os.environ["PYTHON_JULIACALL_EXE"] = shutil.which("julia") or "julia"
        os.environ.setdefault("PYTHON_JULIACALL_THREADS", "1")
        from juliacall import Main as jl
        jl.seval(f'include("{(HERE / "moc_ahbe_sos.jl").as_posix()}")')
        _JL = jl
        _jl_loaded = True
    return _JL


def _dense(expr, deg=None):
    p = sp.Poly(sp.expand(expr), rho)
    c = p.all_coeffs()[::-1]
    c = [float(v) for v in c]
    if deg is not None:
        c = c + [0.0] * (deg + 1 - len(c))
    return np.array(c)


def sample_data(mu, N, x_c=(0.0, 0.0)):
    """Per-sample transverse data for cp-MOC: G_i = eta*rho_dot, mu_i = eta*tau_dot,
    eta_i (all polynomials in rho, as sympy) and the linearised rate A_S."""
    cyc, period = compute_limit_cycle(mu=mu, n_points=N)
    Z = cp_moc_frame(cyc, x_c)
    dZ = _dZ_dtau(Z, period)
    f = lambda x1, x2: (x2, mu * (1 - x1 ** 2) * x2 - x1)
    G, M, E, AS = [], [], [], []
    for i in range(N):
        om, Zi = cyc[:, i], Z[:, i]
        vi = np.array([-Zi[1], Zi[0]])
        fo = np.array(f(*om))
        if vi @ fo < 0:
            vi = -vi
        x1, x2 = om[0] + Zi[0] * rho, om[1] + Zi[1] * rho
        fr = f(x1, x2)
        g_naive = sp.expand(Zi[0] * fr[0] + Zi[1] * fr[1])
        mu_r = sp.expand(vi[0] * fr[0] + vi[1] * fr[1])
        eta0, eta1, g0 = vi @ fo, vi @ dZ[:, i], Zi @ fo
        eta = eta0 + eta1 * rho
        G.append(sp.expand(eta * g_naive - g0 * mu_r))
        M.append(mu_r)
        E.append(sp.expand(eta))
        gp0 = float(sp.diff(g_naive, rho).subs(rho, 0))
        mp0 = float(sp.diff(mu_r, rho).subs(rho, 0))
        AS.append(gp0 - g0 * (mp0 - eta1) / eta0)
    return dict(cyc=cyc, period=period, Z=Z, G=G, M=M, E=E, AS=np.array(AS))


def periodic_lyapunov(AS, period, H=1.0):
    """Scalar periodic Lyapunov equation dP/dtau + 2 A_S P + H = 0 (Ahbe Eq. 46)."""
    N = len(AS)
    dtau = period / N
    A = np.append(AS, AS[0])
    IA = np.concatenate([[0.0], np.cumsum((A[:-1] + A[1:]) / 2 * dtau)])
    Phi = np.exp(-2 * IA)
    integ = H / Phi
    I = np.concatenate([[0.0], np.cumsum((integ[:-1] + integ[1:]) / 2 * dtau)])
    P0 = Phi[N] * I[N] / (Phi[N] - 1)
    return Phi[:N] * (P0 - I[:N])


def interval_of(sig, r_max=50.0):
    """{rho: rho^2 sigma(rho) <= 1} connected component containing 0 -> (rho_minus, rho_plus)."""
    c = np.zeros(len(sig) + 2)
    c[2:] = sig
    c[0] -= 1.0
    roots = np.roots(c[::-1])
    real = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
    pos, neg = real[real > 0], real[real < 0]
    return (neg.max() if neg.size else -r_max, pos.min() if pos.size else r_max)


def run_ee(mu=1.0, N=49, r=2, x_c=(0.0, 0.0), eps=1e-3, delta=1e-4, degs=(6, 2, 2),
           max_iter=80, tol=1e-3, trust=2.0, verbose=True):
    """Ahbe Algorithm 1, EE-d(r)_m. N distinct samples (Ahbe: N=50 grid -> 49 distinct)."""
    jl = _jl()
    tc = time.perf_counter()
    d = sample_data(mu, N, x_c)
    dtau = d["period"] / N
    Gl = [_dense(g) for g in d["G"]]
    Ml = [_dense(m) for m in d["M"]]
    El = [_dense(e, 1) for e in d["E"]]
    P = periodic_lyapunov(d["AS"], d["period"])
    t_construction = time.perf_counter() - tc
    d1, d2, d3 = degs
    n_sdp = 0
    t0 = time.perf_counter()

    def step1(sig, B):
        nonlocal n_sdp
        S1, S2, S3 = [], [], []
        tmin = np.inf
        for i in range(N):
            j = (i + 1) % N
            Vi = np.r_[0.0, 0.0, sig[i]]
            Vj = np.r_[0.0, 0.0, sig[j]]
            st, t, s1, s2, s3 = jl.ee_step1(Vi, Vj, Gl[i], Ml[i], El[i], float(B[i]), dtau, eps,
                                            d1, d2, d3)
            n_sdp += 1
            if s1 is None or t < -1e-7:
                return None, -np.inf
            tmin = min(tmin, t)
            S1.append(np.array(s1)); S2.append(np.array(s2)); S3.append(np.array(s3))
        return (S1, S2, S3), tmin

    # initialisation: periodic Lyapunov V = kappa * P(tau) rho^2, kappa found by bisection
    sig_of = lambda k: [np.r_[k * P[i], np.zeros(r - 2)] for i in range(N)]
    B_of = lambda k: 1.01 * k * P
    lo, hi = None, 1.0
    while True:
        mult, _ = step1(sig_of(hi), B_of(hi))
        if mult is not None:
            break
        lo, hi = hi, hi * 4
        if hi > 1e8:
            raise RuntimeError("initialisation failed")
    if lo is None:
        lo = hi
        while True:
            mult_try, _ = step1(sig_of(lo / 2), B_of(lo / 2))
            if mult_try is None:
                lo = lo / 2
                break
            hi, lo = lo / 2, lo / 2
            if lo < 1e-6:
                break
    for _ in range(8):
        mid = np.sqrt(lo * hi)
        mult_try, _ = step1(sig_of(mid), B_of(mid))
        if mult_try is not None:
            hi = mid
        else:
            lo = mid
    sig, B = sig_of(hi), B_of(hi)
    mult, _ = step1(sig, B)
    if verbose:
        print(f"  init kappa={hi:.4g}, mean interval half-length {np.mean(1/np.sqrt(B)):.3f}")

    hist = []
    for it in range(max_iter):
        st, sc, Bn = jl.ee_step2(N, r, Gl, Ml, El, mult[0], mult[1], mult[2], dtau, eps, delta, 1e6,
                                [float(s[0]) for s in sig], trust)
        n_sdp += 1
        if st != "OPTIMAL" and verbose:
            print(f"  iter {it}: step 2 status {st}")
        if sc is None:
            if verbose:
                print(f"  iter {it}: step 2 failed ({st}), stopping")
            break
        sig_new = [np.array(s) for s in sc]
        Bn = np.array(Bn)
        mult_new, tmin = step1(sig_new, Bn)
        if mult_new is None:
            if verbose:
                print(f"  iter {it}: step 1 infeasible after step 2, stopping")
            break
        gain = np.max(np.sqrt(B / Bn)) - 1
        sig, B, mult = sig_new, Bn, mult_new
        vols = [np.diff(interval_of(s))[0] for s in sig]
        hist.append(np.mean(vols))
        if verbose:
            print(f"  iter {it}: mean vol {np.mean(vols):.3f} (min {np.min(vols):.3f}, "
                  f"max {np.max(vols):.3f}), max gain {gain:.4f}")
        if gain < tol:
            break
    t_total = time.perf_counter() - t0
    iv = np.array([interval_of(s) for s in sig])
    cyc, Z = d["cyc"], d["Z"]
    return dict(cyc=cyc, Z=Z, sig=sig, B=B, rho_minus=iv[:, 0], rho_plus=iv[:, 1],
                vol=iv[:, 1] - iv[:, 0], inner=cyc + Z * iv[:, 1][None, :],
                outer=cyc + Z * iv[:, 0][None, :], n_sdp=n_sdp, time=t_total, time_construction=t_construction,
                iterations=len(hist), hist=hist, mu=mu, r=r, N=N)


def main(mu=0.5, N=49, r=2):
    run_ee(mu=mu, r=r, max_iter=2, verbose=False)        # warm-up: Julia/MOSEK compilation, not timed
    res = run_ee(mu=mu, r=r, N=N, verbose=True)
    out = {k: np.asarray(v) for k, v in res.items() if k not in ("sig", "hist")}
    out["total_time_sec"] = np.array(res["time"])
    out["total_sos_calls"] = np.array(res["n_sdp"])
    out["mean_warm_call_time_sec"] = np.array(res["time"] / res["n_sdp"])
    out["area_x"] = np.array(shoelace(*res["outer"]) - shoelace(*res["inner"]))
    (HERE / "result").mkdir(exist_ok=True)
    np.savez(HERE / "result" / f"cp_moc_ee{r}.npz", **out)
    print(f"SOS programs {res['n_sdp']}, time per program {1e3 * res['time'] / res['n_sdp']:.1f} ms, "
          f"SOS stage {res['time']:.1f} s, construction {res['time_construction']:.2f} s, area {float(out['area_x']):.1f}")


if __name__ == "__main__":
    main()
