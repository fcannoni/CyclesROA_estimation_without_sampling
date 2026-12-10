"""Helpers for the figures of the 3D template system (paper, Sec. 5.1, Eq. (20)): polynomials saved by the SOS
programs, the limit cycle, and the radial extent of a certified set."""
import numpy as np

A = np.array([2.0, 1.0, 1.5])
RIN, ROUT, CC = 0.5, 1.5, 0.5


class Poly:
    """polynomial in u from the saved (exps, coeffs)"""
    def __init__(self, d):
        self.ex = np.array(d["exps"], dtype=int).reshape(-1, 3)
        self.c = np.array(d["coeffs"], dtype=float)

    def __call__(self, U):          # U: (..., 3)
        U = np.asarray(U, float)
        out = np.zeros(U.shape[:-1])
        for e, c in zip(self.ex, self.c):
            out = out + c * U[..., 0]**e[0] * U[..., 1]**e[1] * U[..., 2]**e[2]
        return out


def cycle_x(n=1000):
    ph = np.linspace(0, 2 * np.pi, n + 1)
    h = np.cos(ph)**3 - 3 * np.cos(ph) * np.sin(ph)**2
    s = []
    for hi in h:
        r = np.roots([(CC * hi)**2, 0, 1, -1]) if hi != 0 else np.array([1.0])
        r = r[(abs(r.imag) < 1e-12) & (r.real > 0)].real
        s.append(r[0])
    rho = np.sqrt(np.array(s))
    return np.stack([A[0] * rho * np.cos(ph), A[1] * rho * np.sin(ph), A[2] * CC * rho**3 * h], 1)


def radial_extent(member, nth=60, nph=120, ns=400):
    """for each direction (theta, phi) on the unit sphere in u, the radial interval of the certified set"""
    th = np.linspace(1e-3, np.pi - 1e-3, nth)
    ph = np.linspace(0, 2 * np.pi, nph)
    s = np.linspace(RIN, ROUT, ns)
    Th, Ph = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(Th) * np.cos(Ph), np.sin(Th) * np.sin(Ph), np.cos(Th)], -1)
    U = d[..., None, :] * s[None, None, :, None]
    M = member(U)
    smin = np.where(M.any(-1), s[np.argmax(M, -1)], np.nan)
    smax = np.where(M.any(-1), s[ns - 1 - np.argmax(M[..., ::-1], -1)], np.nan)
    return d, smin, smax
