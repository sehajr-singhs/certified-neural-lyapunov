"""E19: drivers around integ.Lohner: exact-duration integration with step halving, NE39 systems, S containment."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ivm import IV, matmul, up
from integ import Model, Lohner


def point_state(x):
    N = len(x)
    return (np.asarray(x, float).copy(), np.eye(N), IV(np.zeros(N)))


def advance(lo, st, H, depth=0, max_depth=18, log=None):
    """Integrate exactly H seconds (H a float; halves stay exact for dyadic H). Returns (state, list of (h, Y)) or
    (None, reason)."""
    new, Y, info = lo.step(st, H)
    if new is not None:
        if log is not None: log.append((H, Y, info))
        return new, None
    if depth >= max_depth:
        return None, info
    h2 = H * 0.5
    s1, why = advance(lo, st, h2, depth + 1, max_depth, log)
    if s1 is None: return None, why
    return advance(lo, s1, h2, depth + 1, max_depth, log)


def width(st):
    xh, B, r = st
    b = IV(xh) + matmul(B, r)
    return float(2 * b.r.max())


# ---------------- NE39 ----------------
def ne39():
    sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
    import lure_q as L
    import contingency as CT
    return L, CT


class Cert:
    """S = {e : e^T P e <= 1}, e = T x - e*, checked rigorously on the doubleton set xh + B r."""

    def __init__(self, P, d0, om0):
        P = np.asarray(P, float); self.P = 0.5 * (P + P.T)
        assert np.array_equal(self.P, P), "P must be exactly symmetric"
        n = len(d0); self.n = n
        T = np.zeros((2 * n - 1, 2 * n))
        for i in range(1, n):
            T[i - 1, i] = 1.0; T[i - 1, 0] = -1.0
        for i in range(n):
            T[n - 1 + i, n + i] = 1.0
        self.T = T
        es = np.concatenate([d0[1:] - d0[0], np.full(n, om0)])
        # e* as an interval: d0[i] - d0[0] is rounded once
        self.es = IV(np.asarray(d0[1:], float)) - IV(np.asarray(d0[0], float))
        self.es = IV(np.concatenate([self.es.m, np.full(n, om0)]), np.concatenate([self.es.r, np.zeros(n)]))
        self.Pabs = np.abs(self.P)

    def vsup(self, st):
        xh, B, r = st
        D = matmul(self.T, B)                                    # interval (T B)
        c = matmul(self.T, IV(xh)) - self.es + matmul(D, IV(r.m))
        Pc = matmul(self.P, c)
        vc = (c * Pc).sum(0)
        g = matmul(IV(D.m.T, D.r.T), Pc)                          # D^T P c
        Da = D.sup_abs()
        K = Da.T @ self.Pabs @ Da                                  # entrywise upper bound of |D^T P D| (up to rounding)
        K = up(K * (1 + 2.0 ** -40))
        rr = r.r
        quad = up(float(rr @ K @ rr) * (1 + 2.0 ** -40))
        lin = up(float((g.sup_abs() * rr).sum()) * (1 + 2.0 ** -40))
        return float(np.nextafter(vc.hi() + 2 * lin + quad, np.inf))

    def vpoint(self, x):
        n = self.n; e = np.concatenate([(x[1:n] - x[0]) - (self.es.m[:n - 1]), x[n:] - self.es.m[n - 1:]])
        return float(e @ self.P @ e)
