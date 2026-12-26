"""E19: minimal rigorous interval arithmetic on numpy arrays in midpoint-radius form.

An interval is a pair (m, r) of float64 arrays meaning the set [m - r, m + r] (real numbers). Every operation returns a
(m, r) that CONTAINS the exact real result for every choice of real inputs in the input intervals.

Rounding is handled conservatively (round-to-nearest hardware, no directed rounding needed):
  * the midpoint is the float result of the operation; its distance to the exact result of the same operation on the
    float midpoints is at most u |m| per elementary op (u = 2^-53), and at most gamma_n sum |terms| for an n-term sum
    or dot product (Higham, Thm 3.1 / 4.3), with gamma_n = n u / (1 - n u);
  * every radius is a sum of nonnegative float terms, each computed with relative error at most a few u, so the
    computed radius is multiplied by FAC = 1 + 2^-44 (covers the relative error of up to ~500 roundings), and a tiny
    absolute term TINY = 2^-1000 is added to cover underflow.
sin / cos of float arguments come from numpy (libm); they are assumed accurate to LIBM_ABS = 4 * 2^-52 absolute
(|sin|, |cos| <= 1, so 4 ulp(1)), an assumption checked against mpmath at 50 digits in validate.py.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np

U = 2.0 ** -53
FAC = 1.0 + 2.0 ** -44
TINY = 2.0 ** -1000
LIBM_ABS = 4 * 2.0 ** -52


def gam(n):
    return (n + 1) * U / (1 - (n + 1) * U)


def up(r):
    return r * FAC + TINY


class IV:
    __slots__ = ("m", "r")

    def __init__(self, m, r=None):
        self.m = np.asarray(m, float)
        self.r = np.zeros_like(self.m) if r is None else np.asarray(r, float)

    # ---------- construction / views ----------
    @staticmethod
    def hull(lo, hi):
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        m = 0.5 * lo + 0.5 * hi
        r = np.maximum(hi - m, m - lo)          # rounding of hi - m: covered by up
        return IV(m, up(r + U * np.abs(m)))

    def lo(self):
        return np.nextafter(self.m - self.r, -np.inf)

    def hi(self):
        return np.nextafter(self.m + self.r, np.inf)

    def sup_abs(self):
        return np.nextafter(np.abs(self.m) + self.r, np.inf)

    def __getitem__(self, k):
        return IV(self.m[k], self.r[k])

    def __setitem__(self, k, v):
        self.m[k] = v.m; self.r[k] = v.r

    def copy(self):
        return IV(self.m.copy(), self.r.copy())

    @property
    def shape(self):
        return self.m.shape

    # ---------- arithmetic ----------
    def __add__(a, b):
        if not isinstance(b, IV): b = IV(b)
        m = a.m + b.m
        return IV(m, up(a.r + b.r + U * np.abs(m)))

    __radd__ = __add__

    def __neg__(a):
        return IV(-a.m, a.r)

    def __sub__(a, b):
        if not isinstance(b, IV): b = IV(b)
        m = a.m - b.m
        return IV(m, up(a.r + b.r + U * np.abs(m)))

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, IV):
            b = np.asarray(b, float); m = a.m * b
            return IV(m, up(a.r * np.abs(b) + U * np.abs(m)))
        m = a.m * b.m
        return IV(m, up(np.abs(a.m) * b.r + a.r * (np.abs(b.m) + b.r) + U * np.abs(m)))

    __rmul__ = __mul__

    def div_float(a, c):
        """a / c for a float array c with c != 0 (exact float divisor)."""
        c = np.asarray(c, float); m = a.m / c
        return IV(m, up(a.r / np.abs(c) + U * np.abs(m)))

    def sum(a, axis):
        n = a.m.shape[axis]
        m = a.m.sum(axis)
        return IV(m, up(a.r.sum(axis) * (1 + gam(n)) + gam(n) * np.abs(a.m).sum(axis) + U * np.abs(m)))

    def subset_of(a, b):
        """True where a is inside the INTERIOR of b (rigorous)."""
        return (a.lo() > b.lo()) & (a.hi() < b.hi())


def iv_sin_cos(x):
    """Rigorous enclosures of sin and cos on the interval x: sin(m + t) = sin m + cos(m) t + R, |R| <= t^2 / 2."""
    s = np.sin(x.m); c = np.cos(x.m)
    q = 0.5 * x.r * x.r
    rs = up(np.minimum(np.abs(c) * x.r + q + LIBM_ABS * (1 + x.r), 2.0) + LIBM_ABS)
    rc = up(np.minimum(np.abs(s) * x.r + q + LIBM_ABS * (1 + x.r), 2.0) + LIBM_ABS)
    return IV(s, rs), IV(c, rc)


def matmul(A, B):
    """Interval matrix product (either factor may be a float array). Uses the Rump midpoint-radius bound:
    |A B - mA mB| <= |mA| rB + rA (|mB| + rB), plus the float error gamma_n |mA| |mB| of computing mA mB."""
    Ai = A if isinstance(A, IV) else IV(A)
    Bi = B if isinstance(B, IV) else IV(B)
    n = Ai.m.shape[-1]
    m = Ai.m @ Bi.m
    aA = np.abs(Ai.m); aB = np.abs(Bi.m)
    r = aA @ Bi.r + Ai.r @ (aB + Bi.r)
    r = r * (1 + gam(n)) + gam(n) * (aA @ aB) + U * np.abs(m)
    return IV(m, up(r))


def const(x):
    """Interval around a real constant given as a float that may be off by half an ulp (e.g. 2 pi)."""
    x = np.asarray(x, float)
    return IV(x, up(2 * U * np.abs(x)))


TWO_PI = IV(np.float64(2 * np.pi), np.float64(2 * np.pi) * 2 * U)   # float(2 pi) is within half an ulp of 2 pi
