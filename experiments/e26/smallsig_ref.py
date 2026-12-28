"""E26 sanity reference: exact lifted small-signal latency margin (same map as experiments/e25/delay_smallsig.py, copied so
nothing in e25 is touched), at 50 Hz PMU sample-and-hold and at 1000 Hz (= constant delay on the 1 ms grid), for each K.
A delay certificate valid for every h(t) in [0, hM] covers both the 50 Hz sawtooth with latency hM - 20 ms and the
constant delay hM, so hM must be below (50 Hz margin + 20 ms) and below the constant-delay margin.
Usage: python smallsig_ref.py <K.npy> [...]      writes results/e26/smallsig_ref.json
"""
import json, os, sys
import numpy as np
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16"))
import lure_q as L
n = L.n; DT = 1e-3
d0 = L.d0; dij = d0[:, None] - d0[None, :]
J = L.F * np.cos(dij) - L.G * np.sin(dij); np.fill_diagonal(J, 0)
dPe = np.diag(J.sum(1)) - J
T = np.zeros((2 * n - 1, 2 * n)); T[:n - 1, 1:n] = np.eye(n - 1); T[:n - 1, 0] = -1; T[n - 1:, n:] = np.eye(n)
Minv = np.diag(1 / L.M)
A = np.zeros((2 * n, 2 * n)); A[:n, n:] = 2 * np.pi * np.eye(n); A[n:, :n] = -Minv @ dPe; A[n:, n:] = -Minv @ np.diag(L.coff)
B = np.zeros((2 * n, n)); B[n:] = -Minv
Maug = np.zeros((3 * n, 3 * n)); Maug[:2 * n, :2 * n] = A * DT; Maug[:2 * n, 2 * n:] = B * DT
E = expm(Maug); Ad = E[:2 * n, :2 * n]; Bd = E[:2 * n, 2 * n:]


def rho(K, tau_steps, P):
    N = 2 * n; q, r = divmod(tau_steps, P); nb = q + 2; G = K @ T
    Apow = [np.eye(N)]
    for _ in range(P): Apow.append(Ad @ Apow[-1])
    S1 = sum((Apow[P - 1 - k] @ Bd for k in range(0, r)), np.zeros((N, n)))
    S2 = sum((Apow[P - 1 - k] @ Bd for k in range(r, P)), np.zeros((N, n)))
    Mz = np.zeros((N * nb, N * nb)); Mz[:N, :N] = Apow[P]
    Mz[:N, (q + 1) * N:(q + 2) * N] += S1 @ G; Mz[:N, q * N:(q + 1) * N] += S2 @ G
    Mz[N:, :-N] = np.eye(N * (nb - 1))
    ev = np.sort(np.abs(np.linalg.eigvals(Mz)))[::-1]
    ev = np.delete(ev, np.argmin(np.abs(ev - 1.0)))
    return float(ev.max()) ** (1.0 / P)


def margin(K, hz, tmax):
    P = int(round(1 / hz / DT)); last = None
    for t in range(0, tmax + 1, 2):
        if rho(K, t, P) < 1 - 1e-9: last = t
        elif t > 0: return last, t
    return last, None


def const_delay_margin(K, wmin=1e-2, wmax=2e3, npts=200001):
    """Continuous constant input delay x' = A x + B K T x(t - h): smallest h > 0 at which a root crosses s = j w.
    On the crossing, e^{j w h} is an eigenvalue of K T (j w I - A)^-1 B with modulus 1. The number of those eigenvalues
    outside the unit circle changes exactly at the crossing frequencies; each is refined by bisection."""
    G = K @ T; I = np.eye(2 * n)
    def lam(w): return np.linalg.eigvals(G @ np.linalg.solve(1j * w * I - A, B))
    cnt = lambda w: int(np.sum(np.abs(lam(w)) > 1))
    ws = np.logspace(np.log10(wmin), np.log10(wmax), npts); c = np.array([cnt(w) for w in ws])
    hs = []
    for i in np.nonzero(np.diff(c))[0]:
        lo, hi = ws[i], ws[i + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if cnt(mid) == c[i]: lo = mid
            else: hi = mid
        w = 0.5 * (lo + hi); l_ = lam(w); z = l_[np.argmin(np.abs(np.abs(l_) - 1))]
        hs.append((float(np.mod(np.angle(z), 2 * np.pi) / w), float(w), float(abs(z))))
    return (min(hs) if hs else None), hs


if __name__ == "__main__":
    out = []
    for kf in sys.argv[1:]:
        K = np.load(kf)
        last, bad = margin(K, 50.0, 300)
        rec = dict(K=os.path.relpath(kf, ROOT).replace("\\", "/"), pmu_hz=50.0, max_stable_latency_ms=last, first_unstable_latency_ms=bad,
                   note="50 Hz sample-and-hold, h in [tau, tau+20ms); grid 2 ms, capped at 300 ms")
        best, hs = const_delay_margin(K)
        # cross-check the constant-delay crossing with the exact 1 ms lifted map (P = 1) just below and above it
        chk = None
        if best is not None and best[0] < 0.35:
            t_ = int(np.floor(best[0] * 1e3))
            chk = dict(tau_ms_below=t_ - 1, rho_below=rho(K, max(t_ - 1, 0), 1), tau_ms_above=t_ + 2, rho_above=rho(K, t_ + 2, 1))
        rec.update(const_delay_margin_ms=(best[0] * 1e3 if best else None), const_delay_crossing_w=(best[1] if best else None),
                   crossings=[dict(h_ms=h * 1e3, w=w, modulus=mo) for (h, w, mo) in sorted(hs)[:6]], lifted_1ms_check=chk)
        print(json.dumps(rec), flush=True); out.append(rec)
    os.makedirs(os.path.join(ROOT, "results", "e26"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "e26", "smallsig_ref.json"), "w"), indent=1)
