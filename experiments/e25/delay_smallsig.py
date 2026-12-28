"""E25b: small-signal delay margin of u = sat(c w + alpha K e(t_j)), PMU at E25_HZ, latency tau.
Exact: linearize at the equilibrium (inside saturation), discretize the plant with step dt = 1 ms (matrix exponential),
and model the PMU sample-and-hold + latency as a shift register; the closed loop is then a linear map whose spectral radius
decides stability. Reports the largest stable latency on a grid for each K file and gain scale alpha.
Usage: python delay_smallsig.py <K.npy> [<K.npy> ...]   env E25_HZ (50), E25_ALPHAS (1,0.5,0.25,0.1)
"""
import json, os, sys
import numpy as np
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(sys.argv[0] if "__file__" not in globals() else __file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16"))
import lure_q as L
n = L.n; DT = 1e-3; HZ = float(os.environ.get("E25_HZ", "50")); P = int(round(1 / HZ / DT))
ALPHAS = [float(a) for a in os.environ.get("E25_ALPHAS", "1,0.5,0.25,0.1").split(",")]
TAUS = list(range(0, int(os.environ.get("E25_TMAX", "200")) + 1, 2))
# linearization in x = (delta (n), w (n)); e = T x with T mapping to (rel angles, w)
d0 = L.d0; dij = d0[:, None] - d0[None, :]
J = L.F * np.cos(dij) - L.G * np.sin(dij); np.fill_diagonal(J, 0)
dPe = np.diag(J.sum(1)) - J                              # dPe_i/d delta_j
T = np.zeros((2 * n - 1, 2 * n)); T[:n - 1, 1:n] = np.eye(n - 1); T[:n - 1, 0] = -1; T[n - 1:, n:] = np.eye(n)
u0 = L.coff * L.om0; assert np.all(np.abs(u0) < L.umax)
Minv = np.diag(1 / L.M)
A = np.zeros((2 * n, 2 * n)); A[:n, n:] = 2 * np.pi * np.eye(n); A[n:, :n] = -Minv @ dPe; A[n:, n:] = -Minv @ np.diag(L.coff)
B = np.zeros((2 * n, n)); B[n:] = -Minv
# the common angle mode is a pure integrator of the common w (e excludes it): project it out by working in e-like coords
Ad = expm(A * DT); Bd = np.linalg.solve(A + 1e-12 * np.eye(2 * n), (Ad - np.eye(2 * n))) @ B if False else None
# robust ZOH discretization via augmented exponential
Maug = np.zeros((3 * n, 3 * n)); Maug[:2 * n, :2 * n] = A * DT; Maug[:2 * n, 2 * n:] = B * DT
E = expm(Maug); Ad = E[:2 * n, :2 * n]; Bd = E[:2 * n, 2 * n:]
def rho(K, tau_steps):
    """Spectral radius per step of the exact lifted map over one PMU period. tau = q P + r. Between samples the plant is
    the ZOH-discretized linearization; the delivered sample switches from x((m-q-1)P) to x((m-q)P) at step mP + r.
    Lifted state (x(mP), x((m-1)P), ..., x((m-q-1)P))."""
    N = 2 * n; q, r = divmod(tau_steps, P); nb = q + 2
    G = K @ T
    Apow = [np.eye(N)]
    for _ in range(P): Apow.append(Ad @ Apow[-1])
    S1 = sum((Apow[P - 1 - k] @ Bd for k in range(0, r)), np.zeros((N, n)))
    S2 = sum((Apow[P - 1 - k] @ Bd for k in range(r, P)), np.zeros((N, n)))
    Mz = np.zeros((N * nb, N * nb))
    Mz[:N, :N] = Apow[P]
    Mz[:N, (q + 1) * N:(q + 2) * N] += S1 @ G          # x((m-q-1)P)
    Mz[:N, q * N:(q + 1) * N] += S2 @ G                # x((m-q)P)
    Mz[N:, :-N] = np.eye(N * (nb - 1))
    ev = np.sort(np.abs(np.linalg.eigvals(Mz)))[::-1]
    i1 = np.argmin(np.abs(ev - 1.0)); ev = np.delete(ev, i1)   # common-angle integrator (exactly 1)
    return float(ev.max()) ** (1.0 / P)
out = []
for kf in sys.argv[1:]:
    K0 = np.load(kf)
    for a in ALPHAS:
        K = a * K0; stable = []
        for t in TAUS:
            r = rho(K, t); stable.append(r < 1 - 1e-9)
            if not stable[-1] and t > 0 and not any(stable[-5:-1]): break
        last = max([t for t, s in zip(TAUS, stable) if s], default=None)
        first_bad = next((t for t, s in zip(TAUS, stable) if not s), None)
        rec = dict(K=os.path.basename(kf), alpha=a, pmu_hz=HZ, max_stable_latency_ms=last, first_unstable_latency_ms=first_bad,
                   K_norm2=float(np.linalg.norm(K, 2)))
        print(json.dumps(rec), flush=True); out.append(rec)
os.makedirs(os.path.join(ROOT, "results", "e25"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "e25", f"delay_smallsig_hz{HZ:g}.json"), "w"), indent=1)
