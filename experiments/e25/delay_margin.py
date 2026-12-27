"""E25: certified PMU-latency margin for the wide-area controller, from the E23 cone certificate.

E23 proves: with u = sat(c w + K e + phi), V = e^T P e decreases (dV/dt <= -beta V) on {V <= 1} for every input phi with
||phi|| <= gamma ||e(t)||, and the saturation-input boxes hold for ||phi|| <= gamma sup_{V<=1} ||e||.
A PMU-delayed wide-area term is K e(t_j) = K e(t) + phi(t), phi = K (e(t_j) - e(t)), with staleness t - t_j <= h
(latency + one reporting period). While the trajectory is in {V <= 1}, |de_c/dt| <= G_c (bounded below, saturation
keeps u bounded whatever phi is), so ||phi|| <= h * Dmax, Dmax = sup_{|x_c| <= G_c} ||K x||  (bounded by min of
||K||_2 ||G||_2 and the exact box maximum computed by vertex enumeration over signs is too large, so we use
||K diag(G)||_F as an upper bound of the box sup and ||K||_2 ||G||_2, taking the smaller).
On the boundary V = 1, ||e|| >= 1/sqrt(lambda_max(P)), so if h * Dmax <= gamma / sqrt(lambda_max(P)) the cone bound
holds there, dV/dt <= -beta < 0, and {V <= 1} is forward invariant (first-exit argument; the delayed states used are
all inside the set before a first exit). The box condition holds a fortiori. This gives a certified latency h*:
the proved set is never left. It does NOT prove convergence to the equilibrium under delay (only to the region where
gamma ||e|| < h Dmax), which we check by simulation (cct_wa_delay.py).
Usage: python delay_margin.py <tag>   (needs results/e22/<tag>.json, <tag>_K.npy, <tag>_gamma.json, <tag>_gamma_P.npy)
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16"))
import lure_q as L
n = L.n; TAG = sys.argv[1]; R = os.path.join(ROOT, "results", "e22")
K = np.load(os.path.join(R, TAG + "_K.npy")); P = np.load(os.path.join(R, TAG + "_gamma_P.npy"))
gamma = json.load(open(os.path.join(R, TAG + "_gamma.json")))["gamma_proved"]
Pinv = np.linalg.inv(P)
sup = lambda c: float(np.sqrt(c @ Pinv @ c))           # exact sup of |c^T e| over {e^T P e <= 1}
k = 2 * n - 1
def unit(i): v = np.zeros(k); v[i] = 1; return v
def rel(i):   # delta_i - delta_1 deviation (i = 0 is the reference machine: 0)
    return unit(i - 1) if i > 0 else np.zeros(k)
def frq(i): return unit(n - 1 + i)
# rate bounds G_c
G = np.zeros(k)
for i in range(1, n):                                   # d/dt (delta_i - delta_1) = 2 pi (w_i - w_1)
    G[i - 1] = 2 * np.pi * sup(frq(i) - frq(0))
u0 = np.clip(L.coff * L.om0, -L.umax, L.umax)
for i in range(n):                                      # dw_i/dt = (-(u_i - u0_i) - (Pe_i - Pe0_i)) / M_i
    dPe = 0.0
    for j in range(n):
        if j == i or (L.F[i, j] == 0 and L.G[i, j] == 0): continue
        x = sup(rel(i) - rel(j))                        # |deviation of delta_i - delta_j|
        dPe += np.hypot(L.F[i, j], L.G[i, j]) * x       # |sin/cos combination change| <= hypot * |x|
    du = L.umax[i] + abs(u0[i])
    G[n - 1 + i] = (du + dPe) / L.M[i]
Dmax = min(float(np.linalg.norm(K, 2) * np.linalg.norm(G)), float(np.linalg.norm(K * G[None, :], "fro")))
lmax = float(np.linalg.eigvalsh(P).max())
hstar = gamma / np.sqrt(lmax) / Dmax
out = dict(tag=TAG, gamma=gamma, lambda_max_P=lmax, min_boundary_norm=1 / np.sqrt(lmax), K_norm2=float(np.linalg.norm(K, 2)),
           rate_bounds=G.round(4).tolist(), Dmax=Dmax, certified_staleness_ms=1e3 * hstar)
os.makedirs(os.path.join(ROOT, "results", "e25"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "e25", f"delay_margin_{TAG}.json"), "w"), indent=1)
print(json.dumps({k_: v for k_, v in out.items() if k_ != "rate_bounds"}))
