"""E16d: independent checks of the E16 certificate with the real saturating dynamics (not the sector model).
1. 400k states in {V <= 1} (half on the boundary shell, half inside), every generator's angle given a random common shift:
   dV/dt + beta V <= 0 must hold at every one.
2. Coverage of the simulated true region along the 500 E15 directions: scale reached by E16 vs E13 vs simulation.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L
from cct import f, err

n = L.n; d0, om0 = L.d0, L.om0
PFILE = os.environ.get("E16_P", "lure_P.npy"); BETA = float(os.environ.get("E16_B", "1.0"))
P = np.load(os.path.join(ROOT, "results", "e16", PFILE)); k = P.shape[0]
rng = np.random.default_rng(1)
Lc = np.linalg.cholesky(np.linalg.inv(P))
worst = -np.inf; N = 400000; B = 20000
for b in range(N // B):
    U = rng.standard_normal((B, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    rad = np.where(rng.random(B) < 0.5, 1.0, rng.random(B) ** (1 / k))
    E = (U * rad[:, None]) @ Lc.T
    X = np.zeros((B, 2 * n)); shift = rng.uniform(-np.pi, np.pi, B)
    X[:, 0] = d0[0] + shift; X[:, 1:n] = d0[1:] + shift[:, None] + E[:, :n - 1]; X[:, n:] = om0 + E[:, n - 1:]
    Xd = f(X, L.F, L.G)
    Ed = np.concatenate([Xd[:, 1:n] - Xd[:, :1], Xd[:, n:]], 1)
    e = err(X, d0)
    val = 2 * np.einsum("bi,ij,bj->b", e, P, Ed) + BETA * np.einsum("bi,ij,bj->b", e, P, e)
    worst = max(worst, float(val.max()))
print("max of dV/dt + beta V over 400k states in {V<=1}:", worst)

# coverage along the E15 directions (those were generated with rng(0) in the E13 metric)
P13 = np.load(os.path.join(ROOT, "results", "e13", "quad_full_P.npy"))
rho13 = json.load(open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json")))["final"]["rho"]
s_true = np.load(os.path.join(ROOT, "results", "e15", "true_roa_full_s.npy")); Nd = len(s_true)
r0 = np.random.default_rng(0); U = r0.standard_normal((Nd, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
D = U @ np.linalg.cholesky(np.linalg.inv(P13)).T           # E13 metric: V13(D) = 1
s16 = 1 / np.sqrt(np.einsum("bi,ij,bj->b", D, P, D)); s13 = np.full(Nd, np.sqrt(rho13))
cov16, cov13 = s16 / s_true, s13 / s_true
out = dict(certificate=PFILE, beta=BETA, sample_check_max=worst, sample_check_pass=bool(worst <= 0), directions=Nd,
           coverage_e16_median=float(np.median(cov16)), coverage_e16_min=float(cov16.min()), coverage_e16_max=float(cov16.max()),
           coverage_e13_median=float(np.median(cov13)), gain_median=float(np.median(cov16 / cov13)),
           note="coverage = certified scale / simulated scale along the same direction; must be <= 1 for a sound certificate "
                "(the simulated scale is itself an estimate)")
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "results", "e16", "check_" + PFILE.replace(".npy", "") + ".json"), "w"), indent=1)
