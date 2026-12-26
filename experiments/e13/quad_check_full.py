"""Independent check of the full-system certificate (quad_cert_full.py, 'final'): 300k random states inside
{V <= rho} and 100k on its boundary, mapped to the full 20-D state (all ten generators moving, plus a random uniform
angle shift, which the model must ignore), evaluated with the repo's own SwingDynamics + LinearDroop (saturating)."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from data import load_system
from dynamics import SwingDynamics
from controller import LinearDroop
import quad_cert as qc
s = load_system(); n = s["n"]
dyn = SwingDynamics(s).double(); ctrl = LinearDroop(s).double()
P = np.load(os.path.join(ROOT, "results", "e13", "quad_full_P.npy")); k = P.shape[0]
rho = json.load(open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json")))["final"]["rho"]
xs = np.asarray(qc.xstar, dtype=np.float64)
T = np.zeros((k, 2 * n))
for i in range(1, n): T[i - 1, i] = 1.0; T[i - 1, 0] = -1.0
for i in range(n): T[(n - 1) + i, n + i] = 1.0
Lc = np.linalg.cholesky(np.linalg.inv(P)); rng = np.random.default_rng(1); worst = np.inf; tot = 0
for boundary, N in ((False, 300000), (True, 100000)):
    u = rng.standard_normal((N, k)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    if not boundary: u *= rng.random((N, 1)) ** (1 / k)
    E = np.sqrt(rho) * u @ Lc.T
    X = np.tile(xs, (N, 1))
    X[:, 1:n] += E[:, :n - 1]                          # relative angles (delta_1 kept)
    X[:, n:] += E[:, n - 1:]
    X[:, :n] += rng.uniform(-np.pi, np.pi, (N, 1))     # uniform angle shift: must not matter
    with torch.no_grad():
        f = dyn(torch.tensor(X), ctrl(torch.tensor(X))).numpy()
    fe = f @ T.T
    Pe = E @ P
    Fp2 = -(2 * np.sum(Pe * fe, 1) + 1.0 * np.sum(Pe * E, 1))
    worst = min(worst, float(Fp2.min())); tot += N
res = dict(states=tot, min_prop2_F=worst, violation=bool(worst < 0))
print(res); json.dump(res, open(os.path.join(ROOT, "results", "e13", "quad_check_full.json"), "w"), indent=1)
