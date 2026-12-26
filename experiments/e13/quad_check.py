"""Independent numerical check of quad_cert.py: evaluate Prop 2 for V = e^T P e with the repo's own SwingDynamics and
LinearDroop (saturation included) at 200k random states inside each certified ellipsoid and 50k on its boundary."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from data import load_system
from dynamics import SwingDynamics
from controller import LinearDroop
from scipy.linalg import solve_continuous_lyapunov
import quad_cert as qc
s = load_system(); n = s["n"]
dyn = SwingDynamics(s).double(); ctrl = LinearDroop(s).double()
xs = torch.tensor(qc.xstar, dtype=torch.float64)
rng = np.random.default_rng(0)
res = []
for r in json.load(open(os.path.join(ROOT, "results", "e13", "quad_cert.json"))):
    if not r.get("ok"): continue
    act = [b - 1 for b in r["buses"]]; idx = act + [n + i for i in act]; k = len(idx)
    A = qc.jacobian_full()[np.ix_(idx, idx)]
    P = solve_continuous_lyapunov((A + 0.5 * qc.BETA * np.eye(k)).T, -np.eye(k)); P = 0.5 * (P + P.T)
    Lc = np.linalg.cholesky(np.linalg.inv(P))           # e = sqrt(rho) * Lc @ u maps the unit ball onto the ellipsoid
    def sample(N, boundary):
        u = rng.standard_normal((N, k)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        if not boundary: u *= rng.random((N, 1)) ** (1.0 / k)
        return np.sqrt(r["rho"]) * u @ Lc.T
    worst = np.inf
    for boundary, N in ((False, 200000), (True, 50000)):
        E = sample(N, boundary)
        X = xs.repeat(N, 1).clone()
        X[:, idx] += torch.tensor(E)
        with torch.no_grad():
            f = dyn(X, ctrl(X))[:, idx].numpy()
        Pe = E @ P
        lie = 2 * np.sum(Pe * f, axis=1); V = np.sum(Pe * E, axis=1)
        Fp2 = -(lie + qc.BETA * V)
        worst = min(worst, float(Fp2.min()))
    rec = dict(buses=r["buses"], dim=k, min_prop2_F=worst, violations=bool(worst < 0), droop_unsaturated=r["droop_unsaturated"])
    res.append(rec); print(rec)
json.dump(res, open(os.path.join(ROOT, "results", "e13", "quad_check.json"), "w"), indent=1)
