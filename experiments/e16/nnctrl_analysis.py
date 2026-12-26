"""Why the learned controller cannot be certified by sector bounds: one-sided slopes at 0 and the worst-case linearization."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
out = {}
for ck in ("rnn_lyap_seed0.pt", "rnn_lyap_fixed_seed0.pt"):
    os.environ["E16_CKPT"] = ck
    import importlib, lure_q as L
    importlib.reload(L)
    import neural_ctrl as N
    N = importlib.reload(N)
    n = L.n; d0 = N.d0
    def rate(g):
        J = np.zeros((2 * n, 2 * n)); J[:n, n:] = 2 * np.pi * np.eye(n); dij = d0[:, None] - d0[None, :]
        Cm = L.F * np.cos(dij) - L.G * np.sin(dij)
        for i in range(n):
            for k in range(n): J[n + i, k] = -(Cm[i].sum() - Cm[i, i]) / L.M[i] if k == i else Cm[i, k] / L.M[i]
        J[n:, n:] = -np.diag(g / L.M); ev = np.linalg.eigvals(J); ev = ev[np.abs(ev) > 1e-9]; return float(max(ev.real))
    eps = 1e-6
    right = [float((N.u(i, N.om0 + eps) - N.u(i, N.om0)) / eps) for i in range(n)]
    left = [float((N.u(i, N.om0) - N.u(i, N.om0 - eps)) / eps) for i in range(n)]
    lo = np.minimum(right, left); hi = np.maximum(right, left)
    out[ck] = dict(slope_right=right, slope_left=left, max_real_eig_lower_sector=rate(lo), max_real_eig_upper_sector=rate(hi),
                   droop_gain=L.coff.tolist(), max_real_eig_droop=rate(L.coff))
json.dump(out, open(os.path.join(ROOT, "results", "e16", "nnctrl_analysis.json"), "w"), indent=1)
print(json.dumps({k: (round(v["max_real_eig_lower_sector"], 6), round(v["max_real_eig_upper_sector"], 3)) for k, v in out.items()}))
