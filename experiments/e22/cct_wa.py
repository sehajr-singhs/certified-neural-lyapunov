"""E22b: bus-fault clearing times under the wide-area controller u = sat(c w + K e) vs droop (K = 0), same 39 faults
on the rebuilt network as experiments/e16/cct_bus.py. Simulated CCT for both, and the certified CCT (first exit from the
proved set of each controller's own certificate).
Usage: python cct_wa.py <K.npy> <P.npy> <tag>
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
DT = 1e-3; TF = 1.0
KFILE, PFILE, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
RESID = sys.argv[4] if len(sys.argv) > 4 else ""          # optional trained residual (.pt from e23/train_residual.py)
GAMMA = float(os.environ.get("E23_GAMMA", "0.5"))


def load_residual():
    if not RESID: return None
    import torch
    sd = torch.load(RESID, map_location="cpu", weights_only=False)
    W = [sd[f"l{i}.weight"].double().numpy() for i in (1, 2, 3)]; b = [sd[f"l{i}.bias"].double().numpy() for i in (1, 2, 3)]
    lip = float(np.prod([np.linalg.svd(w, compute_uv=False)[0] for w in W]))
    raw = lambda E: np.tanh(np.tanh(E @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]
    z0 = raw(np.zeros((1, W[0].shape[1])))
    return (lambda E: GAMMA * (raw(E) - z0) / lip) if lip > 0 else (lambda E: 0.0 * E[:, :W[2].shape[0]])


def run(bus):
    import lure_q as L, contingency as CT
    n = L.n; K = np.load(KFILE); phi = load_residual()
    def err(X):
        return np.concatenate([(X[:, 1:n] - X[:, :1]) - (L.d0[1:] - L.d0[0]), X[:, n:] - L.om0], 1)
    def f(X, Pm, F, G):
        d, w = X[:, :n], X[:, n:]; dij = d[:, :, None] - d[:, None, :]
        Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
        E_ = err(X); u = np.clip(L.coff * w + E_ @ K.T + (phi(E_) if phi is not None else 0.0), -L.umax, L.umax)
        return np.concatenate([2 * np.pi * w, (Pm - u - Pe) / L.M], 1)
    def rk4(X, *a):
        k1 = f(X, *a); k2 = f(X + DT / 2 * k1, *a); k3 = f(X + DT / 2 * k2, *a); k4 = f(X + DT * k3, *a)
        return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    X = np.concatenate([L.d0, np.full(n, L.om0)])[None]; tr = [X[0].copy()]
    for _ in range(int(TF / DT)): X = rk4(X, fo["Pm"], fo["F"], fo["G"]); tr.append(X[0].copy())
    tr = np.array(tr)
    def stable(X0):
        X = X0.copy()
        for _ in range(20000):
            X = rk4(X, L.Pm, L.F, L.G)
            if not np.isfinite(X).all(): break
        return np.nan_to_num(np.abs(err(X)), nan=9).max(1) < 1e-3
    idx = np.arange(0, len(tr), 10); ok = stable(tr[idx])
    if ok.all(): sim, cap = TF, True
    else:
        fb = int(np.argmax(~ok))
        if fb == 0: sim, cap = 0.0, False
        else:
            fine = np.arange(idx[fb - 1], idx[fb] + 1); okf = stable(tr[fine])
            sim, cap = float((fine[okf].max() if okf.any() else idx[fb - 1]) * DT), False
    P = np.load(PFILE); E = err(tr); V = np.einsum("ti,ij,tj->t", E, P, E); out = np.nonzero(V > 1)[0]
    cert = float((out[0] - 1) * DT) if len(out) else TF
    return dict(bus=bus, sim_cct_s=sim, sim_capped=cap, cert_cct_s=cert)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("E22_PROCS", str(max(1, (os.cpu_count() or 2) - 1))))) as pool:
        rows = pool.map(run, range(1, 40))
    unc = [r for r in rows if not r["sim_capped"]]
    summ = dict(min_cert_s=min(r["cert_cct_s"] for r in rows), median_sim_s=float(np.median([r["sim_cct_s"] for r in rows])),
                min_sim_s=min(r["sim_cct_s"] for r in rows), n_capped=len(rows) - len(unc))
    os.makedirs(os.path.join(ROOT, "results", "e22"), exist_ok=True)
    json.dump(dict(tag=TAG, K=KFILE, P=PFILE, rows=rows, summary=summ, seconds=round(time.time() - t0, 1)),
              open(os.path.join(ROOT, "results", "e22", f"cct_{TAG}.json"), "w"), indent=1)
    print(TAG, json.dumps(summ))
