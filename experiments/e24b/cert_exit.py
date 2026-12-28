"""E24b: sublevel-set exit time of a wide-area design, the same rule as experiments/e22/cct_wa.py cert_cct_s:
classical fault-on trajectory under u = sat(c w + K e) (RK4, 1 ms, no delay), cert = last time before e' P e > 1.
Used for the kn24 q0.02 design, which has no cct_wn_*.json in results/e22 (so its P has not been through the e22
certification run in this repo; the exit time here is the sublevel-set rule only, NOT an interval-proved CCT).
The same code is run on wr_k60d07_a0.2 and wa_k60_d0.5_w4 to check it reproduces their cert_cct_s exactly.
Usage: python cert_exit.py   writes results/e24b/cert_exit.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
import lure_q as L, contingency as CT
DT = 1e-3; TF = 1.0
DESIGNS = {"kn24_q0.02": ("results/e25/kn24_q0.02_K.npy", "results/e25/kn24_q0.02_P.npy", None),
           "wr_k60d07_a0.2": ("results/e22/wr_k60d07_a0.2_K.npy", "results/e22/wr_k60d07_a0.2_P.npy",
                              "results/e22/cct_wr_k60d07_a0.2.json"),
           "wa_k60_d0.5_w4": ("results/e22/wa_k60_d0.5_w4_K.npy", "results/e22/wa_k60_d0.5_w4_P.npy",
                              "results/e22/cct_wa_k60_d0.5_w4.json")}


def exit_time(K, P, bus):
    n = L.n
    def err(X):
        return np.concatenate([(X[:, 1:n] - X[:, :1]) - (L.d0[1:] - L.d0[0]), X[:, n:] - L.om0], 1)
    def f(X, Pm, F, G):
        d, w = X[:, :n], X[:, n:]; dij = d[:, :, None] - d[:, None, :]
        Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
        u = np.clip(L.coff * w + err(X) @ K.T, -L.umax, L.umax)
        return np.concatenate([2 * np.pi * w, (Pm - u - Pe) / L.M], 1)
    def rk4(X, *a):
        k1 = f(X, *a); k2 = f(X + DT / 2 * k1, *a); k3 = f(X + DT / 2 * k2, *a); k4 = f(X + DT * k3, *a)
        return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    X = np.concatenate([L.d0, np.full(n, L.om0)])[None]; tr = [X[0].copy()]
    for _ in range(int(TF / DT)):
        X = rk4(X, fo["Pm"], fo["F"], fo["G"]); tr.append(X[0].copy())
    E = err(np.array(tr)); V = np.einsum("ti,ij,tj->t", E, P, E); out = np.nonzero(V > 1)[0]
    return float((out[0] - 1) * DT) if len(out) else TF


if __name__ == "__main__":
    res = {}
    for name, (kf, pf, ref) in DESIGNS.items():
        K = np.load(os.path.join(ROOT, kf)); P = np.load(os.path.join(ROOT, pf))
        rows = [dict(bus=b, cert_exit_s=exit_time(K, P, b)) for b in range(1, 40)]
        d = dict(K=kf, P=pf, rows=rows, min_s=min(r["cert_exit_s"] for r in rows))
        if ref:
            refr = {r["bus"]: r["cert_cct_s"] for r in json.load(open(os.path.join(ROOT, ref)))["rows"]}
            d["reference"] = ref
            d["max_abs_diff_vs_reference_s"] = max(abs(r["cert_exit_s"] - refr[r["bus"]]) for r in rows)
        res[name] = d
        print(name, d["min_s"], d.get("max_abs_diff_vs_reference_s"), flush=True)
    os.makedirs(os.path.join(ROOT, "results", "e24b"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "e24b", "cert_exit.json"), "w"), indent=1)
