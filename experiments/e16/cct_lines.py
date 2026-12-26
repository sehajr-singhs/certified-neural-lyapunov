"""E16l: N-1 line-trip contingencies. For each of the 10 most severe line-end faults found in E18 (fault at a bus, cleared
by tripping a line, so the post-fault network and equilibrium CHANGE), build and prove a certificate for the post-fault
system (same sector method, adaptive boxes, interval proof as lure_q.py / adapt.py), then read the certified clearing time
as the first exit of the saved fault-on trajectory from that proved set. Simulated CCTs come from E18.
Env: E16_IDX (comma list of contingency indices 0..9), E16_B (beta), E16_PROCS.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
Z = os.path.join(ROOT, "results", "e18", "faulton_top10.npz")
BETA = float(os.environ.get("E16_B", "0.1"))
STARTS = {0.1: [(0.7, 0.6), (0.5, 0.1), (0.4, 0.05)], 1.0: [(0.5, 0.1), (0.4, 0.05), (0.3, 0.02)]}


def certify(ci):
    import lure_q as L
    z = np.load(Z, allow_pickle=True); n = L.n
    L.F, L.G, L.Pm = z[f"post_F_{ci}"], z[f"post_G_{ci}"], z[f"post_Pm_{ci}"]
    L.d0, L.om0 = z[f"post_delta_{ci}"].astype(float), float(z[f"post_om0_{ci}"])
    head = np.maximum((L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff), 1e-4)
    pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})

    def run(dm, W):
        rec, sol = L.solve(dm, W, beta=BETA)
        if sol is None: return None
        ver = L.verify(dm, W, sol["P"], sol["lam"], beta=BETA)
        if not (ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]): return None
        return sol, float(np.linalg.slogdet(np.linalg.inv(sol["P"]))[1]), ver

    t0 = time.time(); cur = None
    for (d0_, wf) in STARTS[BETA if BETA in STARTS else 0.1]:
        W = np.maximum(head, wf); dm = {p: d0_ for p in pairs}; cur = run(dm, W)
        if cur is not None: break
    if cur is None:
        return dict(index=ci, label=str(z["labels"][ci]), sim_cct_s=float(z["cct_s"][ci]), status="no proved start point")
    grow = 1.3
    for it in range(20):
        Pinv = np.linalg.inv(cur[0]["P"]); new = {}
        for (i, j) in pairs:
            c = L.rvec(i) - L.rvec(j); ext = float(np.sqrt(c @ Pinv @ c))
            new[(i, j)] = dm[(i, j)] * grow if ext >= 0.98 * dm[(i, j)] else max(ext * 1.02, 0.02)
        Wn = W.copy()
        for i in range(n):
            ext = float(np.sqrt(Pinv[n - 1 + i, n - 1 + i])); Wn[i] = W[i] * grow if ext >= 0.98 * W[i] else max(ext * 1.02, head[i])
        r = run(new, Wn)
        if r is not None and r[1] > cur[1] + 1e-3: dm, cur, W = new, r, Wn
        else: grow = 1 + (grow - 1) / 2
        if grow < 1.02: break
    P = cur[0]["P"]; E = z["e"][ci]
    V = np.einsum("ti,ij,tj->t", E, P, E); out = np.nonzero(V > 1)[0]
    cert = float((out[0] - 1) * 1e-3) if len(out) else float((len(E) - 1) * 1e-3)
    np.save(os.path.join(ROOT, "results", "e16", f"line_P_{ci}_b{BETA:g}.npy"), P)
    return dict(index=ci, label=str(z["labels"][ci]), sim_cct_s=float(z["cct_s"][ci]), cert_cct_s=cert,
                ratio=cert / float(z["cct_s"][ci]), logdet=cur[1], verified=cur[2], post_om0=L.om0,
                seconds=round(time.time() - t0, 1), **L.extents(P))


if __name__ == "__main__":
    idx = [int(v) for v in os.environ.get("E16_IDX", "0,1,2,3,4,5,6,7,8,9").split(",")]
    with Pool(int(os.environ.get("E16_PROCS", "3"))) as pool:
        rows = pool.map(certify, idx)
    for r in rows: print(json.dumps({k: v for k, v in r.items() if k not in ("rel_angle_extent_rad", "freq_extent_hz")}, default=float), flush=True)
    json.dump(dict(beta=BETA, rows=rows), open(os.path.join(ROOT, "results", "e16", f"cct_lines_b{BETA:g}_{'-'.join(map(str, idx))}.json"), "w"), indent=1, default=float)
