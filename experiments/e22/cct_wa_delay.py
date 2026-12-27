"""E22c: simulated bus-fault CCT of the wide-area controller when the wide-area term K e comes from PMUs.
The local droop term c w stays instantaneous (local measurement). The wide-area term uses a PMU sample taken at
reporting rate E22_PMU_HZ and delivered E22_DELAY_MS later, held constant until the next delivery:
    u(t) = sat(c w(t) + K e(t_j)),   t_j = latest sample time with t_j + tau <= t.
Same 39 faults, network and stability test as cct_wa.py. The certificate assumes no delay, so only simulated CCT is
reported here (cert_cct_s is the no-delay certificate exit time along the delayed trajectory, for reference only).
Usage: python cct_wa_delay.py <K.npy> <P.npy> <tag>      env E22_DELAY_MS (default 100), E22_PMU_HZ (default 50)
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
DT = 1e-3; TF = 1.0
KFILE, PFILE, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
M_DELAY = int(round(float(os.environ.get("E22_DELAY_MS", "100")) * 1e-3 / DT))
P_SAMP = max(1, int(round(1.0 / float(os.environ.get("E22_PMU_HZ", "50")) / DT)))
HL = M_DELAY + P_SAMP + 1            # history length needed


def run(bus):
    import lure_q as L, contingency as CT
    n = L.n; K = np.load(KFILE)
    x_eq = np.concatenate([L.d0, np.full(n, L.om0)])
    def err(X):
        return np.concatenate([(X[..., 1:n] - X[..., :1]) - (L.d0[1:] - L.d0[0]), X[..., n:] - L.om0], -1)
    def held_offset(k):
        # global step k -> how many steps back the delivered sample is (in [M_DELAY, M_DELAY + P_SAMP - 1])
        j = np.floor((k - M_DELAY) / P_SAMP) * P_SAMP
        return (k - j).astype(int)
    def f(X, uwa, Pm, F, G):
        d, w = X[:, :n], X[:, n:]; dij = d[:, :, None] - d[:, None, :]
        Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
        u = np.clip(L.coff * w + uwa, -L.umax, L.umax)
        return np.concatenate([2 * np.pi * w, (Pm - u - Pe) / L.M], 1)
    def rk4(X, uwa, *a):
        k1 = f(X, uwa, *a); k2 = f(X + DT / 2 * k1, uwa, *a); k3 = f(X + DT / 2 * k2, uwa, *a); k4 = f(X + DT * k3, uwa, *a)
        return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    def sim(X0, H0, k0, nsteps, Pm, F, G, keep=False, stop_tol=None):
        """X0 (B,2n); H0 (B,HL,2n) ring of past states, H0[:, 0] = state at step k0 (newest first); k0 (B,) global step."""
        X = X0.copy(); H = H0.copy(); k = k0.copy(); out = [X[0].copy()] if keep else None
        b = np.arange(len(X))
        for _ in range(nsteps):
            off = np.minimum(held_offset(k), HL - 1)
            Xs = H[b, off]; uwa = err(Xs) @ K.T
            X = rk4(X, uwa, Pm, F, G)
            if not np.isfinite(X).all(): X = np.nan_to_num(X, nan=1e3, posinf=1e3, neginf=-1e3)
            H = np.concatenate([X[:, None], H[:, :-1]], 1); k = k + 1
            if keep: out.append(X[0].copy())
        return X, H, k, (np.array(out) if keep else None)
    fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    X0 = x_eq[None]; H0 = np.repeat(x_eq[None, None], HL, 1); k0 = np.zeros(1, int)
    # fault-on trajectory, storing the state history so each clearing time restarts with the right PMU buffer
    X = X0; H = H0; k = k0; tr = [X0[0].copy()]; hist = [H0[0].copy()]
    for _ in range(int(TF / DT)):
        X, H, k, _ = sim(X, H, k, 1, fo["Pm"], fo["F"], fo["G"]); tr.append(X[0].copy()); hist.append(H[0].copy())
    tr = np.array(tr); hist = np.array(hist)
    def stable(idx):
        Xf, _, _, _ = sim(tr[idx], hist[idx], np.array(idx), 20000, L.Pm, L.F, L.G)
        return np.abs(err(Xf)).max(1) < 1e-3
    idx = np.arange(0, len(tr), 10); ok = stable(idx)
    if ok.all(): simc, cap = TF, True
    else:
        fb = int(np.argmax(~ok))
        if fb == 0: simc, cap = 0.0, False
        else:
            fine = np.arange(idx[fb - 1], idx[fb] + 1); okf = stable(fine)
            simc, cap = float((fine[okf].max() if okf.any() else idx[fb - 1]) * DT), False
    P = np.load(PFILE); E = err(tr); V = np.einsum("ti,ij,tj->t", E, P, E); outv = np.nonzero(V > 1)[0]
    cert = float((outv[0] - 1) * DT) if len(outv) else TF
    return dict(bus=bus, sim_cct_s=simc, sim_capped=cap, cert_cct_nodelay_ref_s=cert)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("E22_PROCS", str(max(1, (os.cpu_count() or 2) - 1))))) as pool:
        rows = pool.map(run, range(1, 40))
    summ = dict(delay_ms=M_DELAY * DT * 1e3, pmu_hz=1.0 / (P_SAMP * DT), median_sim_s=float(np.median([r["sim_cct_s"] for r in rows])),
                min_sim_s=min(r["sim_cct_s"] for r in rows), n_capped=sum(r["sim_capped"] for r in rows))
    os.makedirs(os.path.join(ROOT, "results", "e22"), exist_ok=True)
    json.dump(dict(tag=TAG, K=KFILE, P=PFILE, rows=rows, summary=summ, seconds=round(time.time() - t0, 1)),
              open(os.path.join(ROOT, "results", "e22", f"cctdelay_{TAG}.json"), "w"), indent=1)
    print(TAG, json.dumps(summ))
