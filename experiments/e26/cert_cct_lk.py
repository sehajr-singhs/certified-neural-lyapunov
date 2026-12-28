"""E26: certified clearing time from the delay certificate along the delayed fault-on trajectories (39 bus faults).
Fault-on dynamics with the PMU-delayed wide-area term exactly as experiments/e22/cct_wa_delay.py (50 Hz, latency tau,
sample-and-hold, history at the equilibrium before t = 0). Clearing at tc is certified when
  (i)  V_LK(tc) = e(tc)'P e(tc) + hM int_{tc-hM}^{tc} (s - tc + hM) (K e'(s))' W (K e'(s)) ds < 1 (the functional of
       lk_delay.py without its weight e^{beta (s - tc)} <= 1, so this is an upper bound on it), and
  (ii) e(s)'P e(s) <= 1 for every s in [tc - hM, tc] (the delayed samples used after tc come from this window),
and the post-fault delay never exceeds hM (tau + 19 ms on the 1 ms grid <= hM). Then V_LK is nonincreasing after tc and
the state and every delayed sample stay in the boxes (first-exit argument in RESULT.md). cert_cct_s = last tc before the
first failure on the 1 ms grid. e' is the fault-on vector field at the grid points (trapezoid rule), so this is a
numerical evaluation along a simulated trajectory, like the existing cert_cct numbers.
Also reported, for reference only (NOT a sound certificate under delay): first exit of e'Pe alone.
Usage: python cert_cct_lk.py <unused> <cert stem in results/e26> <hM_s> <tau_ms>[,<tau_ms>...] <tag>
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
DT = 1e-3; TF = 1.0
KFILE, STEM, HM, TAUS, TAG = sys.argv[1], sys.argv[2], float(sys.argv[3]), [int(v) for v in sys.argv[4].split(",")], sys.argv[5]
RD = os.path.join(ROOT, "results", "e26")
P_SAMP = int(round(1.0 / 50.0 / DT))


def run(args):
    bus, tau = args
    import lure_q as L, contingency as CT
    n = L.n
    P = np.load(os.path.join(RD, STEM + "_P.npy")); Wm = np.load(os.path.join(RD, STEM + "_W.npy"))
    K = np.load(os.path.join(RD, STEM + "_K.npy"))           # the certified gain (same as KFILE up to the alpha scaling)
    MD = tau; HL = MD + P_SAMP + 1
    x_eq = np.concatenate([L.d0, np.full(n, L.om0)])
    err = lambda X: np.concatenate([(X[..., 1:n] - X[..., :1]) - (L.d0[1:] - L.d0[0]), X[..., n:] - L.om0], -1)
    def held_offset(kk_):
        j = np.floor((kk_ - MD) / P_SAMP) * P_SAMP; return int(kk_ - j)
    def f(X, uwa, Pm, F, G):
        d, w = X[:n], X[n:]; dij = d[:, None] - d[None, :]
        Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
        u = np.clip(L.coff * w + uwa, -L.umax, L.umax)
        return np.concatenate([2 * np.pi * w, (Pm - u - Pe) / L.M])
    fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    X = x_eq.copy(); H = [x_eq.copy()] * HL; tr = [X.copy()]; ed = []
    for step in range(int(TF / DT)):
        Xs = H[min(held_offset(step), HL - 1)]; uwa = K @ err(Xs)
        k1 = f(X, uwa, fo["Pm"], fo["F"], fo["G"]); ed.append(k1.copy())
        k2 = f(X + DT / 2 * k1, uwa, fo["Pm"], fo["F"], fo["G"]); k3 = f(X + DT / 2 * k2, uwa, fo["Pm"], fo["F"], fo["G"])
        k4 = f(X + DT * k3, uwa, fo["Pm"], fo["F"], fo["G"])
        X = X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4); H = [X.copy()] + H[:-1]; tr.append(X.copy())
    Xs = H[min(held_offset(len(tr) - 1), HL - 1)]; ed.append(f(X, K @ err(Xs), fo["Pm"], fo["F"], fo["G"]))
    tr = np.array(tr); E = err(tr); Xd = np.array(ed)
    Ed = np.concatenate([Xd[:, 1:n] - Xd[:, :1], Xd[:, n:]], 1)          # time derivative of e
    KEd = Ed @ K.T
    Vp = np.einsum("ti,ij,tj->t", E, P, E); Vr = np.einsum("ti,ij,tj->t", KEd, Wm, KEd)
    nh = int(round(HM / DT))
    def vlk(t):
        lo = t - nh; idx = np.arange(max(lo, 0), t + 1)
        w = (idx - t) * DT + HM                                         # s - tc + hM
        trap = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1])) * DT) if len(y) > 1 else 0.0
        return float(Vp[t] + HM * trap(w * Vr[idx])), float(Vp[idx].max())
    cert = TF; vals = None
    for t in range(len(tr)):
        v, hmax = vlk(t)
        if not (v < 1 and hmax <= 1):
            cert = max(t - 1, 0) * DT; vals = dict(V_lk_at_fail=v, max_hist_Vp_at_fail=hmax); break
    out_p = np.nonzero(Vp > 1)[0]; ref = float((out_p[0] - 1) * DT) if len(out_p) else TF
    return dict(bus=bus, tau_ms=tau, cert_cct_lk_s=cert, ref_first_exit_ePe_s=ref, fail=vals)


if __name__ == "__main__":
    ok_taus = [t for t in TAUS if (t + P_SAMP - 1) * DT <= HM + 1e-12]
    bad = [t for t in TAUS if t not in ok_taus]
    t0 = time.time()
    with Pool(int(os.environ.get("E26_PROCS", str(max(1, (os.cpu_count() or 2) - 2))))) as pool:
        rows = pool.map(run, [(b, t) for t in ok_taus for b in range(1, 40)])
    summ = {}
    for t in ok_taus:
        c = [r["cert_cct_lk_s"] for r in rows if r["tau_ms"] == t]; rf = [r["ref_first_exit_ePe_s"] for r in rows if r["tau_ms"] == t]
        summ[str(t)] = dict(min_cert_s=min(c), median_cert_s=float(np.median(c)), min_ref_ePe_s=min(rf), median_ref_ePe_s=float(np.median(rf)))
    json.dump(dict(tag=TAG, K=KFILE, cert=STEM, hM_s=HM, taus_not_covered_ms=bad, summary=summ, rows=rows,
                   seconds=round(time.time() - t0, 1)), open(os.path.join(RD, f"certcct_{TAG}.json"), "w"), indent=1)
    print(TAG, json.dumps(summ), "not covered:", bad)
