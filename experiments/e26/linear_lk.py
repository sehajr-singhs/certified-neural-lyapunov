"""E26 diagnostic: the same LK / Park delay LMI on the LINEARIZED closed loop (no sector uncertainty, saturation slope 1,
couplings at their equilibrium slopes). Separates the two sources of conservatism:
  exact small-signal margin  vs  linear LK margin   = cost of the LK functional (fast-varying delay, Jensen/Park)
  linear LK margin           vs  sector LK margin   = cost of the sector (S-procedure) model of the nonlinearities.
P-form, input-derivative R = K'WK (the form of lk_delay.py) and a full-state R, so the cost of the projection
restriction is measured too (input-derivative R = K'WK vs full-state R). Float check only (diagnostic, not a proof).
Usage: python linear_lk.py <K.npy> [...]    writes results/e26/linear_lk.json
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lk_delay as D
L = D.L; n, k = D.n, D.k; BETA = D.BETA


def lin(K):
    Mt = D.mats(K); mc = Mt["mc"]
    slope = np.zeros(Mt["m"])
    for o, (i, j, lo, hi) in enumerate(L.coupling_sectors(D.DM)):
        dd = L.d0[i] - L.d0[j]; slope[o] = L.F[i, j] * np.cos(dd) - L.G[i, j] * np.sin(dd)
    slope[mc:] = 1.0
    A = Mt["A0"] + Mt["B"] @ np.diag(slope) @ Mt["C"]; Bd = -Mt["B"] @ np.diag(slope) @ Mt["Sel"] @ K
    return A, Bd


def feas_p(A, Bd, hM, K, beta=BETA, full=False):
    """P-form LMI for e' = A e + Bz zeta, zeta = K e - K e(t - h), Bd = Bz K. Input-derivative form (R = K'WK, as in
    lk_delay.py) or, with full=True, a full-state R with eta = e - e(t - h) (Jensen)."""
    As = D.SC @ A @ D.SI; fx = np.exp(-beta * hM)
    if full:
        Bs = D.SC @ Bd @ D.SI; d = k
        Gam = np.hstack([As, Bs]); Proj = Gam
    else:
        Bz = D.SC @ (Bd @ np.linalg.pinv(K)) ; d = n           # Bd = Bz K  (Bz = -B diag(a) Sel has rank n)
        Gam = np.hstack([As, Bz]); Proj = (K @ D.SI) @ Gam
    nz = k + d; E1 = np.hstack([np.eye(k), np.zeros((k, d))]); E3 = np.hstack([np.zeros((d, k)), np.eye(d)])
    P = cp.Variable((k, k), symmetric=True); R = cp.Variable((d, d), symmetric=True)
    N = E1.T @ P @ Gam + Gam.T @ P @ E1 + beta * E1.T @ P @ E1 + hM ** 2 * Proj.T @ R @ Proj - fx * E3.T @ R @ E3
    cons = [P >> np.eye(k), R >> 0, 0.5 * (N + N.T) << -1e-6 * np.eye(nz), P << 1e7 * np.eye(k)]
    prob = cp.Problem(cp.Minimize(0), cons)
    try: prob.solve(solver="CLARABEL", max_iter=300)
    except Exception: return False
    return prob.status == "optimal" and P.value is not None


def feas_range(A, Bd, tau, hM, beta=BETA):
    """Delay-RANGE LMI, h(t) in [tau, hM] (Park/Shao style), linear model e' = A1 e + A2 e(t-h), A1 = A + Bd, A2 = -Bd.
    V = e'Pe + int_{t-tau}^t e^{b(s-t)} e'S1e + int_{t-hM}^{t-tau} e^{b(s-t)} e'S2e + tau int int R1 + d int int R2, d = hM - tau.
    xi = (e, e_tau, e_h, e_M); Jensen on [t-tau, t], reciprocally convex on [t-hM, t-tau]."""
    A1 = D.SC @ (A + Bd) @ D.SI; A2 = -D.SC @ Bd @ D.SI; d = hM - tau
    I = np.eye(k); Z = np.zeros((k, k))
    E = [np.hstack([I if b == i else Z for b in range(4)]) for i in range(4)]
    Gam = A1 @ E[0] + A2 @ E[2]
    v = lambda: cp.Variable((k, k), symmetric=True)
    P, S1, S2, R1, R2 = v(), v(), v(), v(), v(); X = cp.Variable((k, k))
    f1, f2 = np.exp(-beta * tau), np.exp(-beta * hM)
    RX = cp.bmat([[R2, X], [X.T, R2]]); E2 = np.vstack([E[1] - E[2], E[2] - E[3]])
    N = (E[0].T @ P @ Gam + Gam.T @ P @ E[0] + beta * E[0].T @ P @ E[0] + E[0].T @ S1 @ E[0] - f1 * E[1].T @ (S1 - S2) @ E[1]
         - f2 * E[3].T @ S2 @ E[3] + Gam.T @ (tau ** 2 * R1 + d ** 2 * R2) @ Gam - f1 * (E[0] - E[1]).T @ R1 @ (E[0] - E[1]) - f2 * E2.T @ RX @ E2)
    cons = [P >> I, S1 >> 0, S2 >> 0, R1 >> 0, R2 >> 0, 0.5 * (RX + RX.T) >> 0, 0.5 * (N + N.T) << -1e-6 * np.eye(4 * k), P << 1e7 * I]
    prob = cp.Problem(cp.Minimize(0), cons)
    try: prob.solve(solver="CLARABEL", max_iter=300)
    except Exception: return False
    return prob.status == "optimal" and P.value is not None


def feas_range_proj(A, Bd, K, tau, hM, beta=BETA):
    """Same delay range, the form used by lk_range.py: full-state S1, R1 on [t-tau, t]; on [t-hM, t-tau] only the input
    error zeta = K(e_tau - e_h) with R2 = K'W2K and Jensen; xi = (e, e_tau, zeta)."""
    Ae = D.SC @ (A + Bd) @ D.SI; At = -D.SC @ Bd @ D.SI; Bz = D.SC @ (Bd @ np.linalg.pinv(K)); Ks = K @ D.SI; d = hM - tau
    nz = 2 * k + n
    E1 = np.zeros((k, nz)); E1[:, :k] = np.eye(k); Et = np.zeros((k, nz)); Et[:, k:2 * k] = np.eye(k)
    Ez = np.zeros((n, nz)); Ez[:, 2 * k:] = np.eye(n)
    Gam = Ae @ E1 + At @ Et + Bz @ Ez; KG = Ks @ Gam
    v = lambda m_: cp.Variable((m_, m_), symmetric=True)
    P, S1, R1, W2 = v(k), v(k), v(k), v(n); f1, f2 = np.exp(-beta * tau), np.exp(-beta * hM)
    N = (E1.T @ P @ Gam + Gam.T @ P @ E1 + beta * E1.T @ P @ E1 + E1.T @ S1 @ E1 - f1 * Et.T @ S1 @ Et
         + tau ** 2 * Gam.T @ R1 @ Gam + d ** 2 * KG.T @ W2 @ KG - f1 * (E1 - Et).T @ R1 @ (E1 - Et) - f2 * Ez.T @ W2 @ Ez)
    cons = [P >> np.eye(k), S1 >> 0, R1 >> 0, W2 >> 0, 0.5 * (N + N.T) << -1e-6 * np.eye(nz), P << 1e7 * np.eye(k)]
    prob = cp.Problem(cp.Minimize(0), cons)
    try: prob.solve(solver="CLARABEL", max_iter=300)
    except Exception: return False
    return prob.status == "optimal" and P.value is not None


def bisect(f, lo=0.0, hi=0.6, tol=0.002):
    if not f(1e-4): return 0.0
    lo = 1e-4
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid): lo = mid
        else: hi = mid
    return lo


if __name__ == "__main__":
    out = []
    for kf in sys.argv[1:]:
        K = np.load(kf); A, Bd = lin(K); t0 = time.time()
        ev = np.linalg.eigvals(A + Bd * 0); rec = dict(K=os.path.relpath(kf, ROOT).replace("\\", "/"), beta=BETA,
                                                       delay_free_max_real_eig=float(np.sort(ev.real)[-1]))
        rec["hM_linear_input_form_s"] = bisect(lambda h: feas_p(A, Bd, h, K))
        rec["hM_linear_input_form_beta0_s"] = bisect(lambda h: feas_p(A, Bd, h, K, beta=0.0))
        rec["hM_linear_fullR_s"] = bisect(lambda h: feas_p(A, Bd, h, K, full=True))
        # delay range [tau, tau + 20 ms] (50 Hz sample-and-hold + latency tau): largest tau that passes, 10 ms grid
        okt = None
        for tau in np.arange(0.0, 0.52, 0.01):
            if feas_range(A, Bd, float(tau), float(tau) + 0.02): okt = float(tau)
            elif tau > 0.0: break
        rec["range20ms_max_tau_s"] = okt
        okt = None
        for tau in np.arange(0.0, 0.52, 0.01):
            if feas_range_proj(A, Bd, K, float(tau), float(tau) + 0.02): okt = float(tau)
            elif tau > 0.0: break
        rec["range20ms_proj_max_tau_s"] = okt
        rec["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True); out.append(rec)
    json.dump(out, open(os.path.join(ROOT, "results", "e26", "linear_lk.json"), "w"), indent=1)
