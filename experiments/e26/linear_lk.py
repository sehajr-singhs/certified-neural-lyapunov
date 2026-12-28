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
        rec["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True); out.append(rec)
    json.dump(out, open(os.path.join(ROOT, "results", "e26", "linear_lk.json"), "w"), indent=1)
