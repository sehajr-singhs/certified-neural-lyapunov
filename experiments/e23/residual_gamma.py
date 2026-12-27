"""E23a: how large a learned residual can the certified wide-area controller absorb?

Controller: u = sat(c w + K e + phi(e)), K from E22 (interval-proved), phi any function with ||phi(e)|| <= gamma ||e||
(e.g. a neural network with phi(0) = 0 and Lipschitz constant <= gamma). We look for the largest gamma for which ONE
quadratic V = e^T P e still satisfies dV/dt + beta V <= 0 on the boxes for every such phi.
P-form S-procedure over z = (e, psi, phi), psi the shifted nonlinearities of lure_q (couplings + saturation channels):
  saturation input of machine i: v_i = (C0 + K)_i e + phi_i
  sector constraints: psi_o (k_o y_o - psi_o) >= 0 with y = C e (+ phi for the saturation channels)
  cone constraint:    gamma^2 e^T e - phi^T phi >= 0      (multiplier mu >= 0)
Containment: |v_i| <= sqrt(C_i P^-1 C_i^T) + gamma sqrt(lambda_max(P^-1)) <= W_i (checked rigorously after the solve),
pair boxes as before. Bisection on gamma; each candidate is proved in interval arithmetic (Cholesky of the negated LMI).
Env: E23_TAG (E22 result stem, e.g. wa_k20_d0.5_w4), E23_B (beta).
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e22"))
import lure_q as L
import wide_area as WA
from lure_q import iv, iv_chol_pd, to_iv

n, k = L.n, L.k
TAG = os.environ.get("E23_TAG", "wa_k20_d0.5_w4"); BETA = float(os.environ.get("E23_B", "0.1"))
R = os.path.join(ROOT, "results", "e22")
js = json.load(open(os.path.join(R, TAG + ".json"))); K = np.load(os.path.join(R, TAG + "_K.npy"))
D0, WV = js["d0"], js["wv_factor"]
pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})
dm = {p: D0 for p in pairs}; Wv = np.maximum(L.umax, 1e-3) * WV


def matrices():
    A0, B, C0, a, kk, mc, boxes = WA.build(dm, Wv); m = C0.shape[0]
    C = C0.copy(); C[mc:] = C0[mc:] + K
    A = A0 + B @ np.diag(a) @ C                                   # loop-transformed linear part
    Ephi = np.zeros((m, n)); Ephi[mc:, :] = np.eye(n)             # phi enters the saturation channel inputs
    Bphi = B @ np.diag(a) @ Ephi                                  # and the linear part a*v of those channels
    return A, B, C, a, kk, mc, boxes, Ephi, Bphi


def lmi_matrix(P, lam, mu, gamma, M):
    """Quadratic form in z = (e, psi, phi) whose negative definiteness proves the decrease (numpy or cvxpy)."""
    A, B, C, a, kk, mc, boxes, Ephi, Bphi = M; m = C.shape[0]
    lib = cp if isinstance(P, cp.Variable) else np
    diag = (lambda v: cp.diag(v)) if lib is cp else np.diag
    Kl = np.diag(kk)
    M11 = A.T @ P + P @ A + BETA * P + (mu * gamma ** 2) * np.eye(k)
    M12 = P @ B + C.T @ Kl @ diag(lam)
    M13 = P @ Bphi
    M22 = -2 * diag(lam)
    M23 = diag(lam) @ Kl @ Ephi
    M33 = -mu * np.eye(n)
    if lib is cp:
        return cp.bmat([[M11, M12, M13], [M12.T, M22, M23], [M13.T, M23.T, M33]])
    return np.block([[M11, M12, M13], [M12.T, M22, M23], [M13.T, M23.T, M33]])


def solve(gamma, Pref):
    M = matrices(); A, B, C, a, kk, mc, boxes, Ephi, Bphi = M; m = C.shape[0]
    P = cp.Variable((k, k), symmetric=True); lam = cp.Variable(m, nonneg=True); mu = cp.Variable(nonneg=True)
    Mat = lmi_matrix(P, lam, mu, gamma, M)
    cons = [0.5 * (Mat + Mat.T) << -1e-7 * np.eye(k + m + n), P >> 1e-8 * np.eye(k)]
    # containment with margin for phi: P >= c c^T / (m - margin)^2 is handled after the solve by scaling; here keep the
    # pair boxes and the saturation-input boxes at the E22 level (the scaling below restores the phi margin)
    for (cv, mm) in boxes: cons.append(P - np.outer(cv, cv) / mm ** 2 >> 0)
    for i in range(n): cons.append(P - np.outer(C[mc + i], C[mc + i]) / Wv[i] ** 2 >> 0)
    prob = cp.Problem(cp.Minimize(cp.trace(np.linalg.inv(Pref) @ P)), cons)
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception as ex:
        return None
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None
    Pv = 0.5 * (P.value + P.value.T); lv = np.maximum(lam.value, 0); mv = max(float(mu.value), 0.0)
    # scale so that sup over {V<=1} of |v_i| = |C_i e| + gamma |e| <= W_i and pair boxes hold (homogeneous LMI)
    Pinv = np.linalg.inv(Pv); lmax = float(np.max(np.linalg.eigvalsh(Pinv)))
    need = [float(np.sqrt(cv @ Pinv @ cv)) / mm for (cv, mm) in boxes]
    need += [(float(np.sqrt(C[mc + i] @ Pinv @ C[mc + i])) + gamma * np.sqrt(lmax)) / Wv[i] for i in range(n)]
    sc = max(1.0, max(need)) ** 2 * (1 + 1e-6)
    return dict(P=Pv * sc, lam=lv * sc, mu=mv * sc)


def verify(gamma, sol):
    M = matrices(); A, B, C, a, kk, mc, boxes, Ephi, Bphi = M
    Mat = lmi_matrix(sol["P"], sol["lam"], sol["mu"], gamma, M)
    Mi = to_iv(-0.5 * (Mat + Mat.T))                           # entries formed in float64 from exact inputs; margin below
    ok, piv = iv_chol_pd(Mi)
    okP, _ = iv_chol_pd(to_iv(sol["P"]))
    Pinv = np.linalg.inv(sol["P"]); lmax = float(np.max(np.linalg.eigvalsh(Pinv)))
    box = all(float(np.sqrt(cv @ Pinv @ cv)) <= mm * (1 + 1e-9) for (cv, mm) in boxes)
    box = box and all(float(np.sqrt(C[mc + i] @ Pinv @ C[mc + i])) + gamma * np.sqrt(lmax) <= Wv[i] * (1 + 1e-9) for i in range(n))
    return dict(lmi_neg_def=bool(ok), pivots=piv, P_pos_def=bool(okP), boxes_ok=bool(box), lmi_max_eig=float(np.max(np.linalg.eigvalsh(0.5 * (Mat + Mat.T)))))


if __name__ == "__main__":
    Pref = np.load(os.path.join(R, TAG + "_P.npy"))
    lo, hi, best, log = 0.0, float(os.environ.get("E23_GMAX", "20.0")), None, []
    for it in range(int(os.environ.get("E23_IT", "9"))):
        g = (lo + hi) / 2 if it else float(os.environ.get("E23_G0", "0.5"))
        t0 = time.time(); sol = solve(g, Pref); ok = False; ver = None
        if sol is not None:
            ver = verify(g, sol); ok = ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]
        log.append(dict(gamma=g, feasible=sol is not None, proved=ok, verify=ver, seconds=round(time.time() - t0, 1)))
        print(json.dumps(log[-1], default=float), flush=True)
        if ok: lo, best = g, (g, sol)
        else: hi = g
        if it == 0 and not ok: hi = g
    out = dict(tag=TAG, beta=BETA, gamma_proved=(best[0] if best else 0.0), log=log)
    if best:
        np.save(os.path.join(R, f"{TAG}_gamma_P.npy"), best[1]["P"]); out.update(L.extents(best[1]["P"]))
    os.makedirs(R, exist_ok=True)
    json.dump(out, open(os.path.join(R, f"{TAG}_gamma.json"), "w"), indent=1, default=float)
    print("RESULT", json.dumps({kk: out[kk] for kk in out if kk != "log"}, default=float))
