"""E22: wide-area control synthesized with the certificate in the loop, full ten-machine NE39.

Each machine's control is u_i = sat(c_i w_i + (K e)_i, umax_i): the existing droop plus a supplementary term that sees
the whole state e (relative angles and frequencies, i.e. what a PMU-based wide-area controller sees). The saturation
input is v = (C0 + K) e. In the Q-form of lure_q.py every appearance of a channel row C_o is through C_o Q, so with
Y = K Q the decrease LMI and the containment LMIs [[W_i^2, (C0 Q + Y)_i], [., Q]] >= 0 are LINEAR in (Q, T, Y). We maximize
log det Q over (Q, T, Y) with a bound on the gain size, recover K = Y Q^-1, and prove the result exactly like lure_q.py
(interval Cholesky of the P-form matrix with the recovered K, P and multipliers). Then the real closed loop (saturating
u) is checked on 400k states and on the 39 bus faults.
Env: E22_B (beta), E22_D (pair box), E22_W (saturation-input box), E22_KMAX (bound on |K| entries), E22_TAG.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16"))
import lure_q as L
from lure_q import iv, iv_chol_pd, to_iv, iv_matmul, iv_T

n, k = L.n, L.k
BETA = float(os.environ.get("E22_B", "0.1")); KMAX = float(os.environ.get("E22_KMAX", "20"))
# analysis mode: certify a GIVEN gain alpha * K (e.g. a de-tuned wide-area gain for communication delay) instead of
# synthesizing one; then Y = alpha K Q is a linear equality and only (Q, T) are free.
KFIX = os.environ.get("E22_KFIX", ""); ALPHA = float(os.environ.get("E22_ALPHA", "1"))


def build(dm, Wv):
    """Coupling channels as lure_q.build; droop channels get rows C0 (= w_i) whose effective row is C0 + K."""
    sec = L.coupling_sectors(dm)
    Cs, Bs, a, kk = [], [], [], []
    for (i, j, lo, hi) in sec:
        Cs.append(L.rvec(i) - L.rvec(j)); b = np.zeros(k); b[n - 1 + i] = -1 / L.M[i]; Bs.append(b); a.append(lo); kk.append(hi - lo)
    mc = len(Cs)
    for i in range(n):
        u0 = L.sat(L.coff * L.om0)[i]   # saturation sector of v -> sat(v + v0) - sat(v0) on |v| <= Wv_i, slope 1 in v units
        v0 = L.coff[i] * L.om0
        up = (np.clip(v0 + Wv[i], -L.umax[i], L.umax[i]) - u0) / Wv[i]; dn = (u0 - np.clip(v0 - Wv[i], -L.umax[i], L.umax[i])) / Wv[i]
        lo = min(up, dn, 1.0) * (1 - 1e-12)
        Cs.append(L.coff[i] * L.wvec(i)); b = np.zeros(k); b[n - 1 + i] = -1 / L.M[i]; Bs.append(b); a.append(lo); kk.append(1.0 - lo)
    C0 = np.array(Cs); B = np.array(Bs).T; a = np.array(a); kk = np.array(kk)
    A0 = np.zeros((k, k))
    for i in range(1, n): A0[i - 1] = 2 * np.pi * (L.wvec(i) - L.wvec(0))
    pairs = sorted(dm)
    boxes = [(L.rvec(i) - L.rvec(j), dm[(i, j)]) for (i, j) in pairs]
    return A0, B, C0, a, kk, mc, boxes


def solve(dm, Wv, eps=1e-7):
    """Solved in scaled coordinates (frequencies x 2 pi, channels normalized to unit sector width), as lure_q.solve.
    e_s = S e; K e = K S^-1 e_s, so K_s = K S^-1 and Y_s = K_s Q_s; K is mapped back as K = K_s S."""
    A0, B, C0, a, kk, mc, boxes = build(dm, Wv); m = C0.shape[0]
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); S = np.diag(sv); Si = np.diag(1 / sv)
    A0s, Bs, C0s = S @ A0 @ Si, S @ B @ np.diag(kk), C0 @ Si
    Q = cp.Variable((k, k), symmetric=True); t = cp.Variable(m); Y = cp.Variable((n, k))
    Sel = np.zeros((m, n)); Sel[mc:, :] = np.eye(n)
    CQ = C0s @ Q + Sel @ Y                                  # effective (C0 + [0; K]) rows, scaled, times Q
    AQ = A0s @ Q + S @ B @ cp.diag(a) @ CQ                 # (A0 + B diag(a) C) Q in scaled coordinates
    BT = Bs @ cp.diag(t)
    top = cp.hstack([AQ + AQ.T + BETA * Q, BT + CQ.T])
    bot = cp.hstack([(BT + CQ.T).T, -2 * cp.diag(t)])
    Lm = cp.vstack([top, bot])
    cons = [0.5 * (Lm + Lm.T) << -eps * np.eye(k + m), t >= 1e-6, Q >> 1e-9 * np.eye(k)]
    if KFIX: cons.append(Y == (ALPHA * np.load(KFIX) @ Si) @ Q)
    else: cons.append(cp.abs(Y) <= KMAX)
    KN = float(os.environ.get("E22_KNORM", "0"))
    if KN > 0 and not KFIX:   # gain-norm bound for delay robustness: Q >= q I and Y Q^-1 Y^T <= q KN^2 I  =>  ||K_s|| <= KN
        qm = float(os.environ.get("E22_QMIN", "0.01"))
        cons += [Q >> qm * np.eye(k), cp.bmat([[qm * KN ** 2 * np.eye(n), Y], [Y.T, Q]]) >> 0]
    for (cv, mm) in boxes:
        cs_ = Si @ cv; cons.append(cs_ @ Q @ cs_ <= (1 - 1e-5) * mm ** 2)
    for i in range(n):
        r = cp.reshape(CQ[mc + i, :], (1, k), order="C")
        cons.append(cp.bmat([[np.array([[(1 - 1e-5) * Wv[i] ** 2]]), r], [r.T, Q]]) >> 0)
    prob = cp.Problem(cp.Maximize(cp.log_det(Q)), cons)
    t0 = time.time()
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception as ex:
        return None, dict(status="error " + str(ex)[:60])
    if Q.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None, dict(status=prob.status)
    Qv = 0.5 * (Q.value + Q.value.T); Ks = Y.value @ np.linalg.inv(Qv); Kv = Ks @ S
    if KFIX: Kv = ALPHA * np.load(KFIX)                     # exact given gain (verify() proves it with this K)
    P = S @ np.linalg.inv(Qv) @ S; P = 0.5 * (P + P.T)
    lam = 1.0 / np.maximum(t.value, 1e-9) / kk ** 2
    # scale (P, lam) so every containment holds with margin (the LMI is homogeneous in them)
    C = C0.copy(); C[mc:] = C0[mc:] + Kv; Pinv = np.linalg.inv(P)
    use = max([float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in boxes] + [float(C[mc + i] @ Pinv @ C[mc + i]) / Wv[i] ** 2 for i in range(n)])
    sc = max(1.0, use) * (1 + 1e-6)
    return dict(P=P * sc, K=Kv, lam=lam * sc), dict(status=prob.status, seconds=round(time.time() - t0, 1))


def verify(dm, Wv, sol):
    """P-form check with the recovered K (channel rows C = C0 + [0; K]) in interval arithmetic."""
    A0, B, C0, a, kk, mc, boxes = build(dm, Wv); m = C0.shape[0]
    C = C0.copy(); C[mc:] = C0[mc:] + sol["K"]
    A = A0 + B @ np.diag(a) @ C
    P, lam = sol["P"], sol["lam"]
    Pi, Ai, Bi, Ci = to_iv(P), to_iv(A), to_iv(B), to_iv(C)
    AtP = iv_matmul(iv_T(Ai), Pi); PB = iv_matmul(Pi, Bi)
    N_ = k + m; Mn = [[None] * N_ for _ in range(N_)]
    for i in range(k):
        for j in range(k): Mn[i][j] = -(AtP[i][j] + AtP[j][i] + iv.mpf(BETA) * Pi[i][j])
    for i in range(k):
        for o in range(m):
            v = -(PB[i][o] + Ci[o][i] * iv.mpf(float(kk[o])) * iv.mpf(float(lam[o]))); Mn[i][k + o] = v; Mn[k + o][i] = v
    for o in range(m):
        for q in range(m): Mn[k + o][k + q] = iv.mpf(2.0) * iv.mpf(float(lam[o])) if o == q else iv.mpf(0)
    ok_lmi, piv = iv_chol_pd(Mn); ok_P, _ = iv_chol_pd(Pi)
    ok_box = True
    rows = [cv for (cv, mm) in boxes] + [C[mc + i] for i in range(n)]; lims = [mm for (cv, mm) in boxes] + list(Wv)
    for cv, mm in zip(rows, lims):
        Mb = [[iv.mpf(float(mm)) ** 2 * Pi[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(k)] for i in range(k)]
        okb, _ = iv_chol_pd(Mb); ok_box = ok_box and okb
    return dict(lmi_neg_def=ok_lmi, lmi_pivots_ok=piv, P_pos_def=ok_P, boxes_ok=ok_box)


if __name__ == "__main__":
    D0 = float(os.environ.get("E22_D", "0.7")); WV = float(os.environ.get("E22_W", "8.0")); tag = os.environ.get("E22_TAG", "wa")
    pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})
    dm = {p: D0 for p in pairs}; Wv = np.maximum(L.umax, 1e-3) * WV       # box on the saturation input, in units of umax
    sol, rec = solve(dm, Wv); print(json.dumps(rec), flush=True)
    if sol is None:
        json.dump(dict(beta=BETA, kmax=KMAX, d0=D0, wv_factor=WV, solve=rec), open(os.path.join(ROOT, 'results', 'e22', f'{tag}.json'), 'w'), indent=1)
        sys.exit(0)
    ver = verify(dm, Wv, sol); print(json.dumps(ver), flush=True)
    out = dict(kfix=KFIX, alpha=ALPHA, beta=BETA, kmax=KMAX, d0=D0, wv_factor=WV, solve=rec, verified=ver, K=sol["K"].tolist(), **L.extents(sol["P"]))
    np.save(os.path.join(ROOT, "results", "e22", f"{tag}_P.npy"), sol["P"]); np.save(os.path.join(ROOT, "results", "e22", f"{tag}_K.npy"), sol["K"])
    json.dump(out, open(os.path.join(ROOT, "results", "e22", f"{tag}.json"), "w"), indent=1)
    print("RESULT", json.dumps({kk_: out[kk_] for kk_ in ("logdet_Pinv", "freq_extent_hz", "rel_angle_extent_rad")}))
