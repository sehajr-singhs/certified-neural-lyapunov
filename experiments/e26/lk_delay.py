"""E26: delay-dependent sector certificate (Lyapunov-Krasovskii, Fridman input-delay approach) for the NE39 wide-area
controller u_i = sat(c_i w_i(t) + (K e(t - h(t)))_i), h(t) in [0, hM] (PMU sample-and-hold + latency is a sawtooth
delay h(t) = t - t_j in [tau, tau + Ts); a proof for every h in [0, hM] covers it when tau + Ts <= hM).

Model (same channels, boxes and sectors as experiments/e22/wide_area.py; e = [r_2..r_10, w_1..w_10]):
    e' = A0 e + B f(y),  f_o(y_o) = a_o y_o + psi_o,  psi_o (kk_o y_o - psi_o) >= 0 on the boxes
    y = C0 e + Sel K e(t - h) = C e - Sel K eta,   C = C0 + Sel K,   eta = e(t) - e(t - h)
    e' = A e + B psi + Beta_ eta,   A = A0 + B diag(a) C,   Beta_ = -B diag(a) Sel K
Functional (Park reciprocally-convex form; S = X = 0 and no nu gives the plain Jensen form):
    V = e'Pe + int_{t-hM}^t e'Se ds + hM int_{-hM}^0 int_{t+th}^t e'(s)' R e'(s) ds dth
Along solutions, with xi = (e, psi, eta, nu), nu = e(t - h) - e(t - hM), Gam = [A, B, Beta_, 0]:
    dV/dt + beta e'Pe + 2 psi' Lam (Kk y - psi)  <=  xi' N xi,
    N = He(E1' P Gam) + beta E1'PE1 + E1'SE1 - E4'SE4 + hM^2 Gam'R Gam - [E3;E5]' [[R, X], [X', R]] [E3;E5]
        + He(E2' Lam Kk (C E1 - Sel K E3)) - 2 E2' Lam E2
    (E4 xi = e(t - hM) = e - eta - nu; the integral of e''Re' over [t-hM, t] is split at t-h and bounded by Jensen on
    each piece plus the reciprocally convex lemma, valid when [[R, X], [X', R]] >= 0.)
If N < 0, P, S, R > 0 and [[R, X], [X', R]] >= 0, then dV/dt <= -beta e'Pe while the sector bounds hold.
Containment: {e'Pe <= 1} inside every pair box (m^2 P - c c' >= 0) and, because the saturation input mixes the current
and the delayed state, sup over (e1, e2) in E x E of |C0_i e1 + K_i e2| = sqrt(C0_i P^-1 C0_i') + sqrt(K_i P^-1 K_i')
<= W_i, checked as W_i^2 diag(s P, (1 - s) P) - [C0_i'; K_i'] [C0_i'; K_i']' >= 0 for a chosen s in (0, 1).
Proof check: interval arithmetic (mpmath.iv): A, Beta_, Gam, N are formed in intervals from the float data and the stored
float64 certificate matrices, then interval Cholesky of -N, P, S, R, [[R, X], [X', R]] and every containment matrix.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e22"))
import lure_q as L
import wide_area as WA
from lure_q import iv, iv_chol_pd, to_iv, iv_matmul, iv_T

n, k = L.n, L.k
BETA = float(os.environ.get("E26_B", "0.1"))
D0 = float(os.environ.get("E26_D", "0.7")); WVF = float(os.environ.get("E26_W", "4"))
PAIRS = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})
DM = {p: D0 for p in PAIRS}; WV = np.maximum(L.umax, 1e-3) * WVF
SV = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); SC = np.diag(SV); SI = np.diag(1 / SV)


def mats(K):
    A0, B, C0, a, kk, mc, boxes = WA.build(DM, WV); m = C0.shape[0]
    Sel = np.zeros((m, n)); Sel[mc:, :] = np.eye(n)
    C = C0 + Sel @ K
    A = A0 + B @ np.diag(a) @ C
    Bet = -B @ np.diag(a) @ Sel @ K
    Ceta = -Sel @ K
    return dict(A0=A0, B=B, C0=C0, C=C, a=a, kk=kk, mc=mc, m=m, boxes=boxes, A=A, Bet=Bet, Ceta=Ceta, Sel=Sel, K=K)


def sat_rows(Mt):
    """(C0_i, K_i, W_i) for every saturation channel: input = C0_i e(t) + K_i e(t - h)."""
    return [(Mt["C0"][Mt["mc"] + i], Mt["K"][i], WV[i]) for i in range(n)]


def s_split(Pinv, rows):
    out = []
    for (c0, kr, W) in rows:
        x = np.sqrt(max(c0 @ Pinv @ c0, 1e-30)); y = np.sqrt(max(kr @ Pinv @ kr, 1e-30)); out.append(float(x / (x + y)))
    return out


def solve(K, hM, Pref, svec=None, park=True, eps=1e-7, Mt=None):
    """P-form LMI for fixed K in scaled coordinates (e_s = SC e, psi normalized to unit sector width). Objective: the
    majorization step of min log det P, i.e. min tr(Pref^-1 P) (Pref in unscaled coordinates)."""
    Mt = Mt or mats(K); m = Mt["m"]; kk = Mt["kk"]
    As = SC @ Mt["A"] @ SI; Bs = SC @ Mt["B"] @ np.diag(kk); Bets = SC @ Mt["Bet"] @ SI
    Cs = Mt["C"] @ SI; Cetas = Mt["Ceta"] @ SI
    nz = 2 * k + m + (k if park else 0)
    Z = lambda r, c: np.zeros((r, c))
    sizes = [k, m, k] + ([k] if park else [])
    def E(blk):
        M_ = np.zeros((sizes[blk], nz)); o_ = sum(sizes[:blk]); M_[:, o_:o_ + sizes[blk]] = np.eye(sizes[blk]); return M_
    E1, E2, E3 = E(0), E(1), E(2)
    E5 = E(3) if park else None
    Gam = As @ E1 + Bs @ E2 + Bets @ E3
    P = cp.Variable((k, k), symmetric=True); R = cp.Variable((k, k), symmetric=True); lam = cp.Variable(m)
    He = lambda X_: X_ + X_.T
    N = He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + hM ** 2 * Gam.T @ R @ Gam
    N = N + He(E2.T @ cp.diag(lam) @ (Cs @ E1 + Cetas @ E3)) - 2 * E2.T @ cp.diag(lam) @ E2
    cons = [P >> 1e-9 * np.eye(k), R >> 1e-9 * np.eye(k), lam >= 1e-9]
    if park:
        S = cp.Variable((k, k), symmetric=True); X = cp.Variable((k, k))
        E4 = E1 - E3 - E5; E35 = np.vstack([E3, E5])
        RX = cp.bmat([[R, X], [X.T, R]])
        N = N + E1.T @ S @ E1 - E4.T @ S @ E4 - E35.T @ RX @ E35
        cons += [S >> 1e-9 * np.eye(k), 0.5 * (RX + RX.T) >> 0]
    else:
        N = N - E3.T @ R @ E3
    cons.append(0.5 * (N + N.T) << -eps * np.eye(nz))
    # containment (scaled): pair rows c -> c SI; saturation rows split by s
    for (cv, mm) in Mt["boxes"]:
        cs_ = (cv @ SI).reshape(-1, 1); cons.append(P - (cs_ @ cs_.T) / mm ** 2 >> 0)
    rows = sat_rows(Mt)
    if svec is None: svec = s_split(np.linalg.inv(Pref), rows)
    for (c0, kr, W), s in zip(rows, svec):
        g = np.concatenate([c0 @ SI, kr @ SI]).reshape(-1, 1)
        Bd = cp.bmat([[s * P, Z(k, k)], [Z(k, k), (1 - s) * P]])
        cons.append(Bd - (g @ g.T) / W ** 2 >> 0)
    Prs = SI @ Pref @ SI   # Pref in scaled coordinates: e'Pref e = e_s' SI Pref SI e_s
    prob = cp.Problem(cp.Minimize(cp.trace(np.linalg.inv(Prs) @ P)), cons)
    t0 = time.time()
    try:
        prob.solve(solver="CLARABEL", max_iter=500)
    except Exception as ex:
        return None, dict(status="error " + str(ex)[:80], seconds=round(time.time() - t0, 1))
    rec = dict(status=prob.status, seconds=round(time.time() - t0, 1))
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None, rec
    sym = lambda X_: 0.5 * (X_ + X_.T)
    sol = dict(P=SC @ sym(P.value) @ SC, R=SC @ sym(R.value) @ SC, lam=np.maximum(lam.value, 1e-12) / kk ** 2,
               hM=float(hM), park=park)
    if park: sol.update(S=SC @ sym(S.value) @ SC, X=SC @ X.value @ SC)
    # homogeneous in (P, S, R, X, lam): scale up so every containment holds with margin
    Pinv = np.linalg.inv(sol["P"])
    use = [float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in Mt["boxes"]]
    use += [(np.sqrt(c0 @ Pinv @ c0) + np.sqrt(kr @ Pinv @ kr)) ** 2 / W ** 2 for (c0, kr, W) in rows]
    sc = max(1.0, max(use)) * (1 + 1e-6)
    for key in ("P", "R", "S", "X", "lam"):
        if key in sol: sol[key] = sol[key] * sc
    sol["s"] = s_split(np.linalg.inv(sol["P"]), rows)
    return sol, rec


def solve_q(K, hM, rho, svec, Mt=None, codesign=False, knorm=0.0, qmin=0.0, eps=1e-7, objective="logdet"):
    """Q-form with R = rho P (Fridman's scalar choice): congruence of N with D = diag(Q, T, Q, Q), Q = P^-1, T = Lam^-1,
    S~ = Q S Q, X~ = Q X Q, and the hM^2 rho Gam~' P Gam~ term by Schur complement with -Q / rho. Then N is LINEAR in
    (Q, T, S~, X~) and also in Y = K Q (Gam~ = [A0 Q + B diag(a)(C0 Q + Sel Y), B T, -B diag(a) Sel Y, 0]), so the same
    problem does co-design (codesign=True, K recovered as Y Q^-1). Scaled coordinates and unit-width channels as
    wide_area.solve. Saturation containment: c0' Q c0 / s + Y_i Q^-1 Y_i' / (1 - s) <= W_i^2 via Schur."""
    Mt = Mt or mats(K if K is not None else np.zeros((n, k))); m = Mt["m"]; kk = Mt["kk"]; a = Mt["a"]; mc = Mt["mc"]
    A0s = SC @ Mt["A0"] @ SI; Bn = SC @ Mt["B"] @ np.diag(kk); Ba = SC @ Mt["B"] @ np.diag(a); C0s = Mt["C0"] @ SI
    Sel = Mt["Sel"]
    Q = cp.Variable((k, k), symmetric=True); t = cp.Variable(m); St = cp.Variable((k, k), symmetric=True); Xt = cp.Variable((k, k))
    Y = cp.Variable((n, k)) if codesign else (K @ SI) @ Q
    CQ = C0s @ Q + Sel @ Y; CetaQ = -Sel @ Y
    AQ = A0s @ Q + Ba @ CQ; BetQ = Ba @ CetaQ
    Zk, Zkm, Zm = np.zeros((k, k)), np.zeros((k, m)), np.zeros((m, m))
    T = cp.diag(t)
    # blocks of xi = (e, psi, eta, nu); E4 = E1 - E3 - E5
    G = [AQ, Bn @ T, BetQ, Zk]                                         # Gam~ row blocks (k x each)
    Sec = [CQ, np.zeros((m, m)), CetaQ, np.zeros((m, k))]              # Kk(C E1 + Ceta E3) D, unit width
    e4 = [1, 0, -1, -1]
    fx = float(np.exp(-BETA * hM))                                     # exponential weight e^{-beta hM}
    sizes = [k, m, k, k]
    def blk(i, j):
        terms = []
        if i == 0: terms.append(G[j])
        if j == 0: terms.append(G[i].T)
        if i == 1: terms.append(Sec[j])
        if j == 1: terms.append(Sec[i].T)
        if i == 0 and j == 0: terms += [BETA * Q, St]
        if i == 0 and j == 0: terms.append(-fx * St)
        elif e4[i] and e4[j] and i != 1 and j != 1: terms.append(-fx * (e4[i] * e4[j]) * St)
        if i == 1 and j == 1: terms.append(-2 * T)
        if i == 2 and j == 2: terms.append(-fx * rho * Q)
        if i == 3 and j == 3: terms.append(-fx * rho * Q)
        if i == 2 and j == 3: terms.append(-fx * Xt)
        if i == 3 and j == 2: terms.append(-fx * Xt.T)
        if not terms: return np.zeros((sizes[i], sizes[j]))
        out = terms[0]
        for tt in terms[1:]: out = out + tt
        return out
    g = hM * np.sqrt(rho)          # Schur row scaled by sqrt(rho): [[N, g Gam~'], [g Gam~, -Q]] (better conditioned)
    rows = [[blk(i, j) for j in range(4)] + [g * G[i].T] for i in range(4)]
    rows.append([g * G[j] for j in range(4)] + [-Q])
    Nb = cp.bmat(rows); nz = 4 * k + m
    cons = [0.5 * (Nb + Nb.T) << -eps * np.eye(nz), t >= 1e-6, Q >> max(qmin, 1e-9) * np.eye(k), St >> 1e-9 * np.eye(k),
            0.5 * (cp.bmat([[rho * Q, Xt], [Xt.T, rho * Q]]) + cp.bmat([[rho * Q, Xt], [Xt.T, rho * Q]]).T) >> 0]
    for (cv, mm) in Mt["boxes"]:
        cs_ = cv @ SI; cons.append(cs_ @ Q @ cs_ <= (1 - 1e-5) * mm ** 2)
    for i in range(n):
        c0 = C0s[mc + i]; s = svec[i]; W = WV[i]
        yi = cp.reshape(Y[i, :], (1, k), order="C")
        cons.append(cp.bmat([[cp.reshape((1 - 1e-5) * W ** 2 - (c0 @ Q @ c0) / s, (1, 1), order="C"), yi],
                             [yi.T, (1 - s) * Q]]) >> 0)
    if codesign and knorm > 0:   # ||K_s|| <= knorm as in E22_KNORM: Q >= qmin I and Y Q^-1 Y' <= qmin knorm^2 I
        cons.append(cp.bmat([[qmin * knorm ** 2 * np.eye(n), Y], [Y.T, Q]]) >> 0)
    obj = cp.Maximize(cp.log_det(Q)) if objective == "logdet" else cp.Maximize(0)
    prob = cp.Problem(obj, cons); t0 = time.time()
    used = "CLARABEL"
    try:   # loose solver tolerances are fine: the result is re-proved in interval arithmetic
        prob.solve(solver="CLARABEL", max_iter=200, tol_gap_rel=1e-6, tol_gap_abs=1e-6, tol_feas=1e-7,
                   verbose=bool(os.environ.get("E26_VERBOSE")))
    except Exception as ex:
        if not os.environ.get("E26_SCS"):
            return None, dict(status="error " + str(ex)[:80], seconds=round(time.time() - t0, 1), rho=rho)
        used = "SCS"
        try:
            prob.solve(solver="SCS", eps=1e-7, max_iters=200000)
        except Exception as ex2:
            return None, dict(status="error " + str(ex2)[:80], seconds=round(time.time() - t0, 1), rho=rho)
    rec = dict(status=prob.status, solver=used, seconds=round(time.time() - t0, 1), rho=rho)
    if Q.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None, rec
    sym = lambda X_: 0.5 * (X_ + X_.T)
    Qv = sym(Q.value); Qi = np.linalg.inv(Qv)
    Kv = (Y.value @ Qi @ SC) if codesign else K
    P = sym(SC @ Qi @ SC)
    sol = dict(P=P, R=rho * P, S=sym(SC @ Qi @ sym(St.value) @ Qi @ SC), X=SC @ Qi @ Xt.value @ Qi @ SC,
               lam=1.0 / np.maximum(t.value, 1e-9) / kk ** 2, hM=float(hM), park=True, K=Kv)
    Mt2 = mats(Kv) if codesign else Mt
    Pinv = np.linalg.inv(P); rws = sat_rows(Mt2)
    use = [float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in Mt2["boxes"]]
    use += [(np.sqrt(c0 @ Pinv @ c0) + np.sqrt(kr @ Pinv @ kr)) ** 2 / W ** 2 for (c0, kr, W) in rws]
    sc = max(1.0, max(use)) * (1 + 1e-6)
    for key in ("P", "R", "S", "X", "lam"): sol[key] = sol[key] * sc
    sol["s"] = s_split(np.linalg.inv(sol["P"]), rws)
    return sol, rec


def ivm(X): return to_iv(np.atleast_2d(X))


def iv_add(X, Y, sy=1):
    return [[X[i][j] + (Y[i][j] if sy == 1 else -Y[i][j]) for j in range(len(X[0]))] for i in range(len(X))]


def verify(K, sol, Mt=None):
    """Every condition in interval arithmetic with the stored float64 matrices (taken as exact)."""
    Mt = Mt or mats(K); m = Mt["m"]; park = sol["park"]; hM = iv.mpf(sol["hM"])
    B_i, C0_i, K_i, A0_i = ivm(Mt["B"]), ivm(Mt["C0"]), ivm(K), ivm(Mt["A0"])
    a_l = [iv.mpf(float(v)) for v in Mt["a"]]; kk_l = [iv.mpf(float(v)) for v in Mt["kk"]]
    lam_l = [iv.mpf(float(v)) for v in sol["lam"]]; mc = Mt["mc"]
    # C = C0 + Sel K ; Ceta = -Sel K ; A = A0 + B diag(a) C ; Bet = -B diag(a) Sel K   (all in intervals)
    C_i = [list(r) for r in C0_i]; Ceta_i = [[iv.mpf(0)] * k for _ in range(m)]
    for i in range(n):
        for j in range(k):
            C_i[mc + i][j] = C0_i[mc + i][j] + K_i[i][j]; Ceta_i[mc + i][j] = -K_i[i][j]
    BaC = [[B_i[r][o] * a_l[o] for o in range(m)] for r in range(k)]
    A_i = iv_add(A0_i, iv_matmul(BaC, C_i)); Bet_i = iv_matmul(BaC, Ceta_i)
    sizes = [k, m, k] + ([k] if park else []); nz = sum(sizes); off = np.cumsum([0] + sizes)
    # Gam (k x nz) = [A, B, Bet, 0]
    Gam = [[iv.mpf(0)] * nz for _ in range(k)]
    for r in range(k):
        for j in range(k): Gam[r][j] = A_i[r][j]; Gam[r][off[2] + j] = Bet_i[r][j]
        for o in range(m): Gam[r][off[1] + o] = B_i[r][o]
    P_i, R_i = ivm(sol["P"]), ivm(sol["R"])
    N = [[iv.mpf(0)] * nz for _ in range(nz)]
    PG = iv_matmul(P_i, Gam)                    # k x nz, rows = e block
    for r in range(k):
        for c in range(nz): N[r][c] += PG[r][c]; N[c][r] += PG[r][c]
    bet = iv.mpf(BETA)
    fx_iv = iv.exp(-bet * hM); fx = iv.mpf(fx_iv.a)    # lower end of e^{-beta hM}: smaller factor = weaker (sound) bound
    for r in range(k):
        for c in range(k): N[r][c] += bet * P_i[r][c]
    RG = iv_matmul(R_i, Gam); GRG = iv_matmul(iv_T(Gam), RG); h2 = hM * hM
    for r in range(nz):
        for c in range(nz): N[r][c] += h2 * GRG[r][c]
    # sector terms: He(E2' Lam Kk (C E1 + Ceta E3)) - 2 E2' Lam E2
    for o in range(m):
        w = lam_l[o] * kk_l[o]; ro = off[1] + o
        for j in range(k):
            v = w * C_i[o][j]; N[ro][j] += v; N[j][ro] += v
            v2 = w * Ceta_i[o][j]; N[ro][off[2] + j] += v2; N[off[2] + j][ro] += v2
        N[ro][ro] += -2 * lam_l[o]
    blocks_ok = {}
    if park:
        S_i, X_i = ivm(sol["S"]), ivm(sol["X"])
        # + E1'SE1 - E4'SE4, E4 = E1 - E3 - E5 ;  - [E3;E5]' [[R,X],[X',R]] [E3;E5]
        e4 = {0: 1, 2: -1, 3: -1}
        for r in range(k):
            for c in range(k):
                N[r][c] += S_i[r][c]
                for b1, s1 in e4.items():
                    for b2, s2 in e4.items():
                        N[off[b1] + r][off[b2] + c] -= fx * (s1 * s2) * S_i[r][c]
                N[off[2] + r][off[2] + c] -= fx * R_i[r][c]; N[off[3] + r][off[3] + c] -= fx * R_i[r][c]
                N[off[2] + r][off[3] + c] -= fx * X_i[r][c]; N[off[3] + c][off[2] + r] -= fx * X_i[r][c]
        RX = [[(R_i[r][c] if c < k else X_i[r][c - k]) if r < k else (X_i[c][r - k] if c < k else R_i[r - k][c - k])
               for c in range(2 * k)] for r in range(2 * k)]
        blocks_ok["S_pos_def"] = iv_chol_pd(S_i)[0]; blocks_ok["RX_pos_def"] = iv_chol_pd(RX)[0]
    else:
        for r in range(k):
            for c in range(k): N[off[2] + r][off[2] + c] -= fx * R_i[r][c]
    Nneg = [[-x for x in row] for row in N]
    ok_lmi, piv = iv_chol_pd(Nneg)
    ok_P = iv_chol_pd(P_i)[0]; ok_R = iv_chol_pd(R_i)[0]
    ok_box = True
    for (cv, mm) in Mt["boxes"]:
        Mb = [[iv.mpf(float(mm)) ** 2 * P_i[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(k)] for i in range(k)]
        ok_box = ok_box and iv_chol_pd(Mb)[0]
    ok_sat = True
    for (c0, kr, W), s in zip(sat_rows(Mt), sol["s"]):
        g = [iv.mpf(float(v)) for v in np.concatenate([c0, kr])]; si = iv.mpf(float(s)); W2 = iv.mpf(float(W)) ** 2
        Mb = [[(W2 * (si if i < k else (1 - si)) * P_i[i % k][j % k] if (i < k) == (j < k) else iv.mpf(0)) - g[i] * g[j]
               for j in range(2 * k)] for i in range(2 * k)]
        ok_sat = ok_sat and iv_chol_pd(Mb)[0]
    out = dict(lmi_neg_def=bool(ok_lmi), lmi_pivots_ok=int(piv), lmi_dim=nz, P_pos_def=bool(ok_P), R_pos_def=bool(ok_R),
               pair_boxes_ok=bool(ok_box), sat_boxes_ok=bool(ok_sat), **{k_: bool(v) for k_, v in blocks_ok.items()})
    out["proved"] = all(v for k_, v in out.items() if isinstance(v, bool))
    return out


def lmi_max_eig(K, sol, Mt=None):
    """Float check (diagnostic only): largest eigenvalue of N in unscaled coordinates."""
    Mt = Mt or mats(K); m = Mt["m"]; park = sol["park"]; hM = sol["hM"]
    sizes = [k, m, k] + ([k] if park else []); nz = sum(sizes); off = np.cumsum([0] + sizes)
    def E(b):
        M_ = np.zeros((sizes[b], nz)); M_[:, off[b]:off[b] + sizes[b]] = np.eye(sizes[b]); return M_
    E1, E2, E3 = E(0), E(1), E(2); Gam = Mt["A"] @ E1 + Mt["B"] @ E2 + Mt["Bet"] @ E3
    Lam = np.diag(sol["lam"]); Kk = np.diag(Mt["kk"]); P, R = sol["P"], sol["R"]
    He = lambda X_: X_ + X_.T
    N = He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + hM ** 2 * Gam.T @ R @ Gam + He(E2.T @ Lam @ Kk @ (Mt["C"] @ E1 + Mt["Ceta"] @ E3)) - 2 * E2.T @ Lam @ E2
    if park:
        E5 = E(3); E4 = E1 - E3 - E5; E35 = np.vstack([E3, E5]); RX = np.block([[R, sol["X"]], [sol["X"].T, R]])
        fx = np.exp(-BETA * hM)
        N = N + E1.T @ sol["S"] @ E1 - fx * E4.T @ sol["S"] @ E4 - fx * E35.T @ RX @ E35
    else:
        N = N - np.exp(-BETA * hM) * E3.T @ R @ E3
    return float(np.linalg.eigvalsh(0.5 * (N + N.T)).max())


def best_region(K, hM, Pref, park=True, iters=4, Mt=None):
    """Majorization-minimization on log det P: each step minimizes tr(P_prev^-1 P); keeps the best proved iterate."""
    Mt = Mt or mats(K); best = None; log = []; svec = None
    for it in range(iters):
        sol, rec = solve(K, hM, Pref, svec=svec, park=park, Mt=Mt)
        if sol is None:
            log.append(dict(it=it, **rec)); break
        ld = L.extents(sol["P"])["logdet_Pinv"]; log.append(dict(it=it, logdet_Pinv=ld, **rec))
        if best is None or ld > best[1]: best = (sol, ld)
        Pref, svec = sol["P"], sol["s"]
        if len(log) > 1 and "logdet_Pinv" in log[-2] and ld - log[-2]["logdet_Pinv"] < 0.05: break
    return (best[0] if best else None), log


def attempt(K, hM, cs, svec, Mt, objective="feas", **kw):
    """Try each c = hM^2 rho in cs; return the first interval-proved solution (and the log)."""
    log = []
    for c in cs:
        rho = c / hM ** 2
        t0 = time.time(); sol, rec = solve_q(K, hM, rho, svec, Mt=Mt, objective=objective, **kw); ver = None
        if sol is not None:
            Mv = mats(sol["K"]) if kw.get("codesign") else Mt
            ver = verify(sol["K"], sol, Mv)
            rec.update(lmi_max_eig_float=lmi_max_eig(sol["K"], sol, Mv), logdet_Pinv=L.extents(sol["P"])["logdet_Pinv"])
        log.append(dict(hM_s=hM, c=c, objective=objective, proved=bool(ver and ver["proved"]), verify=ver,
                        total_seconds=round(time.time() - t0, 1), **rec))
        print(json.dumps(log[-1], default=float), flush=True)
        if ver and ver["proved"]: return sol, log
    return None, log


def save(sol, tag, out_dir):
    for key in ("P", "R", "S", "X", "lam", "K"):
        if key in sol: np.save(os.path.join(out_dir, f"{tag}_{key}.npy"), sol[key])
    np.save(os.path.join(out_dir, f"{tag}_s.npy"), np.array(sol["s"]))


if __name__ == "__main__":
    # usage: python lk_delay.py <K.npy> <Pref.npy> <tag>
    # env E26_GRID (hM values, s), E26_CS (c = hM^2 rho values), E26_BIS (bisection steps), E26_REG (logdet iterations)
    KF, PF, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
    K = np.load(KF); Pref = np.load(PF); Mt = mats(K)
    out_dir = os.path.join(ROOT, "results", "e26"); os.makedirs(out_dir, exist_ok=True)
    grid = [float(v) for v in os.environ.get("E26_GRID", "0.005,0.01,0.02,0.04,0.08,0.15").split(",")]
    cs = [float(v) for v in os.environ.get("E26_CS", "0.05,0.5").split(",")]
    sv0 = s_split(np.linalg.inv(Pref), sat_rows(Mt))
    res = dict(K=KF, Pref=PF, tag=TAG, beta=BETA, d0=D0, wv_factor=WVF, grid=grid, cs=cs, log=[])
    best = None; lo, hi = 0.0, None
    for h in grid:
        sol, lg = attempt(K, h, cs, sv0, Mt); res["log"] += lg
        if sol is None: hi = h; break
        best, lo = sol, h
    for _ in range(int(os.environ.get("E26_BIS", "3")) if hi is not None else 0):
        h = 0.5 * (lo + hi); sol, lg = attempt(K, h, cs, sv0, Mt); res["log"] += lg
        if sol is None: hi = h
        else: best, lo = sol, h
    res["hM_proved_s"] = lo if best is not None else 0.0; res["hM_first_failed_s"] = hi
    if best is not None:
        # region: maximize log det Q at the proved hM with the c that worked, updating the saturation split s
        c_ok = best["R"][0, 0] / best["P"][0, 0] * lo ** 2
        final = best; svec = best["s"]
        for it in range(int(os.environ.get("E26_REG", "2"))):
            sol, lg = attempt(K, lo, [c_ok], svec, Mt, objective="logdet"); res["log"] += lg
            if sol is None: break
            if L.extents(sol["P"])["logdet_Pinv"] > L.extents(final["P"])["logdet_Pinv"]: final = sol
            svec = sol["s"]
        res["final"] = dict(hM_s=final["hM"], c=float(final["R"][0, 0] / final["P"][0, 0] * final["hM"] ** 2), **L.extents(final["P"]),
                            verify=verify(K, final, Mt))
        save(final, TAG, out_dir)
    json.dump(res, open(os.path.join(out_dir, f"lk_{TAG}.json"), "w"), indent=1, default=float)
    print("RESULT", TAG, res["hM_proved_s"], json.dumps(res.get("final", {}), default=float)[:500], flush=True)
