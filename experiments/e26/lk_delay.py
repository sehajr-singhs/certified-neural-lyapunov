"""E26: delay-dependent sector certificate (Lyapunov-Krasovskii, Fridman input-delay approach) for the NE39 wide-area
controller u_i = sat(c_i w_i(t) + (K e(t - h(t)))_i), any delay h(t) in [0, hM] (PMU sample-and-hold + latency is the
sawtooth h(t) = t - t_j in [tau, tau + Ts), so it is covered when tau + Ts <= hM).

Model (channels, boxes and sectors exactly as experiments/e22/wide_area.py; e = [r_2..r_10, w_1..w_10]):
    e' = A0 e + B f(y),  f_o(y_o) = a_o y_o + psi_o,  psi_o (kk_o y_o - psi_o) >= 0 while y_o is in its box
    y = C0 e + Sel K e(t - h) = C e - Sel zeta,   C = C0 + Sel K,   zeta = K e(t) - K e(t - h)   (input error, R^10)
    e' = A e + B psi + Bz zeta,   A = A0 + B diag(a) C,   Bz = -B diag(a) Sel
Functional (input-derivative form: the delay acts only through K e, so the integral term weighs d/dt(K e)):
    V(t) = e'Pe + hM int_{-hM}^0 int_{t+th}^t e^{beta (s - t)} (K e'(s))' W (K e'(s)) ds dth
With xi = (e, psi, zeta), Gam = [A, B, Bz] (so K e' = K Gam xi), Jensen on [t - h, t] (zeta = int K e', h <= hM):
    dV/dt + beta V + 2 psi' Lam (Kk y - psi)  <=  xi' N xi,
    N = He(E1' P Gam) + beta E1'PE1 + hM^2 Gam'K'W K Gam - e^{-beta hM} E3'W E3 + He(E2' Lam Kk (C E1 - Sel E3)) - 2 E2' Lam E2
If N < 0, P > 0, W > 0 then V(t) <= e^{-beta (t - t0)} V(t0) while the sector bounds hold (decay rate beta kept under delay).
(A reciprocally-convex / Park split adds nothing here without a delay-independent S term, since the second piece's
variable appears nowhere else; a full-state R was tried in Q-form first and failed numerically, see RESULT.md.)
Containment: {e'Pe <= 1} inside every pair box (m^2 P - c c' >= 0). The saturation input mixes the current and the
delayed state, both in {e'Pe <= 1}: sup |C0_i e1 + K_i e2| = sqrt(C0_i P^-1 C0_i') + sqrt(K_i P^-1 K_i') <= W_i, checked
as W_i^2 diag(s P, (1 - s) P) - g g' >= 0, g = [C0_i'; K_i'], for a chosen s in (0, 1).
Proof check: interval arithmetic (mpmath.iv): A, Bz, Gam, K Gam and N are formed in intervals from the float data and the
stored float64 P, W, Lam; then interval Cholesky of -N, P, W and every containment matrix. e^{-beta hM} enters as the lower
end of its enclosure (a smaller factor only weakens the negative term, so the bound stays valid).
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
    return dict(A0=A0, B=B, C0=C0, C=C, a=a, kk=kk, mc=mc, m=m, boxes=boxes, Sel=Sel, K=K,
                A=A0 + B @ np.diag(a) @ C, Bz=-B @ np.diag(a) @ Sel)


def sat_rows(Mt):
    return [(Mt["C0"][Mt["mc"] + i], Mt["K"][i], WV[i]) for i in range(n)]


def s_split(Pinv, rows):
    out = []
    for (c0, kr, W) in rows:
        x = np.sqrt(max(c0 @ Pinv @ c0, 1e-30)); y = np.sqrt(max(kr @ Pinv @ kr, 1e-30)); out.append(float(x / (x + y)))
    return out


def blocks(Mt):
    m = Mt["m"]; nz = k + m + n
    E1 = np.zeros((k, nz)); E1[:, :k] = np.eye(k)
    E2 = np.zeros((m, nz)); E2[:, k:k + m] = np.eye(m)
    E3 = np.zeros((n, nz)); E3[:, k + m:] = np.eye(n)
    return nz, E1, E2, E3


def solve(K, hM, Pref, svec=None, Mt=None, eps=1e-7, objective="trace", fixP=None):
    """P-form LMI for fixed K, in scaled coordinates (e_s = SC e; psi normalized to unit sector width).
    objective 'trace': one majorization step of min log det P, i.e. min tr(Pref^-1 P).
    fixP: if given (unscaled), P = p * fixP with scalar p (cheap shape-fixed test)."""
    Mt = Mt or mats(K); m = Mt["m"]; kk = Mt["kk"]
    As = SC @ Mt["A"] @ SI; Bs = SC @ Mt["B"] @ np.diag(kk); Bzs = SC @ Mt["Bz"]; Cs = Mt["C"] @ SI; Ks = K @ SI
    nz, E1, E2, E3 = blocks(Mt)
    Gam = As @ E1 + Bs @ E2 + Bzs @ E3; KG = Ks @ Gam          # K e' in scaled coordinates: K SI e_s'
    if fixP is None:
        P = cp.Variable((k, k), symmetric=True)
    else:
        p = cp.Variable(); P = p * (SI @ fixP @ SI)
    W = cp.Variable((n, n), symmetric=True); lam = cp.Variable(m)
    fx = float(np.exp(-BETA * hM))
    He = lambda X_: X_ + X_.T
    N = He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + hM ** 2 * KG.T @ W @ KG - fx * E3.T @ W @ E3
    N = N + He(E2.T @ cp.diag(lam) @ (Cs @ E1 - Mt["Sel"] @ E3)) - 2 * E2.T @ cp.diag(lam) @ E2
    cons = [0.5 * (N + N.T) << -eps * np.eye(nz), W >> 1e-9 * np.eye(n), lam >= 1e-9]
    if fixP is None:
        cons.append(P >> 1e-9 * np.eye(k))
        for (cv, mm) in Mt["boxes"]:
            cs_ = (cv @ SI).reshape(-1, 1); cons.append(P - (cs_ @ cs_.T) / mm ** 2 >> 0)
        rows = sat_rows(Mt)
        if svec is None: svec = s_split(np.linalg.inv(Pref), rows)
        Z = np.zeros((k, k))
        for (c0, kr, Wl), s in zip(rows, svec):
            g = np.concatenate([c0 @ SI, kr @ SI]).reshape(-1, 1)
            cons.append(cp.bmat([[s * P, Z], [Z, (1 - s) * P]]) - (g @ g.T) / Wl ** 2 >> 0)
        obj = cp.Minimize(cp.trace(np.linalg.inv(SI @ Pref @ SI) @ P))
    else:
        cons.append(p >= 1e-6); obj = cp.Minimize(p)
    prob = cp.Problem(obj, cons); t0 = time.time(); vb = bool(os.environ.get("E26_VERBOSE")); used = None; errs = []
    # the answer is re-proved in interval arithmetic, so a looser or a first-order solve is acceptable as a fallback
    tries = [("CLARABEL", dict(max_iter=300, tol_gap_rel=1e-7, tol_gap_abs=1e-7, tol_feas=1e-8)),
             ("CLARABEL", dict(max_iter=300, tol_gap_rel=1e-5, tol_gap_abs=1e-5, tol_feas=1e-6, static_regularization_constant=1e-7)),
             ("SCS", dict(eps=1e-7, max_iters=100000))]
    for name, opts in tries[:int(os.environ.get("E26_TRIES", "3"))]:
        try:
            prob.solve(solver=name, verbose=vb, **opts); used = name
            if prob.status in ("optimal", "optimal_inaccurate"): break
        except Exception as ex:
            errs.append(f"{name}: {str(ex)[:60]}")
    rec = dict(status=prob.status if used else "error", solver=used, errors=errs, seconds=round(time.time() - t0, 1))
    if used is None: return None, rec
    if prob.status not in ("optimal", "optimal_inaccurate") or W.value is None: return None, rec
    sym = lambda X_: 0.5 * (X_ + X_.T)
    Pv = sym(P.value) if fixP is None else float(p.value) * sym(SI @ fixP @ SI)
    sol = dict(P=sym(SC @ Pv @ SC), W=sym(W.value), lam=np.maximum(lam.value, 1e-12) / kk ** 2, hM=float(hM), K=K)
    # homogeneous in (P, W, lam): scale so every containment holds with margin
    Pinv = np.linalg.inv(sol["P"]); rows = sat_rows(Mt)
    use = [float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in Mt["boxes"]]
    use += [(np.sqrt(c0 @ Pinv @ c0) + np.sqrt(kr @ Pinv @ kr)) ** 2 / Wl ** 2 for (c0, kr, Wl) in rows]
    sc = max(use) * (1 + 1e-6)          # scale to the boundary (up or down): largest set this (P, W, lam) shape allows
    for key in ("P", "W", "lam"): sol[key] = sol[key] * sc
    sol["s"] = s_split(np.linalg.inv(sol["P"]), rows)
    return sol, rec


def lmi_matrix_float(sol, Mt):
    nz, E1, E2, E3 = blocks(Mt); hM = sol["hM"]; K = sol["K"]
    Gam = Mt["A"] @ E1 + Mt["B"] @ E2 + Mt["Bz"] @ E3; KG = K @ Gam
    Lam = np.diag(sol["lam"]); Kk = np.diag(Mt["kk"]); P, W = sol["P"], sol["W"]
    He = lambda X_: X_ + X_.T
    N = He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + hM ** 2 * KG.T @ W @ KG - np.exp(-BETA * hM) * E3.T @ W @ E3
    N = N + He(E2.T @ Lam @ Kk @ (Mt["C"] @ E1 - Mt["Sel"] @ E3)) - 2 * E2.T @ Lam @ E2
    return 0.5 * (N + N.T)


def verify(sol, Mt=None):
    """Every condition in interval arithmetic with the stored float64 P, W, lam and K (taken as exact)."""
    K = sol["K"]; Mt = Mt or mats(K); m = Mt["m"]; mc = Mt["mc"]
    hM = iv.mpf(float(sol["hM"])); bet = iv.mpf(BETA); fx = iv.mpf(iv.exp(-bet * hM).a)
    B_i, C0_i, K_i, A0_i = to_iv(Mt["B"]), to_iv(Mt["C0"]), to_iv(K), to_iv(Mt["A0"])
    a_l = [iv.mpf(float(v)) for v in Mt["a"]]; kk_l = [iv.mpf(float(v)) for v in Mt["kk"]]
    lam_l = [iv.mpf(float(v)) for v in sol["lam"]]
    C_i = [list(r) for r in C0_i]
    for i in range(n):
        for j in range(k): C_i[mc + i][j] = C0_i[mc + i][j] + K_i[i][j]
    BaC = [[B_i[r][o] * a_l[o] for o in range(m)] for r in range(k)]
    BaCC = iv_matmul(BaC, C_i)
    A_i = [[A0_i[r][j] + BaCC[r][j] for j in range(k)] for r in range(k)]
    Bz_i = [[-BaC[r][mc + i] for i in range(n)] for r in range(k)]               # -B diag(a) Sel
    nz = k + m + n; oz = k + m
    Gam = [[iv.mpf(0)] * nz for _ in range(k)]
    for r in range(k):
        for j in range(k): Gam[r][j] = A_i[r][j]
        for o in range(m): Gam[r][k + o] = B_i[r][o]
        for i in range(n): Gam[r][oz + i] = Bz_i[r][i]
    P_i, W_i = to_iv(sol["P"]), to_iv(sol["W"])
    N = [[iv.mpf(0)] * nz for _ in range(nz)]
    PG = iv_matmul(P_i, Gam)
    for r in range(k):
        for c in range(nz): N[r][c] += PG[r][c]; N[c][r] += PG[r][c]
    for r in range(k):
        for c in range(k): N[r][c] += bet * P_i[r][c]
    KG = iv_matmul(K_i, Gam); WKG = iv_matmul(W_i, KG); GKWKG = iv_matmul(iv_T(KG), WKG); h2 = hM * hM
    for r in range(nz):
        for c in range(nz): N[r][c] += h2 * GKWKG[r][c]
    for i in range(n):
        for j in range(n): N[oz + i][oz + j] -= fx * W_i[i][j]
    for o in range(m):
        w = lam_l[o] * kk_l[o]; ro = k + o
        for j in range(k):
            v = w * C_i[o][j]; N[ro][j] += v; N[j][ro] += v
        if o >= mc:
            i = o - mc; N[ro][oz + i] -= w; N[oz + i][ro] -= w
        N[ro][ro] += -2 * lam_l[o]
    ok_lmi, piv = iv_chol_pd([[-x for x in row] for row in N])
    ok_P = iv_chol_pd(P_i)[0]; ok_W = iv_chol_pd(W_i)[0]
    ok_box = True
    for (cv, mm) in Mt["boxes"]:
        Mb = [[iv.mpf(float(mm)) ** 2 * P_i[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(k)] for i in range(k)]
        ok_box = ok_box and iv_chol_pd(Mb)[0]
    ok_sat = True
    for (c0, kr, Wl), s in zip(sat_rows(Mt), sol["s"]):
        g = [iv.mpf(float(v)) for v in np.concatenate([c0, kr])]; si = iv.mpf(float(s)); W2 = iv.mpf(float(Wl)) ** 2
        Mb = [[(W2 * (si if i < k else (1 - si)) * P_i[i % k][j % k] if (i < k) == (j < k) else iv.mpf(0)) - g[i] * g[j]
               for j in range(2 * k)] for i in range(2 * k)]
        ok_sat = ok_sat and iv_chol_pd(Mb)[0]
    out = dict(lmi_neg_def=bool(ok_lmi), lmi_pivots_ok=int(piv), lmi_dim=nz, P_pos_def=bool(ok_P), W_pos_def=bool(ok_W),
               pair_boxes_ok=bool(ok_box), sat_boxes_ok=bool(ok_sat))
    out["proved"] = all(v for v in out.values() if isinstance(v, bool))
    return out


def attempt(K, hM, Pref, svec, Mt, **kw):
    t0 = time.time(); sol, rec = solve(K, hM, Pref, svec=svec, Mt=Mt, **kw); ver = None
    if sol is not None:
        ver = verify(sol, Mt)
        rec.update(lmi_max_eig_float=float(np.linalg.eigvalsh(lmi_matrix_float(sol, Mt)).max()), **L.extents(sol["P"]))
        rec.pop("rel_angle_extent_rad", None); rec.pop("freq_extent_hz", None)
    rec = dict(hM_s=hM, proved=bool(ver and ver["proved"]), verify=ver, total_seconds=round(time.time() - t0, 1), **rec)
    print(json.dumps(rec, default=float), flush=True)
    return (sol if rec["proved"] else None), rec


def save(sol, tag, out_dir):
    for key in ("P", "W", "lam", "K"): np.save(os.path.join(out_dir, f"{tag}_{key}.npy"), sol[key])
    np.save(os.path.join(out_dir, f"{tag}_s.npy"), np.array(sol["s"]))


if __name__ == "__main__":
    # usage: python lk_delay.py <K.npy> <Pref.npy> <tag> [alpha]     (alpha scales K; default 1)
    # env E26_GRID (hM values in s, ascending), E26_BIS (bisection steps), E26_REG (log det iterations at the best hM),
    #     E26_LEVELS (extra hM values at which to also report the proved region, e.g. 0.02,0.05,0.12,0.17)
    KF, PF, TAG = sys.argv[1], sys.argv[2], sys.argv[3]; alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    K = alpha * np.load(KF); Pref = np.load(PF); Mt = mats(K)
    out_dir = os.path.join(ROOT, "results", "e26"); os.makedirs(out_dir, exist_ok=True)
    grid = [float(v) for v in os.environ.get("E26_GRID", "0.005,0.01,0.02,0.04,0.08,0.12,0.17,0.25,0.35").split(",")]
    sv0 = s_split(np.linalg.inv(Pref), sat_rows(Mt))
    res = dict(K=KF, alpha=alpha, Pref=PF, tag=TAG, beta=BETA, d0=D0, wv_factor=WVF, grid=grid, log=[])
    def region(h, sol0, iters):
        best = sol0; svec = sol0["s"]; Pr = sol0["P"]
        for _ in range(iters):
            sol, rec = attempt(K, h, Pr, svec, Mt); rec["stage"] = f"region_h{h:g}"; res["log"].append(rec)
            if sol is None: break
            if L.extents(sol["P"])["logdet_Pinv"] > L.extents(best["P"])["logdet_Pinv"] + 1e-6: best = sol
            Pr, svec = sol["P"], sol["s"]
        return best
    best = None; lo, hi = 0.0, None
    for h in grid:
        sol, rec = attempt(K, h, Pref, sv0, Mt); rec["stage"] = "grid"; res["log"].append(rec)
        if sol is None: hi = h; break
        best, lo = sol, h
    for _ in range(int(os.environ.get("E26_BIS", "4")) if hi is not None else 0):
        h = 0.5 * (lo + hi); sol, rec = attempt(K, h, Pref, sv0, Mt); rec["stage"] = "bisect"; res["log"].append(rec)
        if sol is None: hi = h
        else: best, lo = sol, h
    res["hM_proved_s"] = lo if best is not None else 0.0; res["hM_first_failed_s"] = hi
    if best is not None:
        final = region(lo, best, int(os.environ.get("E26_REG", "3")))
        ver = verify(final, Mt)
        res["final"] = dict(hM_s=final["hM"], **L.extents(final["P"]), verify=ver)
        save(final, TAG, out_dir)
        levels = {}
        for hl in [float(v) for v in os.environ.get("E26_LEVELS", "").split(",") if v]:
            if hl > lo: continue
            sol, rec = attempt(K, hl, Pref, sv0, Mt); rec["stage"] = f"level_h{hl:g}"; res["log"].append(rec)
            if sol is None: continue
            fin = region(hl, sol, int(os.environ.get("E26_REG", "3")))
            levels[f"{hl:g}"] = dict(**L.extents(fin["P"]), verify=verify(fin, Mt)); save(fin, f"{TAG}_h{hl:g}", out_dir)
        res["levels"] = levels
    json.dump(res, open(os.path.join(out_dir, f"lk_{TAG}.json"), "w"), indent=1, default=float)
    print("RESULT", TAG, res["hM_proved_s"], json.dumps(res.get("final", {}), default=float)[:600], flush=True)
