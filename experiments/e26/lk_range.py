"""E26b: delay-RANGE sector certificate for u_i = sat(c_i w_i(t) + (K e(t - h(t)))_i) with h(t) in [tau, hM].
A 50 Hz PMU with sample-and-hold and latency tau gives exactly h(t) = t - t_j in [tau, tau + 20 ms), so a certificate for
[tau, tau + 20 ms] covers that latency. (lk_delay.py is the [0, hM] case; on the linear model the [0, hM] functional stops
near 100 ms while the range functional reaches 250 ms latency, results/e26/linear_lk.json.)

Model as lk_delay.py (channels/boxes/sectors of wide_area.py). With e_tau = e(t - tau), zeta = K e_tau - K e(t - h) (R^10):
    y  = C0 e + Sel K e_tau - Sel zeta
    e' = Ae e + At e_tau + B psi + Bz zeta,  Ae = A0 + B diag(a) C0,  At = B diag(a) Sel K,  Bz = -B diag(a) Sel
Functional (weights e^{beta (s - t)} on every integral; d = hM - tau):
    V = e'Pe + int_{t-tau}^t e'S1e + tau int_{-tau}^0 int_{t+th}^t e''R1e' + d int_{-hM}^{-tau} int_{t+th}^t (Ke')'W2(Ke')
xi = (e, psi, e_tau, zeta), Gam = [Ae, B, At, Bz]. Jensen on [t-tau, t] (full state) and on [t-h, t-tau] (input error,
zeta = int_{t-h}^{t-tau} K e', h - tau <= d):
    dV/dt + beta V + 2 psi' Lam (Kk y - psi) <= xi' N xi,
    N = He(E1'P Gam) + beta E1'PE1 + E1'S1E1 - f1 Et'S1Et + tau^2 Gam'R1 Gam + d^2 Gam'K'W2 K Gam
        - f1 (E1 - Et)'R1(E1 - Et) - f2 Ez'W2 Ez + He(E2' Lam Kk (C0 E1 + Sel K Et - Sel Ez)) - 2 E2' Lam E2,
    f1 = e^{-beta tau}, f2 = e^{-beta hM}.
N < 0, P, S1, R1, W2 > 0  =>  V(t) <= e^{-beta (t - t0)} V(t0) while the sector bounds hold (decay rate beta under delay).
Containment as lk_delay.py (pair boxes on e(t); saturation input C0_i e(t) + K_i e(t - h) with both states in
{e'Pe <= 1}: triangle split with s). Proof: interval arithmetic (mpmath.iv) of every matrix, as lk_delay.verify.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lk_delay as LD
from lk_delay import L, iv, iv_chol_pd, to_iv, iv_matmul, iv_T, mats, sat_rows, s_split, SC, SI, n, k

BETA = LD.BETA


def parts(Mt):
    B, a, Sel, K = Mt["B"], Mt["a"], Mt["Sel"], Mt["K"]
    return dict(Ae=Mt["A0"] + B @ np.diag(a) @ Mt["C0"], At=B @ np.diag(a) @ Sel @ K, Bz=-B @ np.diag(a) @ Sel)


def blocks(m):
    nz = 2 * k + m + n; o = dict(e=0, psi=k, et=k + m, z=2 * k + m)
    E = {}
    for key, size in (("e", k), ("psi", m), ("et", k), ("z", n)):
        M_ = np.zeros((size, nz)); M_[:, o[key]:o[key] + size] = np.eye(size); E[key] = M_
    return nz, o, E


def solve(K, tau, hM, Pref, svec, Mt=None, eps=1e-7):
    Mt = Mt or mats(K); m = Mt["m"]; kk = Mt["kk"]; pr = parts(Mt); d = hM - tau
    nz, o, E = blocks(m); E1, E2, Et, Ez = E["e"], E["psi"], E["et"], E["z"]
    Gam = (SC @ pr["Ae"] @ SI) @ E1 + (SC @ Mt["B"] @ np.diag(kk)) @ E2 + (SC @ pr["At"] @ SI) @ Et + (SC @ pr["Bz"]) @ Ez
    KG = (K @ SI) @ Gam
    Ys = Mt["C0"] @ SI @ E1 + Mt["Sel"] @ (K @ SI) @ Et - Mt["Sel"] @ Ez
    sv = lambda s_: cp.Variable((s_, s_), symmetric=True)
    P, S1, R1, W2 = sv(k), sv(k), sv(k), sv(n); lam = cp.Variable(m)
    f1, f2 = float(np.exp(-BETA * tau)), float(np.exp(-BETA * hM))
    He = lambda X_: X_ + X_.T
    N = (He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + E1.T @ S1 @ E1 - f1 * Et.T @ S1 @ Et + tau ** 2 * Gam.T @ R1 @ Gam
         + d ** 2 * KG.T @ W2 @ KG - f1 * (E1 - Et).T @ R1 @ (E1 - Et) - f2 * Ez.T @ W2 @ Ez
         + He(E2.T @ cp.diag(lam) @ Ys) - 2 * E2.T @ cp.diag(lam) @ E2)
    cons = [0.5 * (N + N.T) << -eps * np.eye(nz), P >> 1e-9 * np.eye(k), S1 >> 0, R1 >> 0, W2 >> 1e-9 * np.eye(n), lam >= 1e-9]
    for (cv, mm) in Mt["boxes"]:
        cs_ = (cv @ SI).reshape(-1, 1); cons.append(P - (cs_ @ cs_.T) / mm ** 2 >> 0)
    Z = np.zeros((k, k))
    for (c0, kr, Wl), s in zip(sat_rows(Mt), svec):
        g = np.concatenate([c0 @ SI, kr @ SI]).reshape(-1, 1)
        cons.append(cp.bmat([[s * P, Z], [Z, (1 - s) * P]]) - (g @ g.T) / Wl ** 2 >> 0)
    prob = cp.Problem(cp.Minimize(cp.trace(np.linalg.inv(SI @ Pref @ SI) @ P)), cons)
    t0 = time.time(); used = None; errs = []
    tries = [("CLARABEL", dict(max_iter=300, tol_gap_rel=1e-7, tol_gap_abs=1e-7, tol_feas=1e-8)),
             ("CLARABEL", dict(max_iter=300, tol_gap_rel=1e-5, tol_gap_abs=1e-5, tol_feas=1e-6, static_regularization_constant=1e-7)),
             ("SCS", dict(eps=1e-7, max_iters=100000))]
    for name, opts in tries[:int(os.environ.get("E26_TRIES", "2"))]:
        try:
            prob.solve(solver=name, verbose=bool(os.environ.get("E26_VERBOSE")), **opts); used = name
            if prob.status in ("optimal", "optimal_inaccurate"): break
        except Exception as ex:
            errs.append(f"{name}: {str(ex)[:60]}")
    rec = dict(status=prob.status if used else "error", solver=used, errors=errs, seconds=round(time.time() - t0, 1))
    if used is None or prob.status not in ("optimal", "optimal_inaccurate") or P.value is None: return None, rec
    sym = lambda X_: 0.5 * (X_ + X_.T)
    sol = dict(P=sym(SC @ P.value @ SC), S1=sym(SC @ S1.value @ SC), R1=sym(SC @ R1.value @ SC), W2=sym(W2.value),
               lam=np.maximum(lam.value, 1e-12) / kk ** 2, tau=float(tau), hM=float(hM), K=K)
    Pinv = np.linalg.inv(sol["P"]); rows = sat_rows(Mt)
    use = [float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in Mt["boxes"]]
    use += [(np.sqrt(c0 @ Pinv @ c0) + np.sqrt(kr @ Pinv @ kr)) ** 2 / Wl ** 2 for (c0, kr, Wl) in rows]
    sc = max(use) * (1 + 1e-6)
    for key in ("P", "S1", "R1", "W2", "lam"): sol[key] = sol[key] * sc
    sol["s"] = s_split(np.linalg.inv(sol["P"]), rows)
    return sol, rec


def n_float(sol, Mt):
    m = Mt["m"]; pr = parts(Mt); nz, o, E = blocks(m); E1, E2, Et, Ez = E["e"], E["psi"], E["et"], E["z"]; K = sol["K"]
    tau, hM = sol["tau"], sol["hM"]; d = hM - tau; f1, f2 = np.exp(-BETA * tau), np.exp(-BETA * hM)
    Gam = pr["Ae"] @ E1 + Mt["B"] @ E2 + pr["At"] @ Et + pr["Bz"] @ Ez; KG = K @ Gam
    Y = Mt["C0"] @ E1 + Mt["Sel"] @ K @ Et - Mt["Sel"] @ Ez
    P, S1, R1, W2 = sol["P"], sol["S1"], sol["R1"], sol["W2"]; Lam = np.diag(sol["lam"] * Mt["kk"])
    He = lambda X_: X_ + X_.T
    N = (He(E1.T @ P @ Gam) + BETA * E1.T @ P @ E1 + E1.T @ S1 @ E1 - f1 * Et.T @ S1 @ Et + tau ** 2 * Gam.T @ R1 @ Gam
         + d ** 2 * KG.T @ W2 @ KG - f1 * (E1 - Et).T @ R1 @ (E1 - Et) - f2 * Ez.T @ W2 @ Ez + He(E2.T @ Lam @ Y) - 2 * E2.T @ np.diag(sol["lam"]) @ E2)
    return 0.5 * (N + N.T)


def verify(sol, Mt=None):
    K = sol["K"]; Mt = Mt or mats(K); m = Mt["m"]; mc = Mt["mc"]; nz, o, E = blocks(m)
    tau, hM = iv.mpf(sol["tau"]), iv.mpf(sol["hM"]); d = hM - tau; bet = iv.mpf(BETA)
    f1 = iv.mpf(iv.exp(-bet * tau).a); f2 = iv.mpf(iv.exp(-bet * hM).a)       # lower ends (sound, see lk_delay.py)
    B_i, C0_i, K_i, A0_i = to_iv(Mt["B"]), to_iv(Mt["C0"]), to_iv(K), to_iv(Mt["A0"])
    a_l = [iv.mpf(float(v)) for v in Mt["a"]]; kk_l = [iv.mpf(float(v)) for v in Mt["kk"]]; lam_l = [iv.mpf(float(v)) for v in sol["lam"]]
    Ba = [[B_i[r][c] * a_l[c] for c in range(m)] for r in range(k)]
    BaC0 = iv_matmul(Ba, C0_i)
    Ae = [[A0_i[r][j] + BaC0[r][j] for j in range(k)] for r in range(k)]
    BaS = [[Ba[r][mc + i] for i in range(n)] for r in range(k)]
    At = iv_matmul(BaS, K_i)
    Gam = [[iv.mpf(0)] * nz for _ in range(k)]
    for r in range(k):
        for j in range(k): Gam[r][o["e"] + j] = Ae[r][j]; Gam[r][o["et"] + j] = At[r][j]
        for c in range(m): Gam[r][o["psi"] + c] = B_i[r][c]
        for i in range(n): Gam[r][o["z"] + i] = -BaS[r][i]
    P_i, S_i, R_i, W_i = to_iv(sol["P"]), to_iv(sol["S1"]), to_iv(sol["R1"]), to_iv(sol["W2"])
    N = [[iv.mpf(0)] * nz for _ in range(nz)]
    PG = iv_matmul(P_i, Gam)
    for r in range(k):
        for c in range(nz): N[r][c] += PG[r][c]; N[c][r] += PG[r][c]
    GR = iv_matmul(iv_T(Gam), iv_matmul(R_i, Gam)); KG = iv_matmul(K_i, Gam); GW = iv_matmul(iv_T(KG), iv_matmul(W_i, KG))
    t2, d2 = tau * tau, d * d
    for r in range(nz):
        for c in range(nz): N[r][c] += t2 * GR[r][c] + d2 * GW[r][c]
    e0, et, z0 = o["e"], o["et"], o["z"]
    for r in range(k):
        for c in range(k):
            N[e0 + r][e0 + c] += bet * P_i[r][c] + S_i[r][c] - f1 * R_i[r][c]
            N[et + r][et + c] += -f1 * S_i[r][c] - f1 * R_i[r][c]
            N[e0 + r][et + c] += f1 * R_i[r][c]; N[et + c][e0 + r] += f1 * R_i[r][c]
    for i in range(n):
        for j in range(n): N[z0 + i][z0 + j] -= f2 * W_i[i][j]
    # sector: He(E2' Lam Kk (C0 E1 + Sel K Et - Sel Ez)) - 2 E2' Lam E2
    for c in range(m):
        w = lam_l[c] * kk_l[c]; rc = o["psi"] + c
        for j in range(k):
            v = w * C0_i[c][j]; N[rc][e0 + j] += v; N[e0 + j][rc] += v
        if c >= mc:
            i = c - mc
            for j in range(k):
                v = w * K_i[i][j]; N[rc][et + j] += v; N[et + j][rc] += v
            N[rc][z0 + i] -= w; N[z0 + i][rc] -= w
        N[rc][rc] += -2 * lam_l[c]
    ok_lmi, piv = iv_chol_pd([[-x for x in row] for row in N])
    out = dict(lmi_neg_def=bool(ok_lmi), lmi_pivots_ok=int(piv), lmi_dim=nz, P_pos_def=iv_chol_pd(P_i)[0],
               S1_pos_def=iv_chol_pd(S_i)[0], R1_pos_def=iv_chol_pd(R_i)[0], W2_pos_def=iv_chol_pd(W_i)[0])
    ok_box = True
    for (cv, mm) in Mt["boxes"]:
        Mb = [[iv.mpf(float(mm)) ** 2 * P_i[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(k)] for i in range(k)]
        ok_box = ok_box and iv_chol_pd(Mb)[0]
    ok_sat = True
    for (c0, kr, Wl), s in zip(sat_rows(Mt), sol["s"]):
        g = [iv.mpf(float(v)) for v in np.concatenate([c0, kr])]; si = iv.mpf(float(s)); W2_ = iv.mpf(float(Wl)) ** 2
        Mb = [[(W2_ * (si if i < k else (1 - si)) * P_i[i % k][j % k] if (i < k) == (j < k) else iv.mpf(0)) - g[i] * g[j]
               for j in range(2 * k)] for i in range(2 * k)]
        ok_sat = ok_sat and iv_chol_pd(Mb)[0]
    out.update(pair_boxes_ok=bool(ok_box), sat_boxes_ok=bool(ok_sat))
    out = {kk_: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for kk_, v in out.items()}
    out["proved"] = all(v for v in out.values() if isinstance(v, bool))
    return out


def attempt(K, tau, hM, Pref, svec, Mt, stage):
    t0 = time.time(); sol, rec = solve(K, tau, hM, Pref, svec, Mt=Mt); ver = None
    if sol is not None:
        ver = verify(sol, Mt)
        ext = L.extents(sol["P"]); rec.update(lmi_max_eig_float=float(np.linalg.eigvalsh(n_float(sol, Mt)).max()), logdet_Pinv=ext["logdet_Pinv"])
    rec = dict(stage=stage, tau_s=tau, hM_s=hM, proved=bool(ver and ver["proved"]), verify=ver, total_seconds=round(time.time() - t0, 1), **rec)
    print(json.dumps(rec, default=float), flush=True)
    return (sol if rec["proved"] else None), rec


def save(sol, tag, out_dir):
    for key in ("P", "S1", "R1", "W2", "lam", "K"): np.save(os.path.join(out_dir, f"{tag}_{key}.npy"), sol[key])
    np.save(os.path.join(out_dir, f"{tag}_s.npy"), np.array(sol["s"]))
    json.dump(dict(tau_s=sol["tau"], hM_s=sol["hM"], beta=BETA, form="range"), open(os.path.join(out_dir, f"{tag}_meta.json"), "w"))


def certify(K, Pref, tau, hM, Mt, sv0, log, iters):
    sol, rec = attempt(K, tau, hM, Pref, sv0, Mt, "first"); log.append(rec)
    if sol is None: return None
    best = sol; Pr, svec = sol["P"], sol["s"]
    for it in range(iters):
        s2, rec = attempt(K, tau, hM, Pr, svec, Mt, f"region{it}"); log.append(rec)
        if s2 is None: break
        if L.extents(s2["P"])["logdet_Pinv"] > L.extents(best["P"])["logdet_Pinv"] + 1e-6: best = s2
        Pr, svec = s2["P"], s2["s"]
    return best


if __name__ == "__main__":
    # usage: python lk_range.py <K.npy> <Pref.npy> <tag> [alpha]
    # env E26_TAUS (latencies in s to certify, range [tau, tau + E26_TS]), E26_TS (0.02), E26_REG (log det iterations),
    #     E26_SEARCH (1: after the list, push tau up in E26_STEP steps until the first failure)
    KF, PF, TAG = sys.argv[1], sys.argv[2], sys.argv[3]; alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    K = alpha * np.load(KF); Pref = np.load(PF); Mt = mats(K); TS = float(os.environ.get("E26_TS", "0.02"))
    out_dir = os.path.join(ROOT, "results", "e26"); os.makedirs(out_dir, exist_ok=True)
    taus = [float(v) for v in os.environ.get("E26_TAUS", "0,0.1,0.15").split(",")]
    sv0 = s_split(np.linalg.inv(Pref), sat_rows(Mt)); iters = int(os.environ.get("E26_REG", "2"))
    res = dict(K=KF, alpha=alpha, Pref=PF, tag=TAG, beta=BETA, d0=LD.D0, wv_factor=LD.WVF, ts=TS, form="range", log=[], proved={})
    def do(tau):
        sol = certify(K, Pref, tau, tau + TS, Mt, sv0, res["log"], iters)
        if sol is not None:
            st = f"{TAG}_t{int(round(tau * 1e3))}"; save(sol, st, out_dir)
            res["proved"][f"{tau:g}"] = dict(stem=st, hM_s=tau + TS, **L.extents(sol["P"]), verify=verify(sol, Mt))
        json.dump(res, open(os.path.join(out_dir, f"lkr_{TAG}.json"), "w"), indent=1, default=float)
        return sol is not None
    for tau in taus: do(tau)
    if os.environ.get("E26_SEARCH", "1") == "1":
        step = float(os.environ.get("E26_STEP", "0.05")); tau = max(taus) + step; last_ok = max([float(t) for t in res["proved"]] + [-1])
        if last_ok >= max(taus):
            while tau <= float(os.environ.get("E26_TMAX", "0.5")):
                if not do(tau): res["first_failed_tau_s"] = tau; break
                tau += step
    res["max_proved_tau_s"] = max([float(t) for t in res["proved"]], default=None)
    json.dump(res, open(os.path.join(out_dir, f"lkr_{TAG}.json"), "w"), indent=1, default=float)
    print("RESULT", TAG, json.dumps({t: (v["logdet_Pinv"], v["verify"]["proved"]) for t, v in res["proved"].items()}), flush=True)
