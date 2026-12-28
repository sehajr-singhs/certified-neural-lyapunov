"""E27: sector certificate for a FIXED wide-area gain K with a washout, on any (post-event) NE39 network.

Controller (the one tested in every E27 stress test):
    u_i = sat(c_i w_i + y_i - z_i),   y = K e_m (+ phi(e_m)),   z' = (y - z) / Tw
e_m is the PMU measurement of e = (relative angles, frequencies) taken against the PRE-event reference. The washout
(high-pass, time constant Tw) removes any constant part of y, so at every equilibrium y - z = 0 and the closed loop has
exactly droop's equilibrium (pre-event and post-event), like a PSS. K e alone (no washout) would shift the post-event
equilibrium by K (x_post - x_pre).

Certificate state x = (e~, z~), 19 + 10 = 29 states, deviations from the post-event equilibrium (e*, z* = K e*_pre-ref).
In those coordinates the saturation input is v = c w + K e~ - z~ (the reference offset cancels exactly), so the same
sector (Lur'e) framework as lure_q.py / wide_area.py applies with augmented matrices:
    channels: 90 couplings (rows [r_i - r_j, 0]) and 10 saturations (rows [c_i w_i + K_i, -1_i])
    A0 = [[A0_swing, 0], [K / Tw, -I / Tw]]
Q-form LMI (linear in Q, T for fixed K), max log det Q, then the P-form matrix is checked in interval arithmetic
(interval Cholesky), P > 0 and every box m^2 P - c c^T >= 0, exactly as lure_q.verify. K = 0 or Tw = 0 drops the
washout states (droop, or K without washout = wide_area.py's KFIX mode).

Optional cone-bounded residual phi (E23 style, extended to the washout): phi enters y, so it appears in the saturation
input AND in the washout input; the S-procedure adds mu (gamma^2 |e~|^2 - |phi|^2) >= 0. A PMU dropout of machines S
is y = K D_S e = K e + K (D_S - I) e, i.e. a residual with gamma = ||K (D_S - I)||_2, so it is covered by any proved gamma
at least that large.
"""
import os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
import lure_q as L
from lure_q import iv, iv_chol_pd, to_iv, iv_matmul, iv_T

n, k = L.n, L.k
M0 = L.M.copy()
BASE = dict(F=L.F.copy(), G=L.G.copy(), Pm=L.Pm.copy(), d0=L.d0.copy(), om0=float(L.om0))


def set_system(F=None, G=None, Pm=None, d0=None, om0=None, kappa=1.0):
    """Patch lure_q's module globals (the sector code reads them) to a post-event system; None = base value."""
    L.F = BASE["F"] if F is None else np.asarray(F, float); L.G = BASE["G"] if G is None else np.asarray(G, float)
    L.Pm = BASE["Pm"] if Pm is None else np.asarray(Pm, float)
    L.d0 = BASE["d0"] if d0 is None else np.asarray(d0, float); L.om0 = BASE["om0"] if om0 is None else float(om0)
    L.M = M0 * kappa


def pairs_now():
    return sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})


def build(dm, Wv, K, Tw):
    """Augmented matrices. Returns dict with A (loop-transformed), A0, B, C, a, kk, boxes, Ephi, Bphi, ka, mc."""
    wash = K is not None and Tw > 0 and np.abs(K).max() > 0
    Kz = np.zeros((n, k)) if K is None else np.asarray(K, float)
    ka = k + (n if wash else 0)
    sec = L.coupling_sectors(dm)
    Cs, Bs, a, kk = [], [], [], []
    pad = lambda v: np.concatenate([v, np.zeros(ka - k)])
    for (i, j, lo, hi) in sec:
        Cs.append(pad(L.rvec(i) - L.rvec(j))); b = np.zeros(ka); b[n - 1 + i] = -1 / L.M[i]; Bs.append(b)
        a.append(lo); kk.append(hi - lo)
    mc = len(Cs)
    for i in range(n):
        v0 = L.coff[i] * L.om0; u0 = float(np.clip(v0, -L.umax[i], L.umax[i]))
        up = (np.clip(v0 + Wv[i], -L.umax[i], L.umax[i]) - u0) / Wv[i]; dn = (u0 - np.clip(v0 - Wv[i], -L.umax[i], L.umax[i])) / Wv[i]
        lo = min(up, dn, 1.0) * (1 - 1e-12)
        row = pad(L.coff[i] * L.wvec(i) + Kz[i])
        if wash: row[k + i] = -1.0
        Cs.append(row); b = np.zeros(ka); b[n - 1 + i] = -1 / L.M[i]; Bs.append(b); a.append(lo); kk.append(1.0 - lo)
    C = np.array(Cs); B = np.array(Bs).T; a = np.array(a); kk = np.array(kk)
    A0 = np.zeros((ka, ka))
    for i in range(1, n): A0[i - 1, :k] = 2 * np.pi * (L.wvec(i) - L.wvec(0))
    Bz = np.zeros((ka, n))
    if wash:
        A0[k:, :k] = Kz / Tw; A0[k:, k:] = -np.eye(n) / Tw; Bz[k:, :] = np.eye(n) / Tw
    A = A0 + B @ np.diag(a) @ C
    Ephi = np.zeros((C.shape[0], n)); Ephi[mc:, :] = np.eye(n)
    Bphi = B @ np.diag(a) @ Ephi + Bz
    boxes = [(pad(L.rvec(i) - L.rvec(j)), float(dm[(i, j)])) for (i, j) in sorted(dm)]
    sat_rows = [(C[mc + i], float(Wv[i])) for i in range(n)]
    return dict(A=A, A0=A0, B=B, C=C, a=a, kk=kk, boxes=boxes, sat_rows=sat_rows, Ephi=Ephi, Bphi=Bphi, ka=ka, mc=mc, wash=wash)


def scaling(ka):
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi), np.ones(ka - k)]); return np.diag(sv), np.diag(1 / sv)


OBJ = os.environ.get("E27_OBJ", "full")      # full: log det Q; proj: log det of the e-block (projection onto e)


def solve(dm, Wv, K, Tw, beta, eps=1e-7, obj=None, points=()):
    """Q-form, max log det Q (or of its e-block: the projection of the set onto the 19 swing states). Returns sol dict (P, lam) scaled so every box holds with margin, or None."""
    m_ = build(dm, Wv, K, Tw); A, B, C, kk, ka = m_["A"], m_["B"], m_["C"], m_["kk"], m_["ka"]; m = C.shape[0]
    S, Si = scaling(ka)
    As, Bs, Cs = S @ A @ Si, S @ B @ np.diag(kk), C @ Si
    Q = cp.Variable((ka, ka), symmetric=True); t = cp.Variable(m)
    BT = Bs @ cp.diag(t)
    top = cp.hstack([Q @ As.T + As @ Q + beta * Q, BT + Q @ Cs.T]); bot = cp.hstack([(BT + Q @ Cs.T).T, -2 * cp.diag(t)])
    Lm = cp.vstack([top, bot])
    cons = [0.5 * (Lm + Lm.T) << -eps * np.eye(ka + m), t >= 1e-6, Q >> 1e-9 * np.eye(ka)]
    for (cv, mm) in m_["boxes"] + m_["sat_rows"]:
        cs_ = Si @ cv; cons.append(cs_ @ Q @ cs_ <= (1 - 1e-5) * mm ** 2)
    for x in points:                                       # the set must contain these (augmented) deviations
        xs_ = (S @ np.asarray(x, float)).reshape(-1, 1)
        cons.append(cp.bmat([[np.array([[1.0 - 1e-4]]), xs_.T], [xs_, Q]]) >> 0)
    obj = OBJ if obj is None else obj
    prob = cp.Problem(cp.Maximize(cp.log_det(Q[:k, :k]) if (obj == "proj" and ka > k) else cp.log_det(Q)), cons)
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception:
        return None
    if Q.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None
    Qv = 0.5 * (Q.value + Q.value.T)
    if np.linalg.eigvalsh(Qv).min() <= 0: return None
    P = S @ np.linalg.inv(Qv) @ S; P = 0.5 * (P + P.T); lam = 1.0 / np.maximum(t.value, 1e-9) / kk ** 2
    Pinv = np.linalg.inv(P)
    use = max(float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in m_["boxes"] + m_["sat_rows"])
    sc = max(1.0, use) * (1 + 1e-6)
    return dict(P=P * sc, lam=lam * sc, status=prob.status)


def _iv_box_ok(Pi, cv, lim):
    N = len(Pi)
    Mb = [[iv.mpf(float(lim)) ** 2 * Pi[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(N)] for i in range(N)]
    return iv_chol_pd(Mb)[0]


def verify(dm, Wv, K, Tw, beta, sol, gamma=0.0):
    """Interval check of the P-form S-procedure matrix (with the residual block if gamma > 0), P > 0, all boxes.
    With gamma > 0, sol must carry mu and the saturation boxes are checked with the phi margin: |v_i| <= |C_i x| + gamma r
    where r^2 P - diag(I_19, 0) >= 0 is itself proved (so |e~| <= r on the set)."""
    m_ = build(dm, Wv, K, Tw); A, B, C, kk, ka = m_["A"], m_["B"], m_["C"], m_["kk"], m_["ka"]; m = C.shape[0]
    P, lam = sol["P"], np.asarray(sol["lam"], float)
    Pi, Ai, Bi, Ci = to_iv(P), to_iv(A), to_iv(B), to_iv(C)
    AtP = iv_matmul(iv_T(Ai), Pi); PB = iv_matmul(Pi, Bi)
    res = gamma > 0; nr = n if res else 0
    N_ = ka + m + nr; Mn = [[iv.mpf(0)] * N_ for _ in range(N_)]
    mu = iv.mpf(float(sol.get("mu", 0.0))); g2 = iv.mpf(float(gamma)) ** 2
    for i in range(ka):
        for j in range(ka):
            Mn[i][j] = -(AtP[i][j] + AtP[j][i] + iv.mpf(beta) * Pi[i][j])
        if res and i < k: Mn[i][i] = Mn[i][i] - mu * g2
    for i in range(ka):
        for o in range(m):
            v = -(PB[i][o] + Ci[o][i] * iv.mpf(float(kk[o])) * iv.mpf(float(lam[o]))); Mn[i][ka + o] = v; Mn[ka + o][i] = v
    for o in range(m): Mn[ka + o][ka + o] = iv.mpf(2.0) * iv.mpf(float(lam[o]))
    if res:
        Bp = to_iv(m_["Bphi"]); PBp = iv_matmul(Pi, Bp)
        for i in range(ka):
            for q in range(n):
                Mn[i][ka + m + q] = -PBp[i][q]; Mn[ka + m + q][i] = -PBp[i][q]
        for o in range(m):
            for q in range(n):
                v = -(iv.mpf(float(lam[o])) * iv.mpf(float(kk[o])) * iv.mpf(float(m_["Ephi"][o, q])))
                Mn[ka + o][ka + m + q] = v; Mn[ka + m + q][ka + o] = v
        for q in range(n): Mn[ka + m + q][ka + m + q] = mu
    ok_lmi, piv = iv_chol_pd(Mn); ok_P, _ = iv_chol_pd(Pi)
    ok_box = all(_iv_box_ok(Pi, cv, mm) for (cv, mm) in m_["boxes"])
    r = 0.0
    if res:
        Pinv = np.linalg.inv(P); r = float(np.sqrt(np.linalg.eigvalsh(Pinv[:k, :k]).max())) * (1 + 1e-6)
        Er = [[iv.mpf(r) ** 2 * Pi[i][j] - (iv.mpf(1) if (i == j and i < k) else iv.mpf(0)) for j in range(ka)] for i in range(ka)]
        ok_r = iv_chol_pd(Er)[0]
        ok_sat = ok_r and all((mm - gamma * r) > 0 and _iv_box_ok(Pi, cv, mm - gamma * r) for (cv, mm) in m_["sat_rows"])
    else:
        ok_sat = all(_iv_box_ok(Pi, cv, mm) for (cv, mm) in m_["sat_rows"])
    return dict(lmi_neg_def=bool(ok_lmi), lmi_pivots_ok=int(piv), lmi_size=N_, P_pos_def=bool(ok_P), boxes_ok=bool(ok_box and ok_sat), r_e=r)


def proved(ver): return bool(ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"])


def logdet(P):
    """log det of P^-1 restricted to the 19 swing states (projection of the set onto e; equals the full value if no washout)."""
    return float(np.linalg.slogdet(np.linalg.inv(P)[:k, :k])[1])


def adaptive(K, Tw, beta=0.1, starts=None, iters=10, verbose=False):
    """Adaptive per-pair / per-channel boxes (as e16 adapt.py / cct_lines.py), every accepted step interval-proved.
    starts: list of (pair box rad, Wv array). Returns dict(P, lam, dm, Wv, logdet, verified, log) or None."""
    pairs = pairs_now()
    v0 = L.coff * L.om0; headv = np.maximum(L.umax - np.abs(v0), 1e-4)   # saturation-input headroom (v units)
    if starts is None:
        if K is None or np.abs(K).max() == 0:
            head = np.maximum((L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff), 1e-4)
            starts = [(d, L.coff * np.maximum(head, wf)) for (d, wf) in ((0.7, 0.6), (0.5, 0.1), (0.4, 0.05), (0.3, 0.02))]
        else:
            starts = [(d, np.maximum(L.umax, 1e-3) * f) for (d, f) in ((0.7, 4.0), (0.5, 4.0), (0.5, 2.0), (0.4, 1.0), (0.3, 0.5))]
    log = []

    def run(dm, Wv):
        t0 = time.time(); sol = solve(dm, Wv, K, Tw, beta)
        if sol is None: log.append(dict(stage="solve", ok=False, s=round(time.time() - t0, 1))); return None
        ver = verify(dm, Wv, K, Tw, beta, sol)
        log.append(dict(stage="verify", ok=proved(ver), logdet=logdet(sol["P"]), s=round(time.time() - t0, 1)))
        if verbose: print(log[-1], flush=True)
        return (sol, logdet(sol["P"]), ver) if proved(ver) else None

    cur = None
    for (d0_, Wv) in starts:
        dm = {p: d0_ for p in pairs}; Wv = np.maximum(np.asarray(Wv, float), 1e-4); cur = run(dm, Wv)
        if cur is not None: break
    if cur is None: return None
    ka = cur[0]["P"].shape[0]; mc = len(L.coupling_sectors(dm))
    grow = 1.3
    for _ in range(iters):
        Pinv = np.linalg.inv(cur[0]["P"]); new = {}
        for (i, j) in pairs:
            c = np.zeros(ka); c[:k] = L.rvec(i) - L.rvec(j); ext = float(np.sqrt(c @ Pinv @ c))
            new[(i, j)] = dm[(i, j)] * grow if ext >= 0.98 * dm[(i, j)] else max(ext * 1.02, 0.02)
        C = build(dm, Wv, K, Tw)["C"]; Wn = Wv.copy()
        for i in range(n):
            c = C[mc + i]; ext = float(np.sqrt(c @ Pinv @ c))
            Wn[i] = Wv[i] * grow if ext >= 0.98 * Wv[i] else max(ext * 1.02, min(headv[i], Wv[i]))
        r = run(new, Wn)
        if r is not None and r[1] > cur[1] + 1e-3: dm, cur, Wv = new, r, Wn
        else: grow = 1 + (grow - 1) / 2
        if grow < 1.02: break
    return dict(P=cur[0]["P"], lam=cur[0]["lam"], dm=dm, Wv=Wv, logdet=cur[1], verified=cur[2], log=log)


def gamma_solve(dm, Wv, K, Tw, beta, gamma, Pref):
    """P-form SDP with the residual block (E23 residual_gamma extended to the washout). Returns sol (P, lam, mu)."""
    m_ = build(dm, Wv, K, Tw); A, B, C, kk, ka = m_["A"], m_["B"], m_["C"], m_["kk"], m_["ka"]; m = C.shape[0]
    P = cp.Variable((ka, ka), symmetric=True); lam = cp.Variable(m, nonneg=True); mu = cp.Variable(nonneg=True)
    Ie = np.zeros((ka, ka)); Ie[:k, :k] = np.eye(k); Kl = np.diag(kk)
    M11 = A.T @ P + P @ A + beta * P + gamma ** 2 * mu * Ie
    M12 = P @ B + C.T @ Kl @ cp.diag(lam); M13 = P @ m_["Bphi"]
    M22 = -2 * cp.diag(lam); M23 = cp.diag(lam) @ Kl @ m_["Ephi"]; M33 = -mu * np.eye(n)
    Mat = cp.bmat([[M11, M12, M13], [M12.T, M22, M23], [M13.T, M23.T, M33]])
    cons = [0.5 * (Mat + Mat.T) << -1e-7 * np.eye(ka + m + n), P >> 1e-8 * np.eye(ka)]
    for (cv, mm) in m_["boxes"] + m_["sat_rows"]: cons.append(P - np.outer(cv, cv) / mm ** 2 >> 0)
    prob = cp.Problem(cp.Minimize(cp.trace(np.linalg.inv(Pref) @ P)), cons)
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception:
        return None
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None
    Pv = 0.5 * (P.value + P.value.T); lv = np.maximum(lam.value, 0); mv = max(float(mu.value), 0.0)
    Pinv = np.linalg.inv(Pv); lmax = float(np.linalg.eigvalsh(Pinv[:k, :k]).max())
    need = [float(np.sqrt(cv @ Pinv @ cv)) / mm for (cv, mm) in m_["boxes"]]
    need += [(float(np.sqrt(cv @ Pinv @ cv)) + gamma * np.sqrt(lmax)) / mm for (cv, mm) in m_["sat_rows"]]
    sc = max(1.0, max(need)) ** 2 * (1 + 1e-5)
    return dict(P=Pv * sc, lam=lv * sc, mu=mv * sc)


def gamma_bisect(dm, Wv, K, Tw, beta, Pref, gmax=4.0, it=8, g0=None):
    lo, hi, best, log = 0.0, gmax, None, []
    for i in range(it):
        g = (lo + hi) / 2 if (i or g0 is None) else g0
        t0 = time.time(); sol = gamma_solve(dm, Wv, K, Tw, beta, g, Pref); ok = False; ver = None
        if sol is not None:
            ver = verify(dm, Wv, K, Tw, beta, sol, gamma=g); ok = proved(ver)
        log.append(dict(gamma=g, feasible=sol is not None, proved=ok, verify=ver, s=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if ok: lo, best = g, (g, sol)
        else: hi = g
    return (best[0] if best else 0.0), (best[1] if best else None), log
