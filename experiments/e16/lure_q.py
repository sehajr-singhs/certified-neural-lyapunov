"""E16: sector (Lur'e) certificate for the FULL ten-machine NE39 system with the droop saturation INSIDE the certificate.

Why: the E13 full-system certificate is capped by generator 1's droop saturating at 0.0144 Hz. Here saturation is just
another sector nonlinearity, so the set may go past it.

Coordinates e = [r_2..r_10, w_1..w_10] around the exact (Newton-refined) equilibrium (delta*, common frequency om0):
    r_i = (delta_i - delta_1) - (delta_i* - delta_1*),   w_i = omega_i - om0
    r_i' = 2 pi (w_i - w_1)
    M_i w_i' = -u_i(w_i) - sum_{j != i} phi_ij(r_i - r_j)
    phi_ij(D) = F_ij [sin(d_ij* + D) - sin d_ij*] + G_ij [cos(d_ij* + D) - cos d_ij*]
    u_i(w)    = sat(c_i (om0 + w)) - sat(c_i om0)                (the real saturating droop)
Sectors, all rigorous on the set:
    phi_ij(D)/D in [a, b] on |D| <= Dmax  (40,001-point grid plus the Lipschitz margin |d/dD (phi/D)| <= (|F|+|G|)/2)
    u_i(w)/w   in [kappa_i c_i, c_i] on |w| <= W_i (u/w is monotone in |w|, so the endpoints give the exact minimum)
Loop transformation: nonlinearity = a * y + psi, psi in sector [0, k], k = b - a, y = C e. With A = A0 + B diag(a) C, the
S-procedure condition for V = e^T P e, dV/dt + beta V <= 0, is
    [[A^T P + P A + beta P, P B + C^T K Lam], [., -2 Lam]] <= 0,
and the congruence diag(Q, T), Q = P^-1, T = Lam^-1, makes it LINEAR in (Q, T):
    [[Q A^T + A Q + beta Q, B T + Q C^T K], [., -2 T]] <= 0.
Containment of {e^T Q^-1 e <= 1} in |c^T e| <= m is c^T Q c <= m^2, also linear. Maximize log det Q.

Proof check (after the solve, independent of the solver): P = inv(Q) is rounded to the stored float64 matrix, and with
that exact P every condition is verified in INTERVAL arithmetic (mpmath.iv): the P-form matrix above is negative definite
(interval Cholesky of its negation has positive pivots), P is positive definite, and each m^2 P - c c^T is PSD (so the
set is inside every sector box). beta = 1 (Prop 2) throughout.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
from scipy.optimize import fsolve

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_system

s = load_system()
n = s["n"]; M = np.asarray(s["M"], float); F = np.asarray(s["F"], float); G = np.asarray(s["G"], float)
coff = np.asarray(s["linear_coff"], float).reshape(-1); umax = np.asarray(s["max_action"], float).reshape(-1)
Pm = np.asarray(s["Pm"], float).reshape(-1)
BETA = 1.0
k = 2 * n - 1
sat = lambda v: np.clip(v, -umax, umax)


def equilibrium():
    x0 = np.load(os.path.join(ROOT, "results", "equilibrium_seed0.npy")).reshape(-1).astype(float)
    d1 = x0[0]

    def res(z):
        d = np.concatenate([[d1], z[:n - 1]]); om = z[n - 1]
        dij = d[:, None] - d[None, :]
        Pe = (F * np.sin(dij)).sum(1) + (G * (np.cos(dij) - np.eye(n))).sum(1)
        return Pm - sat(coff * om) - Pe

    z = fsolve(res, np.concatenate([x0[1:n], [x0[n:].mean()]]), xtol=1e-15)
    z = fsolve(res, z, xtol=1e-15)
    d = np.concatenate([[d1], z[:n - 1]]); om0 = float(z[n - 1])
    return d, om0, float(np.abs(res(z)).max())


d0, om0, EQ_RES = equilibrium()


def rvec(i):
    v = np.zeros(k)
    if i > 0: v[i - 1] = 1.0
    return v


def wvec(i):
    v = np.zeros(k); v[n - 1 + i] = 1.0; return v


def dm_of(dmax, i, j):
    """dmax is one number for every pair, or a dict {(i, j) with i < j: bound} (adaptive per-pair boxes)."""
    return float(dmax[(min(i, j), max(i, j))]) if isinstance(dmax, dict) else float(dmax)


def coupling_sectors(dmax, npts=40001):
    out = []
    for i in range(n):
        for j in range(n):
            if i == j or (F[i, j] == 0 and G[i, j] == 0): continue
            dm = dm_of(dmax, i, j)
            D = np.linspace(-dm, dm, npts); D = D[np.abs(D) > 1e-12]; step = 2 * dm / (npts - 1)
            dd = d0[i] - d0[j]
            g = (F[i, j] * (np.sin(dd + D) - np.sin(dd)) + G[i, j] * (np.cos(dd + D) - np.cos(dd))) / D
            marg = (abs(F[i, j]) + abs(G[i, j])) / 2 * step + 1e-12
            out.append((i, j, float(g.min() - marg), float(g.max() + marg)))
    return out


def droop_sector(i, W):
    u0 = sat(coff * om0)[i]
    up = (np.clip(coff[i] * (om0 + W), -umax[i], umax[i]) - u0) / W
    dn = (u0 - np.clip(coff[i] * (om0 - W), -umax[i], umax[i])) / W
    lo = min(up, dn, coff[i])
    return float(lo * (1 - 1e-12)), float(coff[i])


def build(dmax, W):
    """Rows of C, columns of B, lower slopes a, widths kk for every nonlinearity (90 couplings + 10 droops)."""
    Cs, Bs, a, kk, tags = [], [], [], [], []
    for (i, j, lo, hi) in coupling_sectors(dmax):
        Cs.append(rvec(i) - rvec(j)); b = np.zeros(k); b[n - 1 + i] = -1 / M[i]; Bs.append(b)
        a.append(lo); kk.append(hi - lo); tags.append(("pair", i, j))
    for i in range(n):
        lo, hi = droop_sector(i, W[i])
        Cs.append(wvec(i)); b = np.zeros(k); b[n - 1 + i] = -1 / M[i]; Bs.append(b)
        a.append(lo); kk.append(hi - lo); tags.append(("droop", i))
    C = np.array(Cs); B = np.array(Bs).T; a = np.array(a); kk = np.array(kk)
    A0 = np.zeros((k, k))
    for i in range(1, n):
        A0[i - 1] = 2 * np.pi * (wvec(i) - wvec(0))
    A = A0 + B @ np.diag(a) @ C
    # containment boxes: every coupled pair |r_i - r_j| <= dmax, every |w_i| <= W_i
    pairs = sorted({(min(t[1], t[2]), max(t[1], t[2])) for t in tags if t[0] == "pair"})
    boxes = [(rvec(i) - rvec(j), dm_of(dmax, i, j)) for (i, j) in pairs] + [(wvec(i), W[i]) for i in range(n)]
    return A, B, C, a, kk, boxes


def solve(dmax, W, solver="CLARABEL", eps=1e-7, beta=None, points=(), objective="logdet"):
    """Maximize log det Q (or feasibility with extra points that must lie in the set). The problem is solved in scaled
    coordinates (angles in rad, frequencies times 2 pi) for conditioning; P is mapped back exactly before the check."""
    beta = BETA if beta is None else beta
    A, B, C, a, kk, boxes = build(dmax, W); m = C.shape[0]
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); S = np.diag(sv); Si = np.diag(1 / sv)
    # channels normalized to unit sector width: psi = kk * psi_hat, B_hat = B diag(kk); lam = lam_hat / kk^2
    As, Bs, Cs = S @ A @ Si, S @ B @ np.diag(kk), C @ Si
    Q = cp.Variable((k, k), symmetric=True); t = cp.Variable(m)
    BT = Bs @ cp.diag(t)
    top = cp.hstack([Q @ As.T + As @ Q + beta * Q, BT + Q @ Cs.T])
    bot = cp.hstack([(BT + Q @ Cs.T).T, -2 * cp.diag(t)])
    Lm = cp.vstack([top, bot])
    cons = [0.5 * (Lm + Lm.T) << -eps * np.eye(k + m), t >= 1e-6, Q >> 1e-9 * np.eye(k)]
    cons += [(Si @ cv) @ Q @ (Si @ cv) <= (1 - 1e-5) * mm ** 2 for (cv, mm) in boxes]
    for x in points:
        xs_ = (S @ x).reshape(-1, 1)
        cons.append(cp.bmat([[np.array([[1.0 - 1e-5]]), xs_.T], [xs_, Q]]) >> 0)
    obj = cp.Maximize(cp.log_det(Q)) if objective == "logdet" else cp.Maximize(0)
    prob = cp.Problem(obj, cons)
    t0 = time.time(); used = solver
    try:
        prob.solve(solver=solver, **({"max_iter": 400, "static_regularization_constant": 1e-7} if solver == "CLARABEL" else {}))
    except Exception as ex:
        if not os.environ.get("E16_SCS"):
            return dict(dmax=dmax, status="error " + str(ex)[:60], ok=False), None
        used = "SCS"
        try:
            prob.solve(solver="SCS", eps=1e-9, max_iters=50000)
        except Exception as ex2:
            return dict(dmax=dmax, status="error " + str(ex2)[:80], ok=False), None
    if Q.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return dict(dmax=dmax, status=prob.status, ok=False, seconds=round(time.time() - t0, 1)), None
    Qv = 0.5 * (Q.value + Q.value.T); tv = np.maximum(t.value, 1e-9)
    Ps = np.linalg.inv(Qv); P = S @ Ps @ S; P = 0.5 * (P + P.T); lam = 1.0 / tv / kk ** 2
    # the LMI is homogeneous in (P, lam): scale both so every containment box holds with a small margin
    Pinv = np.linalg.inv(P); use = max(float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in boxes)
    sc = max(1.0, use) * (1 + 1e-6); P = P * sc; lam = lam * sc
    return dict(dmax=dmax, status=prob.status, solver=used, seconds=round(time.time() - t0, 1)), dict(P=P, lam=lam)


# ---------------- rigorous interval verification ----------------
from mpmath import iv, mpf
iv.dps = 30


def iv_chol_pd(Mf):
    """True iff the symmetric matrix (given as a list of lists of iv intervals) is certainly positive definite."""
    N = len(Mf); Lm = [[None] * N for _ in range(N)]
    for j in range(N):
        sacc = Mf[j][j]
        for p in range(j): sacc = sacc - Lm[j][p] * Lm[j][p]
        if not (sacc.a > 0): return False, j
        Lm[j][j] = iv.sqrt(sacc)
        for i in range(j + 1, N):
            sacc = Mf[i][j]
            for p in range(j): sacc = sacc - Lm[i][p] * Lm[j][p]
            Lm[i][j] = sacc / Lm[j][j]
    return True, N


def to_iv(X): return [[iv.mpf(float(X[i, j])) for j in range(X.shape[1])] for i in range(X.shape[0])]


def iv_matmul(X, Y):
    return [[sum((X[i][p] * Y[p][j] for p in range(len(Y))), iv.mpf(0)) for j in range(len(Y[0]))] for i in range(len(X))]


def iv_T(X): return [list(r) for r in zip(*X)]


def verify(dmax, W, P, lam, beta=None):
    beta = BETA if beta is None else beta
    """Interval check of every condition with the stored float64 P and multipliers lam (each taken as exact)."""
    A, B, C, a, kk, boxes = build(dmax, W); m = C.shape[0]
    # the sector numbers a, kk enter as exact floats: they were already widened by the rigorous margins
    Pi = to_iv(P); Ai = to_iv(A); Bi = to_iv(B); Ci = to_iv(C)
    lam = np.asarray(lam, float)
    AtP = iv_matmul(iv_T(Ai), Pi); PA = iv_T(AtP)
    PB = iv_matmul(Pi, Bi)
    Mneg = [[None] * (k + m) for _ in range(k + m)]
    for i in range(k):
        for j in range(k):
            Mneg[i][j] = -(AtP[i][j] + PA[i][j] + iv.mpf(beta) * Pi[i][j])
    for i in range(k):
        for o in range(m):
            v = -(PB[i][o] + Ci[o][i] * iv.mpf(float(kk[o])) * iv.mpf(float(lam[o])))
            Mneg[i][k + o] = v; Mneg[k + o][i] = v
    for o in range(m):
        for q in range(m):
            Mneg[k + o][k + q] = iv.mpf(2.0) * iv.mpf(float(lam[o])) if o == q else iv.mpf(0)
    ok_lmi, piv = iv_chol_pd(Mneg)
    ok_P, _ = iv_chol_pd(Pi)
    ok_box = True; worst = 0.0
    for (cv, mm) in boxes:
        Mb = [[iv.mpf(mm) ** 2 * Pi[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) for j in range(k)] for i in range(k)]
        # PSD with margin: m^2 P - c c^T >= 0 is checked as strict PD of (m^2 P - c c^T) + 0 (strictness is fine,
        # the solver keeps a margin); fall back to the Schur form value for the report
        okb, _ = iv_chol_pd(Mb)
        worst = max(worst, float(cv @ np.linalg.inv(P) @ cv) / mm ** 2)
        ok_box = ok_box and okb
    return dict(lmi_neg_def=ok_lmi, lmi_pivots_ok=piv, P_pos_def=ok_P, boxes_ok=ok_box, worst_box_use=worst)


def extents(P):
    Pinv = np.linalg.inv(P); ext = np.sqrt(np.diag(Pinv))
    return dict(rel_angle_extent_rad=[round(float(v), 4) for v in ext[:n - 1]],
                freq_extent_hz=[round(float(v), 4) for v in ext[n - 1:]], logdet_Pinv=float(np.linalg.slogdet(Pinv)[1]))


if __name__ == "__main__":
    BETA_RUN = float(os.environ.get("E16_B", "1.0")); TAG = "" if BETA_RUN == 1.0 else f"_b{BETA_RUN:g}"
    head = (umax - np.abs(coff * om0)) / np.abs(coff)
    print("equilibrium residual", EQ_RES, "om0", om0, "droop headroom Hz", np.round(head, 4).tolist(), flush=True)
    grid_d = [float(v) for v in os.environ.get("E16_D", "0.4,0.7,1.0,1.3").split(",")]
    grid_w = [float(v) for v in os.environ.get("E16_W", "0,0.05,0.1,0.2,0.4").split(",")]
    res = []; best = None
    for dmax in grid_d:
        for wf in grid_w:
            W = np.maximum(head, wf) if wf > 0 else head.copy()
            rec, sol = solve(dmax, W, beta=BETA_RUN)
            rec.update(w_floor=wf, beta=BETA_RUN)
            if sol is not None:
                rec.update(extents(sol["P"]))
                ver = verify(dmax, W, sol["P"], sol["lam"], beta=BETA_RUN); rec.update(ver)
                rec["ok"] = bool(ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"])
                if rec["ok"] and (best is None or rec["logdet_Pinv"] > best[0]["logdet_Pinv"]):
                    best = (rec, sol, W)
            res.append(rec)
            print(json.dumps({kk_: rec[kk_] for kk_ in rec if kk_ not in ("rel_angle_extent_rad",)}), flush=True)
    out_dir = os.path.join(ROOT, "results", "e16"); os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(equilibrium_residual=EQ_RES, om0=om0, sweep=res, best=(best[0] if best else None),
                   best_W=(best[2].tolist() if best else None), beta=BETA_RUN), open(os.path.join(out_dir, f"lure_q{TAG}.json"), "w"), indent=1)
    if best:
        np.save(os.path.join(out_dir, f"lure_P{TAG}.npy"), best[1]["P"]); np.save(os.path.join(out_dir, f"lure_lam{TAG}.npy"), best[1]["lam"])
        np.save(os.path.join(out_dir, f"lure_eq{TAG}.npy"), np.concatenate([d0, [om0]]))
        print("BEST", json.dumps(best[0]))
