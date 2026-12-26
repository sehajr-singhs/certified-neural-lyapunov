"""E16g: Lur'e-Postnikov (energy-like) certificate for the full NE39 system with saturation inside.

V(e) = e^T P e + sum_o eta_o * I_o(y_o),   I_o(y) = int_0^y phi_o(s) ds,   eta_o >= 0,   y_o = C_o e
over the same 90 coupling nonlinearities and 10 saturating droops as lure_q.py. The integrals are closed form:
    coupling: F[cos d - cos(d+y) - y sin d] + G[sin(d+y) - sin d - y cos d]
    droop:    int_0^w (sat(c(om0+s)) - sat(c om0)) ds   (piecewise quadratic/linear)
so V is the classical energy-function shape (it carries the sine geometry) plus a free quadratic.

Decrease. With e' = A0 e + B phi (A0: angle kinematics only; every droop and coupling term is a nonlinearity),
    dV/dt = 2 e^T P (A0 e + B phi) + phi^T H C (A0 e + B phi),   H = diag(eta)
and on the sector box  a_o y^2 <= phi_o y <= b_o y^2  we use I_o(y) <= b_o y^2 / 2 for the beta V term. So
dV/dt + beta V <= 0 there if (S-procedure, lam >= 0)
    [[A0^T P + P A0 + beta P + beta/2 C^T H B_ C - C^T Lam_ab C,  P B + A0^T C^T H / 2 + C^T Lam (a+b)/2],
     [.,                                                          sym(H C B) - Lam]]  <= 0          (B_ = diag(b))
which is LINEAR in (P, eta, lam).
Containment. I_o(y) >= a_o y^2 / 2, so V >= e^T P_low e with P_low = P + C^T H diag(a) C / 2. Requiring P_low > 0 and
P_low - c c^T / m^2 >= 0 for every box (c, m) puts all of {V <= 1} inside the boxes. Then {V <= 1} is invariant, V
decays at rate beta, and V >= e^T P_low e forces e -> 0: {V <= 1} is a proved inner estimate of the region of attraction.
Objective: the certified set contains the ellipsoid {e^T P_up e <= 1}, P_up = P + C^T H diag(b) C / 2. We shrink
log det P_up by the convex-concave (majorize-minimize) step: minimize tr(P_up_k^-1 P_up), repeated.
Proof check: interval Cholesky (mpmath.iv) of the negated LMI, of P_low, and of every P_low - c c^T / m^2, with the
stored float64 (P, eta, lam) taken as exact.
Env: E16_START (adapt json stem, gives the boxes and the warm start), E16_B, E16_ITER.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L
from lure_q import iv, iv_chol_pd, to_iv, iv_matmul, iv_T

n, k = L.n, L.k
BETA = float(os.environ.get("E16_B", "0.1")); ITER = int(os.environ.get("E16_ITER", "4"))
START = os.environ.get("E16_START", "adapt_b0.1_d0.7_w0.6_aw")
OUT = os.path.join(ROOT, "results", "e16")


def load_start():
    js = json.load(open(os.path.join(OUT, START + ".json")))
    dm = {}
    for key, v in js["pair_dmax"].items():
        i, j = (int(t) - 1 for t in key.split("-")); dm[(i, j)] = float(v)
    W = np.array(js["W"], float)
    P0 = np.load(os.path.join(OUT, START.replace("adapt_", "adapt_P_") + ".npy"))
    return dm, W, P0


def build(dm, W):
    """Unshifted sector data: every nonlinearity phi_o(y_o) with a_o y^2 <= phi y <= b_o y^2."""
    C, Bm, a, b, kind = [], [], [], [], []
    for (i, j, lo, hi) in L.coupling_sectors(dm):
        C.append(L.rvec(i) - L.rvec(j)); col = np.zeros(k); col[n - 1 + i] = -1 / L.M[i]; Bm.append(col)
        a.append(lo); b.append(hi); kind.append(("pair", i, j))
    for i in range(n):
        lo, hi = L.droop_sector(i, W[i])
        C.append(L.wvec(i)); col = np.zeros(k); col[n - 1 + i] = -1 / L.M[i]; Bm.append(col)
        a.append(lo); b.append(hi * (1 + 1e-12)); kind.append(("droop", i))
    A0 = np.zeros((k, k))
    for i in range(1, n):
        A0[i - 1] = 2 * np.pi * (L.wvec(i) - L.wvec(0))
    pairs = sorted(dm)
    boxes = [(L.rvec(i) - L.rvec(j), dm[(i, j)]) for (i, j) in pairs] + [(L.wvec(i), W[i]) for i in range(n)]
    return A0, np.array(Bm).T, np.array(C), np.array(a), np.array(b), kind, boxes


def lmi_blocks(A0, B, C, a, b, P, eta, lam, beta, lib=np):
    """The decrease matrix (must be <= 0). Works with numpy arrays or cvxpy expressions."""
    if lib is cp:
        H = cp.diag(eta); Lab = cp.diag(cp.multiply(lam, a * b)); Lm = cp.diag(cp.multiply(lam, (a + b) / 2)); Lam = cp.diag(lam)
        Hb = cp.diag(cp.multiply(eta, b))
    else:
        H = np.diag(eta); Lab = np.diag(lam * a * b); Lm = np.diag(lam * (a + b) / 2); Lam = np.diag(lam); Hb = np.diag(eta * b)
    M11 = A0.T @ P + P @ A0 + beta * P + (beta / 2) * (C.T @ Hb @ C) - C.T @ Lab @ C
    M12 = P @ B + 0.5 * (A0.T @ C.T @ H) + C.T @ Lm
    HCB = H @ (C @ B)
    M22 = 0.5 * (HCB + HCB.T) - Lam
    return M11, M12, M22


def solve(dm, W, Pref, beta=BETA, eps=float(os.environ.get("E16_EPS", "1e-5"))):
    A0, B, C, a, b, kind, boxes = build(dm, W); m = C.shape[0]
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); S = np.diag(sv); Si = np.diag(1 / sv)
    # scaled coordinates e_s = S e: A0_s = S A0 Si, B_s = S B, C_s = C Si; P_s = Si P Si
    A0s, Bs, Cs = S @ A0 @ Si, S @ B, C @ Si
    P = cp.Variable((k, k), symmetric=True); eta = cp.Variable(m, nonneg=True); lam = cp.Variable(m, nonneg=True)
    M11, M12, M22 = lmi_blocks(A0s, Bs, Cs, a, b, P, eta, lam, beta, lib=cp)
    Mat = cp.bmat([[M11, M12], [M12.T, M22]])
    Plow = P + 0.5 * (Cs.T @ cp.diag(cp.multiply(eta, a)) @ Cs)
    Pup = P + 0.5 * (Cs.T @ cp.diag(cp.multiply(eta, b)) @ Cs)
    cons = [0.5 * (Mat + Mat.T) << -eps * np.eye(k + m), Plow >> 1e-9 * np.eye(k)]
    for (cv, mm) in boxes:
        cs_ = Si @ cv
        cons.append(Plow - np.outer(cs_, cs_) / ((1 - 1e-5) * mm ** 2) >> 0)
    Wt = np.linalg.inv(Si @ Pref @ Si)                      # majorize log det P_up at the reference
    prob = cp.Problem(cp.Minimize(cp.trace(Wt @ Pup)), cons)
    t0 = time.time()
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception as ex:
        return None, dict(status="error " + str(ex)[:60])
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None, dict(status=prob.status)
    Pv = S @ (0.5 * (P.value + P.value.T)) @ S
    return dict(P=Pv, eta=np.maximum(eta.value, 0), lam=np.maximum(lam.value, 0)), dict(status=prob.status, seconds=round(time.time() - t0, 1))


def p_low_up(C, a, b, P, eta):
    return P + 0.5 * C.T @ np.diag(eta * a) @ C, P + 0.5 * C.T @ np.diag(eta * b) @ C


def verify(dm, W, sol, beta=BETA):
    A0, B, C, a, b, kind, boxes = build(dm, W); m = C.shape[0]
    P, eta, lam = sol["P"], sol["eta"], sol["lam"]
    Pi, A0i, Bi, Ci = to_iv(P), to_iv(A0), to_iv(B), to_iv(C)
    ai = [iv.mpf(float(v)) for v in a]; bi = [iv.mpf(float(v)) for v in b]
    ei = [iv.mpf(float(v)) for v in eta]; li = [iv.mpf(float(v)) for v in lam]
    zero = iv.mpf(0); bt = iv.mpf(beta)
    AtP = iv_matmul(iv_T(A0i), Pi); PB = iv_matmul(Pi, Bi); CB = iv_matmul(Ci, Bi)
    AtCt = iv_matmul(iv_T(A0i), iv_T(Ci))                    # k x m
    N = k + m; Mn = [[zero] * N for _ in range(N)]
    for i in range(k):
        for j in range(i, k):
            s_ = AtP[i][j] + AtP[j][i] + bt * Pi[i][j]
            for o in range(m):
                if Ci[o][i].a == 0 and Ci[o][i].b == 0: continue
                if Ci[o][j].a == 0 and Ci[o][j].b == 0: continue
                s_ = s_ + Ci[o][i] * Ci[o][j] * (bt / 2 * ei[o] * bi[o] - li[o] * ai[o] * bi[o])
            Mn[i][j] = -s_; Mn[j][i] = -s_
    for i in range(k):
        for o in range(m):
            v = PB[i][o] + AtCt[i][o] * ei[o] / 2 + Ci[o][i] * li[o] * (ai[o] + bi[o]) / 2
            Mn[i][k + o] = -v; Mn[k + o][i] = -v
    for o in range(m):
        for q in range(o, m):
            v = (ei[o] * CB[o][q] + ei[q] * CB[q][o]) / 2 - (li[o] if o == q else zero)
            Mn[k + o][k + q] = -v; Mn[k + q][k + o] = -v
    ok_lmi, piv = iv_chol_pd(Mn)
    # P_low and the boxes, in intervals
    Plow = [[Pi[i][j] + sum((Ci[o][i] * Ci[o][j] * ei[o] * ai[o] / 2 for o in range(m)
                              if not (Ci[o][i].a == 0 and Ci[o][i].b == 0) and not (Ci[o][j].a == 0 and Ci[o][j].b == 0)), zero)
             for j in range(k)] for i in range(k)]
    ok_low, _ = iv_chol_pd(Plow)
    ok_box = True
    for (cv, mm) in boxes:
        Mb = [[Plow[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) / iv.mpf(float(mm)) ** 2 for j in range(k)] for i in range(k)]
        okb, _ = iv_chol_pd(Mb); ok_box = ok_box and okb
    return dict(lmi_neg_def=ok_lmi, lmi_pivots_ok=piv, P_low_pos_def=ok_low, boxes_ok=ok_box)


# ---------------- exact V (closed-form integrals), for coverage and CCT ----------------
def make_V(dm, W, sol):
    A0, B, C, a, b, kind, boxes = build(dm, W)
    P, eta = sol["P"], sol["eta"]
    u0 = L.sat(L.coff * L.om0)

    def V(E):                                   # E: (N, k)
        out = np.einsum("bi,ij,bj->b", E, P, E)
        Y = E @ C.T
        for o, kd in enumerate(kind):
            if eta[o] == 0: continue
            y = Y[:, o]
            if kd[0] == "pair":
                i, j = kd[1], kd[2]; d = L.d0[i] - L.d0[j]; Fij, Gij = L.F[i, j], L.G[i, j]
                I = Fij * (np.cos(d) - np.cos(d + y) - y * np.sin(d)) + Gij * (np.sin(d + y) - np.sin(d) - y * np.cos(d))
            else:
                i = kd[1]; c_, um = L.coff[i], L.umax[i]; u0i = float(u0[i])
                # int_0^w (sat(c(om0+s)) - u0) ds by fine quadrature-free piecewise formula
                s1 = (um / c_ - L.om0); s2 = (-um / c_ - L.om0)        # saturation breakpoints in w
                wpos = np.clip(y, 0, s1); wneg = np.clip(y, s2, 0)
                I = 0.5 * c_ * (wpos ** 2 + wneg ** 2) + (c_ * L.om0 - u0i) * (wpos + wneg)
                I = I + np.where(y > s1, (um - u0i) * (y - s1), 0) + np.where(y < s2, (-um - u0i) * (y - s2), 0)
            out = out + eta[o] * I
        return out
    return V, boxes


def evaluate(dm, W, sol):
    """Exact-V coverage along the 500 E15 directions and certified CCT on the 10 faults (1 ms grid)."""
    import cct as CC
    V, boxes = make_V(dm, W, sol)
    P13 = np.load(os.path.join(ROOT, "results", "e13", "quad_full_P.npy"))
    s_true = np.load(os.path.join(ROOT, "results", "e15", "true_roa_full_s.npy")); Nd = len(s_true)
    r0 = np.random.default_rng(0); U = r0.standard_normal((Nd, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    D = U @ np.linalg.cholesky(np.linalg.inv(P13)).T
    # first crossing of V = 1 along each ray, on a fine scale grid then bisection
    grid = np.linspace(0, 1.5 * s_true.max(), 3001)[1:]
    first = np.full(Nd, grid[-1])
    for b0 in range(0, Nd, 50):
        Db = D[b0:b0 + 50]
        Vg = V((grid[None, :, None] * Db[:, None, :]).reshape(-1, k)).reshape(len(Db), -1)
        for r in range(len(Db)):
            idx = np.nonzero(Vg[r] > 1)[0]
            if len(idx):
                lo = grid[idx[0] - 1] if idx[0] > 0 else 0.0; hi = grid[idx[0]]
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if V((mid * Db[r])[None])[0] > 1: hi = mid
                    else: lo = mid
                first[b0 + r] = lo
    cov = first / s_true
    rows = []
    for kf in range(n):
        tr = CC.fault_traj(kf, T=1.0); E = CC.err(tr, L.d0); Vt = V(E)
        out = np.nonzero(Vt > 1)[0]
        rows.append(float((out[0] - 1) * CC.DT) if len(out) else 1.0)
    return dict(coverage_median=float(np.median(cov)), coverage_min=float(cov.min()), coverage_max=float(cov.max()),
                cert_cct_s=rows)


if __name__ == "__main__":
    dm, W, P0 = load_start()
    print("start", START, "beta", BETA, flush=True)
    Pref = P0; best = None; log = []
    A0, B, C, a, b, kind, boxes = build(dm, W)
    for it in range(ITER):
        sol, info = solve(dm, W, Pref)
        rec = dict(it=it, **info)
        if sol is not None:
            Plow, Pup = p_low_up(C, a, b, sol["P"], sol["eta"])
            rec["logdet_Pup_inv"] = float(-np.linalg.slogdet(Pup)[1]); rec["eta_nonzero"] = int((sol["eta"] > 1e-8).sum())
            ver = verify(dm, W, sol); rec.update(ver)
            rec["ok"] = bool(ver["lmi_neg_def"] and ver["P_low_pos_def"] and ver["boxes_ok"])
            np.savez(os.path.join(OUT, f"popov_it{it}_b{BETA:g}_{START.replace('adapt_', '')}_raw.npz"), P=sol["P"], eta=sol["eta"], lam=sol["lam"])
            try:
                rec["eval"] = evaluate(dm, W, sol)
            except Exception as ex:
                rec["eval"] = "error " + repr(ex)[:200]
            np.savez(os.path.join(OUT, f"popov_it{it}_b{BETA:g}_{START.replace('adapt_', '')}.npz"), P=sol["P"], eta=sol["eta"], lam=sol["lam"])
            if rec["ok"] and (best is None or rec["logdet_Pup_inv"] > best[0]["logdet_Pup_inv"]):
                best = (rec, sol)
            Pref = Pup
        log.append(rec); print(json.dumps(rec), flush=True)
        if sol is None: break
    tag = f"popov_b{BETA:g}_{START.replace('adapt_', '')}"
    if best:
        np.savez(os.path.join(OUT, tag + ".npz"), P=best[1]["P"], eta=best[1]["eta"], lam=best[1]["lam"])
    json.dump(dict(start=START, beta=BETA, log=log, best=(best[0] if best else None)), open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print("BEST", json.dumps(best[0] if best else None))
