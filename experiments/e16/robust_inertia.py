"""E16i: one certificate valid for every system inertia in a range, M_i(t) = kappa(t) M_i, kappa in [K_LO, K_HI].

Inertia changes neither the equilibrium nor the sector bounds; it scales the frequency rows of B (B = B0 / kappa), and
A = A0 + B diag(a) C, so the Q-form LMI of lure_q.py is AFFINE in theta = 1/kappa for fixed (Q, T). We impose it at
both vertices theta_lo, theta_hi with the SAME (Q, T); any theta in between is a convex combination, so the LMI holds
there too, and because V = e^T P e does not depend on kappa the decrease holds pointwise even when kappa changes in time
(e.g. inertia dropping as synchronous units are displaced by inverters). Both vertices are proved in interval arithmetic
with lure_q.verify (same P, same multipliers). Boxes are adapted as in adapt.py.
Env: E16_B, E16_KLO, E16_KHI, E16_D0, E16_W, E16_IT.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L

n, k = L.n, L.k
BETA = float(os.environ.get("E16_B", "0.1")); KLO = float(os.environ.get("E16_KLO", "0.7")); KHI = float(os.environ.get("E16_KHI", "1.3"))
D0 = float(os.environ.get("E16_D0", "0.7")); WF = float(os.environ.get("E16_W", "0.6")); IT = int(os.environ.get("E16_IT", "20"))
M0 = L.M.copy()
head = (L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff)
pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})


def build_at(dm, W, kappa):
    L.M = M0 * kappa
    try:
        return L.build(dm, W)
    finally:
        L.M = M0.copy()


def solve(dm, W, eps=1e-7):
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); S = np.diag(sv); Si = np.diag(1 / sv)
    Q = cp.Variable((k, k), symmetric=True)
    cons = [Q >> 1e-9 * np.eye(k)]; t = None; boxes = None; kk0 = None
    for kap in (KLO, KHI):
        A, B, C, a, kk, boxes = build_at(dm, W, kap)
        if t is None: t = cp.Variable(C.shape[0]); cons.append(t >= 1e-6); kk0 = kk
        As, Bs, Cs = S @ A @ Si, S @ B @ np.diag(kk), C @ Si
        BT = Bs @ cp.diag(t)
        top = cp.hstack([Q @ As.T + As @ Q + BETA * Q, BT + Q @ Cs.T]); bot = cp.hstack([(BT + Q @ Cs.T).T, -2 * cp.diag(t)])
        Lm = cp.vstack([top, bot]); cons.append(0.5 * (Lm + Lm.T) << -eps * np.eye(k + C.shape[0]))
    cons += [(Si @ cv) @ Q @ (Si @ cv) <= (1 - 1e-5) * mm ** 2 for (cv, mm) in boxes]
    prob = cp.Problem(cp.Maximize(cp.log_det(Q)), cons)
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception:
        return None
    if Q.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None
    Qv = 0.5 * (Q.value + Q.value.T); P = S @ np.linalg.inv(Qv) @ S; P = 0.5 * (P + P.T)
    lam = 1.0 / np.maximum(t.value, 1e-9) / kk0 ** 2
    Pinv = np.linalg.inv(P); use = max(float(cv @ Pinv @ cv) / mm ** 2 for (cv, mm) in boxes)
    sc = max(1.0, use) * (1 + 1e-6)
    return dict(P=P * sc, lam=lam * sc)


def run(dm, W):
    sol = solve(dm, W)
    if sol is None: return None
    vers = []
    for kap in (KLO, KHI):
        L.M = M0 * kap
        try:
            vers.append(L.verify(dm, W, sol["P"], sol["lam"], beta=BETA))
        finally:
            L.M = M0.copy()
    if not all(v["lmi_neg_def"] and v["P_pos_def"] and v["boxes_ok"] for v in vers): return None
    return sol, float(np.linalg.slogdet(np.linalg.inv(sol["P"]))[1]), vers


if __name__ == "__main__":
    W = np.maximum(head, WF); dm = {p: D0 for p in pairs}
    cur = run(dm, W)
    if cur is None:
        print("start infeasible"); sys.exit(1)
    log = [dict(it=0, logdet=cur[1])]; print(json.dumps(log[-1]), flush=True); grow = 1.3
    for it in range(1, IT + 1):
        Pinv = np.linalg.inv(cur[0]["P"]); new = {}
        for (i, j) in pairs:
            c = L.rvec(i) - L.rvec(j); ext = float(np.sqrt(c @ Pinv @ c))
            new[(i, j)] = dm[(i, j)] * grow if ext >= 0.98 * dm[(i, j)] else max(ext * 1.02, 0.02)
        Wn = W.copy()
        for i in range(n):
            ext = float(np.sqrt(Pinv[n - 1 + i, n - 1 + i])); Wn[i] = W[i] * grow if ext >= 0.98 * W[i] else max(ext * 1.02, head[i])
        t0 = time.time(); r = run(new, Wn); acc = r is not None and r[1] > cur[1] + 1e-3
        if acc: dm, cur, W = new, r, Wn
        else: grow = 1 + (grow - 1) / 2
        log.append(dict(it=it, accepted=bool(acc), logdet=cur[1], grow=grow, seconds=round(time.time() - t0, 1))); print(json.dumps(log[-1]), flush=True)
        if grow < 1.02: break
    P = cur[0]["P"]; tag = f"robustM_b{BETA:g}_k{KLO:g}-{KHI:g}"
    OUT = os.path.join(ROOT, "results", "e16"); np.save(os.path.join(OUT, tag + "_P.npy"), P)
    # sample check with the real dynamics at random inertia scalings in the range, and CCT at both ends
    import cct as C
    rng = np.random.default_rng(2); Lc = np.linalg.cholesky(np.linalg.inv(P)); worst = -np.inf
    for b in range(20):
        kap = rng.uniform(KLO, KHI); C.M = M0 * kap
        U = rng.standard_normal((20000, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
        rad = np.where(rng.random(20000) < 0.5, 1.0, rng.random(20000) ** (1 / k)); E = (U * rad[:, None]) @ Lc.T
        X = np.zeros((20000, 2 * n)); sh = rng.uniform(-np.pi, np.pi, 20000)
        X[:, 0] = L.d0[0] + sh; X[:, 1:n] = L.d0[1:] + sh[:, None] + E[:, :n - 1]; X[:, n:] = L.om0 + E[:, n - 1:]
        Xd = C.f(X, L.F, L.G); Ed = np.concatenate([Xd[:, 1:n] - Xd[:, :1], Xd[:, n:]], 1)
        val = 2 * np.einsum("bi,ij,bj->b", E, P, Ed) + BETA * np.einsum("bi,ij,bj->b", E, P, E); worst = max(worst, float(val.max()))
    rows = []
    for kap in (KLO, 1.0, KHI):
        C.M = M0 * kap
        for kf in range(n):
            tr = C.fault_traj(kf); rows.append(dict(kappa=kap, fault_gen=kf + 1, cert_cct_s=C.cert_cct(tr, P, 1.0, L.d0)))
    C.M = M0.copy()
    out = dict(beta=BETA, kappa_range=[KLO, KHI], log=log, verified_at_vertices=cur[2], W=W.tolist(),
               sample_check_max=worst, sample_check_pass=bool(worst <= 0), cct=rows, **L.extents(P))
    json.dump(out, open(os.path.join(OUT, tag + ".json"), "w"), indent=1, default=float)
    print("FINAL", json.dumps({kk: out[kk] for kk in ("sample_check_max", "freq_extent_hz", "rel_angle_extent_rad")}))
    print("CCT", json.dumps(rows))
