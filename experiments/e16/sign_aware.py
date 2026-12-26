"""E16m: certificate of the full ten-machine NE39 system under the LEARNED controller, with sign-aware constraints.

Why: the retrained Algorithm 2 policy u_i(omega_i) is monotone but has (almost) zero gain on one side of nominal
frequency for 7 of 10 machines. A symmetric sector then contains u = 0 for every machine and every state, the worst case
is undamped, and no quadratic certificate with beta > 0 exists (experiments/e16/nnctrl_analysis.py). The real policy is
not like that: below nominal it uses its left branch, above nominal its right branch. We encode that EXACTLY.

Split w_i = r_i - s_i with r_i = max(w_i, 0), s_i = max(-w_i, 0) (kink at the equilibrium frequency, see below), exact
quadratic constraints:  r_i s_i = 0 (free multiplier), and r_i r_j, r_i s_j, s_i s_j >= 0 (nonnegative multipliers).
The policy is u_i = U_i^+(r_i) - U_i^-(s_i) with U^+ >= 0 a function of r only and U^- >= 0 a function of s only (true
for the stacked-ReLU structure, whose right and left branches never overlap), each in an exact sector on its box:
  a+ r^2 <= U+ r <= b+ r^2,  a- s^2 <= U- s <= b- s^2   (breakpoints of the piecewise-linear branch, as neural_ctrl.py)
Couplings: the same rigorous sectors as lure_q.py. Unknowns: P and all multipliers; the decrease condition
dV/dt + beta V <= 0 for V = e^T P e becomes one LMI over z = (e, phi, r, U+, U-) (139 entries), linear in the unknowns.
Containment of {V <= 1} in every box: P - c c^T / m^2 >= 0. Objective: majorize-minimize log det P (trace with the
previous P^-1). Proof: interval Cholesky of every matrix (mpmath.iv), as lure_q.verify.

Equilibrium: the rebuilt network (experiments/e18) balances the swing equations at the power-flow angles with zero
frequency up to 2.5e-14. We certify the model whose Pm is shifted by that rounding residual, so its equilibrium is EXACTLY
at omega = 0, where the policy's kink is; the shift is reported.
Env: E16_B (beta), E16_D0, E16_W, E16_IT, E16_CKPT.
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ.setdefault("E16_CKPT", "rnn_lyap_fixed_seed0.pt")
import lure_q as L
import neural_ctrl as N
from lure_q import iv, iv_chol_pd, to_iv

n, k = L.n, L.k
BETA = float(os.environ.get("E16_B", "0.01"))

# ---- exact equilibrium at omega = 0: angles solve Pm - Pe(delta) = u(0) = 0 for the free angles; the 10th equation's
# residual (the network's rounding residual) is absorbed into Pm
from scipy.optimize import fsolve
def _eq():
    d1 = N.d0[0]
    def res(z):
        d = np.concatenate([[d1], z]); dij = d[:, None] - d[None, :]
        Pe = (L.F * np.sin(dij)).sum(1) + (L.G * (np.cos(dij) - np.eye(n))).sum(1)
        return (L.Pm - Pe)[1:]
    z = fsolve(res, N.d0[1:], xtol=1e-15); z = fsolve(res, z, xtol=1e-15)
    d = np.concatenate([[d1], z]); dij = d[:, None] - d[None, :]
    Pe = (L.F * np.sin(dij)).sum(1) + (L.G * (np.cos(dij) - np.eye(n))).sum(1)
    return d, L.Pm - Pe
D0, RES = _eq()
PM = L.Pm - RES                      # shifted mechanical power: exact equilibrium (D0, omega = 0)
L.d0 = D0; L.om0 = 0.0; L.Pm = PM


def branch_sector(i, W, side):
    """Exact sector of the right (side=+1) or left (side=-1) branch on (0, W]: U(t)/t for t in (0, W]."""
    pts = N.breakpoints(i, -W, W)
    t = np.abs(pts[(pts * side) > 1e-14])
    t = np.concatenate([t, [W]])
    U = np.abs(N.u(i, side * t))
    r = list(U / t)
    eps = 1e-9; r.append(abs(N.u(i, side * eps)) / eps)
    lo, hi = min(r), max(r)
    return float(lo * (1 - 1e-12)), float(hi * (1 + 1e-12) + 1e-15)


def build(dm, W):
    sec = L.coupling_sectors(dm); mc = len(sec)
    # z = (e[k], phi[mc], r[n], Up[n], Um[n])
    N_ = k + mc + 3 * n
    E = np.zeros((k, N_)); E[:, :k] = np.eye(k)
    PH = np.zeros((mc, N_)); PH[:, k:k + mc] = np.eye(mc)
    Rr = np.zeros((n, N_)); Rr[:, k + mc:k + mc + n] = np.eye(n)
    UP = np.zeros((n, N_)); UP[:, k + mc + n:k + mc + 2 * n] = np.eye(n)
    UM = np.zeros((n, N_)); UM[:, k + mc + 2 * n:] = np.eye(n)
    Wsel = np.array([L.wvec(i) for i in range(n)]) @ E          # w = Wsel z
    S = Rr - Wsel                                               # s = r - w
    Cc = np.array([L.rvec(i) - L.rvec(j) for (i, j, _, _) in sec]) @ E
    a = np.array([s_[2] for s_ in sec]); b = np.array([s_[3] for s_ in sec])
    # e' = A0 e + Bc phi + Bu (Up - Um),  Bc / Bu columns -1/M_i at row w_i
    A0 = np.zeros((k, k))
    for i in range(1, n): A0[i - 1] = 2 * np.pi * (L.wvec(i) - L.wvec(0))
    Bc = np.zeros((k, mc))
    for o, (i, j, _, _) in enumerate(sec): Bc[n - 1 + i, o] = -1 / L.M[i]
    Bu = np.zeros((k, n))
    for i in range(n): Bu[n - 1 + i, i] = -1 / L.M[i]
    edot = A0 @ E + Bc @ PH + Bu @ (UP - UM)                     # k x N_
    sp = [branch_sector(i, W[i], +1) for i in range(n)]; sm = [branch_sector(i, W[i], -1) for i in range(n)]
    pairs = sorted(dm)
    boxes = [(L.rvec(i) - L.rvec(j), dm[(i, j)]) for (i, j) in pairs] + [(L.wvec(i), W[i]) for i in range(n)]
    return dict(N=N_, E=E, PH=PH, Rr=Rr, UP=UP, UM=UM, S=S, Cc=Cc, a=a, b=b, edot=edot, sp=sp, sm=sm, boxes=boxes, mc=mc)


def sym(X): return 0.5 * (X + X.T)


def quad_terms(B):
    """List of (kind, matrix Q) with z^T Q z >= 0 (kind 'ge') or == 0 (kind 'eq') on the feasible set."""
    Q = []
    for o in range(B["mc"]):     # (phi - a y)(b y - phi) >= 0
        y = B["Cc"][o]; ph = B["PH"][o]
        Q.append(("ge", sym(np.outer(ph - B["a"][o] * y, B["b"][o] * y - ph))))
    for i in range(n):
        r, s = B["Rr"][i], B["S"][i]; up, um = B["UP"][i], B["UM"][i]
        Q.append(("eq", sym(np.outer(r, s))))
        a1, b1 = B["sp"][i]; a2, b2 = B["sm"][i]
        Q.append(("ge", sym(np.outer(up - a1 * r, b1 * r - up))))
        Q.append(("ge", sym(np.outer(um - a2 * s, b2 * s - um))))
    for i in range(n):            # products of the nonnegative quantities r_i, s_i
        for j in range(i, n):
            for (x, y) in ((B["Rr"][i], B["Rr"][j]), (B["S"][i], B["S"][j]), (B["Rr"][i], B["S"][j])) + (((B["S"][i], B["Rr"][j]),) if i != j else ()):
                Q.append(("ge", sym(np.outer(x, y))))
    return Q


def solve(dm, W, Pref, eps=1e-6):
    B = build(dm, W); Qs = quad_terms(B); N_ = B["N"]
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); Si = np.diag(1 / sv)
    P = cp.Variable((k, k), symmetric=True)
    lam = cp.Variable(len(Qs)); E, ed = B["E"], B["edot"]
    Mdec = E.T @ P @ ed + ed.T @ P @ E + BETA * (E.T @ P @ E)
    Mtot = Mdec + sum(lam[t] * Qs[t][1] for t in range(len(Qs)))
    cons = [sym(Mtot) << -eps * np.eye(N_), P >> 1e-8 * np.eye(k)]
    cons += [lam[t] >= 0 for t in range(len(Qs)) if Qs[t][0] == "ge"]
    for (cv, mm) in B["boxes"]:
        cons.append(P - np.outer(cv, cv) / ((1 - 1e-5) * mm ** 2) >> 0)
    prob = cp.Problem(cp.Minimize(cp.trace(np.linalg.inv(Pref) @ P)), cons)
    t0 = time.time()
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception as ex:
        return None, dict(status="error " + str(ex)[:60])
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None, dict(status=prob.status)
    lv = lam.value.copy()
    for t in range(len(Qs)):
        if Qs[t][0] == "ge": lv[t] = max(lv[t], 0.0)
    return dict(P=sym(P.value), lam=lv), dict(status=prob.status, seconds=round(time.time() - t0, 1), nQ=len(Qs), N=N_)


def verify(dm, W, sol):
    B = build(dm, W); Qs = quad_terms(B); N_ = B["N"]
    P = sol["P"]; lam = sol["lam"]
    Pi = to_iv(P); E = B["E"]; ed = B["edot"]
    # interval matrix of Mtot = E^T P ed + ed^T P E + beta E^T P E + sum lam Q   (E, ed, Q exact floats)
    Ei, edi = to_iv(E), to_iv(ed)
    from lure_q import iv_matmul, iv_T
    PE = iv_matmul(Pi, Ei); Ped = iv_matmul(Pi, edi)
    EtPed = iv_matmul(iv_T(Ei), Ped); EtPE = iv_matmul(iv_T(Ei), PE)
    bt = iv.mpf(BETA)
    Mn = [[None] * N_ for _ in range(N_)]
    Qsum = np.zeros((N_, N_))
    for t, (kind, Q) in enumerate(Qs):
        Qsum = Qsum  # (accumulated exactly in intervals below)
    for i in range(N_):
        for j in range(i, N_):
            v = EtPed[i][j] + EtPed[j][i] + bt * EtPE[i][j]
            Mn[i][j] = v
    for t, (kind, Q) in enumerate(Qs):
        nz = np.argwhere(Q != 0); lt = iv.mpf(float(lam[t]))
        for (i, j) in nz:
            if j < i: continue
            Mn[i][j] = Mn[i][j] + lt * iv.mpf(float(Q[i, j]))
    for i in range(N_):
        for j in range(i, N_):
            Mn[i][j] = -Mn[i][j]; Mn[j][i] = Mn[i][j]
    ok_lmi, piv = iv_chol_pd(Mn)
    ok_P, _ = iv_chol_pd(Pi)
    ok_box = True
    for (cv, mm) in B["boxes"]:
        Mb = [[Pi[i][j] - iv.mpf(float(cv[i])) * iv.mpf(float(cv[j])) / iv.mpf(float(mm)) ** 2 for j in range(k)] for i in range(k)]
        okb, _ = iv_chol_pd(Mb); ok_box = ok_box and okb
    signs_ok = all(lam[t] >= 0 for t in range(len(Qs)) if Qs[t][0] == "ge")
    return dict(lmi_neg_def=ok_lmi, lmi_pivots_ok=piv, N=N_, P_pos_def=ok_P, boxes_ok=ok_box, multiplier_signs_ok=bool(signs_ok))


def f_true(X):
    d, w = X[:, :n], X[:, n:]
    dij = d[:, :, None] - d[:, None, :]
    Pe = (L.F * np.sin(dij)).sum(-1) + (L.G * (np.cos(dij) - np.eye(n))).sum(-1)
    return np.concatenate([2 * np.pi * w, (PM - N.u_all(w) - Pe) / L.M], 1)


if __name__ == "__main__":
    D0_ = float(os.environ.get("E16_D0", "0.4")); WF = float(os.environ.get("E16_W", "0.05")); IT = int(os.environ.get("E16_IT", "8"))
    print("Pm shift (rounding residual) max", float(np.abs(RES).max()), "beta", BETA, flush=True)
    pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})
    dm = {p: D0_ for p in pairs}; W = np.full(n, WF)
    Pref = np.eye(k); best = None; log = []
    for it in range(IT):
        sol, info = solve(dm, W, Pref)
        rec = dict(it=it, **info)
        if sol is not None:
            ver = verify(dm, W, sol); rec.update(ver)
            rec["ok"] = bool(ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"] and ver["multiplier_signs_ok"])
            rec["logdet_Pinv"] = float(-np.linalg.slogdet(sol["P"])[1])
            if rec["ok"] and (best is None or rec["logdet_Pinv"] > best[0]["logdet_Pinv"]): best = (rec, sol, dict(dm), W.copy())
            Pref = sol["P"]
            # adapt boxes for the next round: tighten untouched, widen touched
            Pinv = np.linalg.inv(sol["P"])
            for (i, j) in pairs:
                c = L.rvec(i) - L.rvec(j); ext = float(np.sqrt(c @ Pinv @ c))
                dm[(i, j)] = dm[(i, j)] * 1.2 if ext >= 0.98 * dm[(i, j)] else max(ext * 1.02, 0.02)
            for i in range(n):
                ext = float(np.sqrt(Pinv[n - 1 + i, n - 1 + i])); W[i] = W[i] * 1.2 if ext >= 0.98 * W[i] else max(ext * 1.02, 0.005)
        log.append(rec); print(json.dumps(rec, default=float), flush=True)
        if sol is None and best is not None: break
    OUT = os.path.join(ROOT, "results", "e16"); tag = f"signaware_b{BETA:g}"
    res = dict(beta=BETA, pm_shift_max=float(np.abs(RES).max()), log=log)
    if best:
        rec, sol, dmb, Wb = best; P = sol["P"]
        np.save(os.path.join(OUT, tag + "_P.npy"), P); res["best"] = rec; res.update(L.extents(P))
        # real-dynamics sample check with the learned policy
        rng = np.random.default_rng(3); Lc = np.linalg.cholesky(np.linalg.inv(P)); worst = -np.inf
        for _ in range(10):
            U = rng.standard_normal((20000, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
            rad = np.where(rng.random(20000) < 0.5, 1.0, rng.random(20000) ** (1 / k)); Ee = (U * rad[:, None]) @ Lc.T
            X = np.zeros((20000, 2 * n)); sh = rng.uniform(-np.pi, np.pi, 20000)
            X[:, 0] = D0[0] + sh; X[:, 1:n] = D0[1:] + sh[:, None] + Ee[:, :n - 1]; X[:, n:] = Ee[:, n - 1:]
            Xd = f_true(X); Ed = np.concatenate([Xd[:, 1:n] - Xd[:, :1], Xd[:, n:]], 1)
            val = 2 * np.einsum("bi,ij,bj->b", Ee, P, Ed) + BETA * np.einsum("bi,ij,bj->b", Ee, P, Ee); worst = max(worst, float(val.max()))
        res["sample_check_max"] = worst; res["sample_check_pass"] = bool(worst <= 0)
    json.dump(res, open(os.path.join(OUT, tag + ".json"), "w"), indent=1, default=float)
    print("RESULT", json.dumps({kk: res[kk] for kk in res if kk != "log"}, default=float))
