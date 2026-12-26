"""E16h: certify the full ten-machine NE39 system under the LEARNED neural frequency controller (Algorithm 2 of the
Lyapunov-regularized RL paper: decentralized monotone stacked-ReLU policy u_i(omega_i), trained, saturated), not droop.

Each u_i is a piecewise-linear function of omega_i (sums of ReLUs, then saturation). On any interval |w| <= W the ratio
(u_i(om0 + w) - u_i(om0)) / w of a piecewise-linear function is monotone on every linear piece (s + c/w), so its exact
minimum and maximum are attained at the breakpoints, the saturation crossings, or the interval ends. That gives exact
sector bounds, so the policy enters the same certificate as the droop did. Everything else (couplings, adaptive boxes,
interval-arithmetic proof, real-dynamics sample check, CCT) is unchanged and reused from lure_q.py / cct.py.
Env: E16_B (beta), E16_D0, E16_W, E16_IT.
"""
import json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "src"))
import lure_q as L
from scipy.optimize import fsolve

n = L.n
CKPT = os.environ.get("E16_CKPT", "rnn_lyap_fixed_seed0.pt")
sd = torch.load(os.path.join(ROOT, "results", CKPT), map_location="cpu", weights_only=False)
sq = lambda t: (t.double() ** 2).numpy()
wr, br = sd["w_recover"].double().numpy(), sd["b_recover"].double().numpy()
W_PLUS = sq(sd["w_plus0"]) @ wr; B_PLUS = (-sq(sd["b_plus0"])) @ br
W_MINUS = (-sq(sd["w_minus0"])) @ wr; B_MINUS = (-sq(sd["b_minus0"])) @ br
UMAX = sd["max_action"].double().numpy().reshape(-1)


def u_raw(i, om):
    om = np.asarray(om, float)
    o = om[..., None]
    return (np.maximum(o + B_PLUS[i], 0) * W_PLUS[i]).sum(-1) + (np.maximum(-o + B_MINUS[i], 0) * W_MINUS[i]).sum(-1)


def u(i, om):
    return np.clip(u_raw(i, om), -UMAX[i], UMAX[i])


def u_all(OM):
    return np.stack([u(i, OM[:, i]) for i in range(n)], 1)


def breakpoints(i, lo, hi):
    b = np.concatenate([-B_PLUS[i], B_MINUS[i]])
    b = b[(b > lo) & (b < hi)]
    pts = np.unique(np.concatenate([[lo, hi], b]))
    # saturation crossings: on each linear piece of u_raw, solve u_raw = +-UMAX
    extra = []
    for a, c in zip(pts[:-1], pts[1:]):
        ua, uc = u_raw(i, a), u_raw(i, c)
        for lev in (UMAX[i], -UMAX[i]):
            if (ua - lev) * (uc - lev) < 0:
                extra.append(a + (lev - ua) * (c - a) / (uc - ua))
    return np.unique(np.concatenate([pts, extra]))


def ctrl_sector(i, W, om0):
    """Exact [min, max] of (u(om0+w) - u(om0)) / w on 0 < |w| <= W (with a 1e-12 relative widening)."""
    pts = breakpoints(i, om0 - W, om0 + W) - om0
    pts = pts[np.abs(pts) > 1e-14]
    # one-sided slopes at w -> 0 (limit of the ratio)
    eps = 1e-9
    r = list((u(i, om0 + pts) - u(i, om0)) / pts)
    r += [(u(i, om0 + eps) - u(i, om0)) / eps, (u(i, om0 - eps) - u(i, om0)) / (-eps)]
    lo, hi = min(r), max(r)
    return float(lo - 1e-12 * abs(lo) - 1e-15), float(hi + 1e-12 * abs(hi) + 1e-15)


# ---- equilibrium under the learned controller, then patch lure_q to use it
def equilibrium():
    x0 = np.load(os.path.join(ROOT, "results", "equilibrium_seed0.npy")).reshape(-1).astype(float); d1 = x0[0]

    def res(z):
        d = np.concatenate([[d1], z[:n - 1]]); om = z[n - 1]
        dij = d[:, None] - d[None, :]
        Pe = (L.F * np.sin(dij)).sum(1) + (L.G * (np.cos(dij) - np.eye(n))).sum(1)
        return L.Pm - np.array([u(i, om) for i in range(n)]) - Pe
    z = fsolve(res, np.concatenate([x0[1:n], [0.0]]), xtol=1e-15); z = fsolve(res, z, xtol=1e-15)
    return np.concatenate([[d1], z[:n - 1]]), float(z[n - 1]), float(np.abs(res(z)).max())


d0, om0, EQRES = equilibrium()
L.d0, L.om0 = d0, om0
L.droop_sector = lambda i, W: ctrl_sector(i, W, om0)
# linear headroom of each policy (where u leaves its first linear piece is irrelevant; the sector handles it)


def f(X, Fm, Gm):
    d, w = X[:, :n], X[:, n:]
    dij = d[:, :, None] - d[:, None, :]
    Pe = (Fm * np.sin(dij)).sum(-1) + (Gm * (np.cos(dij) - np.eye(n))).sum(-1)
    return np.concatenate([2 * np.pi * w, (L.Pm - u_all(w) - Pe) / L.M], 1)


if __name__ == "__main__":
    BETA = float(os.environ.get("E16_B", "1.0")); D0 = float(os.environ.get("E16_D0", "0.5"))
    WF = float(os.environ.get("E16_W", "0.1")); IT = int(os.environ.get("E16_IT", "20"))
    print("equilibrium residual", EQRES, "om0", om0, flush=True)
    print("policy slope at 0 per gen", [round(ctrl_sector(i, 1e-6, om0)[1], 2) for i in range(n)], "droop", np.round(L.coff, 2).tolist(), flush=True)
    pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})
    W = np.full(n, WF)

    def run(dm, W):
        rec, sol = L.solve(dm, W, beta=BETA)
        if sol is None: return None
        ver = L.verify(dm, W, sol["P"], sol["lam"], beta=BETA)
        if not (ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]): return None
        return sol, float(np.linalg.slogdet(np.linalg.inv(sol["P"]))[1]), ver

    dm = {p: D0 for p in pairs}; cur = run(dm, W)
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
            ext = float(np.sqrt(Pinv[n - 1 + i, n - 1 + i]))
            Wn[i] = W[i] * grow if ext >= 0.98 * W[i] else max(ext * 1.02, 0.01)
        t0 = time.time(); r = run(new, Wn)
        acc = r is not None and r[1] > cur[1] + 1e-3
        if acc: dm, cur, W = new, r, Wn
        else: grow = 1 + (grow - 1) / 2
        log.append(dict(it=it, accepted=bool(acc), logdet=cur[1], grow=grow, seconds=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
        if grow < 1.02: break
    P = cur[0]["P"]; tag = f"nnctrl_{CKPT.replace('.pt', '')}_b{BETA:g}"
    OUT = os.path.join(ROOT, "results", "e16")
    np.save(os.path.join(OUT, f"{tag}_P.npy"), P)

    # independent check with the real learned controller dynamics
    rng = np.random.default_rng(1); k = L.k; Lc = np.linalg.cholesky(np.linalg.inv(P)); worst = -np.inf
    for b in range(20):
        U = rng.standard_normal((20000, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
        rad = np.where(rng.random(20000) < 0.5, 1.0, rng.random(20000) ** (1 / k)); E = (U * rad[:, None]) @ Lc.T
        X = np.zeros((20000, 2 * n)); sh = rng.uniform(-np.pi, np.pi, 20000)
        X[:, 0] = d0[0] + sh; X[:, 1:n] = d0[1:] + sh[:, None] + E[:, :n - 1]; X[:, n:] = om0 + E[:, n - 1:]
        Xd = f(X, L.F, L.G); Ed = np.concatenate([Xd[:, 1:n] - Xd[:, :1], Xd[:, n:]], 1)
        val = 2 * np.einsum("bi,ij,bj->b", E, P, Ed) + BETA * np.einsum("bi,ij,bj->b", E, P, E)
        worst = max(worst, float(val.max()))
    # CCT under the learned controller, same fault model as cct.py
    DT = 1e-3
    def rk4(X, Fm, Gm):
        a = f(X, Fm, Gm); b_ = f(X + DT / 2 * a, Fm, Gm); c = f(X + DT / 2 * b_, Fm, Gm); e = f(X + DT * c, Fm, Gm)
        return X + DT / 6 * (a + 2 * b_ + 2 * c + e)
    def err(X): return np.concatenate([(X[:, 1:n] - X[:, :1]) - (d0[1:] - d0[0]), X[:, n:] - om0], 1)
    rows = []
    for kf in range(n):
        Fm, Gm = L.F.copy(), L.G.copy(); Fm[kf, :] = Fm[:, kf] = 0; Gm[kf, :] = Gm[:, kf] = 0
        X = np.concatenate([d0, np.full(n, om0)])[None]; tr = [X[0].copy()]
        for _ in range(1500): X = rk4(X, Fm, Gm); tr.append(X[0].copy())
        tr = np.array(tr); Et = err(tr); V = np.einsum("ti,ij,tj->t", Et, P, Et)
        out = np.nonzero(V > 1)[0]; cert = float((out[0] - 1) * DT) if len(out) else 1.5
        idx = np.arange(0, len(tr), 10); Xs = tr[idx].copy()
        for _ in range(20000):
            Xs = rk4(Xs, L.F, L.G)
        e = err(Xs); ok = (np.abs(e) < 1e-3).all(1)
        sim = float(idx[np.argmax(~ok)] * DT - 0.01) if (~ok).any() else 1.5
        rows.append(dict(fault_gen=kf + 1, cert_cct_s=cert, sim_cct_s_10ms_grid=sim)); print(json.dumps(rows[-1]), flush=True)
    out = dict(controller="learned stacked-ReLU policy, results/" + CKPT, beta=BETA, equilibrium_residual=EQRES,
               log=log, verified=cur[2], W=W.tolist(), sample_check_max=worst, sample_check_pass=bool(worst <= 0),
               cct=rows, **L.extents(P))
    json.dump(out, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, default=float)
    print("FINAL", json.dumps({kk: out[kk] for kk in ("sample_check_max", "freq_extent_hz", "rel_angle_extent_rad")}))
