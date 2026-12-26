"""E16j: one certificate that maximizes the proved clearing time over ALL ten faults at once.

For a fixed state x, V(x) = x^T P x + sum_o eta_o I_o(y_o(x)) is LINEAR in (P, eta). So "the fault-on trajectory of
fault k stays in {V <= 1} up to time alpha * CCT_sim(k)" is a set of linear constraints. We bisect the common ratio
alpha (the proved fraction of every fault's simulated CCT) subject to the decrease LMI and the containment LMIs of
popov.py, then prove the winner in interval arithmetic (popov.verify) and read the certified CCT of every fault off the
exact V on the 1 ms trajectory. E16_ETA=0 runs the same with a pure quadratic (eta = 0) to separate the two effects.
Env: E16_START, E16_B, E16_ETA (1/0).
"""
import json, os, sys, time
import numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L
import popov as PP
import cct as CC

n, k = L.n, L.k
BETA = PP.BETA; USE_ETA = os.environ.get("E16_ETA", "1") == "1"
OUT = os.path.join(ROOT, "results", "e16")


def integrals(dm, W, E):
    """(N, m) matrix of I_o(y_o) at the rows of E (closed form, same as popov.make_V)."""
    A0, B, C, a, b, kind, boxes = PP.build(dm, W); m = C.shape[0]; cols = []
    for o in range(m):
        eta = np.zeros(m); eta[o] = 1.0
        V, _ = PP.make_V(dm, W, dict(P=np.zeros((k, k)), eta=eta)); cols.append(V(E))
    return np.array(cols).T


def solve_alpha(dm, W, trajs, sims, alpha, eps=1e-5):
    A0, B, C, a, b, kind, boxes = PP.build(dm, W); m = C.shape[0]
    sv = np.concatenate([np.ones(n - 1), np.full(n, 2 * np.pi)]); S = np.diag(sv); Si = np.diag(1 / sv)
    A0s, Bs, Cs = S @ A0 @ Si, S @ B, C @ Si
    P = cp.Variable((k, k), symmetric=True)
    eta = cp.Variable(m, nonneg=True) if USE_ETA else np.zeros(m)
    lam = cp.Variable(m, nonneg=True)
    etav = eta if USE_ETA else cp.Constant(np.zeros(m))
    M11, M12, M22 = PP.lmi_blocks(A0s, Bs, Cs, a, b, P, etav, lam, BETA, lib=cp)
    Mat = cp.bmat([[M11, M12], [M12.T, M22]])
    Plow = P + 0.5 * (Cs.T @ cp.diag(cp.multiply(etav, a)) @ Cs)
    cons = [0.5 * (Mat + Mat.T) << -eps * np.eye(k + m), Plow >> 1e-9 * np.eye(k)]
    for (cv, mm) in boxes:
        cs_ = Si @ cv; cons.append(Plow - np.outer(cs_, cs_) / ((1 - 1e-5) * mm ** 2) >> 0)
    pts = []
    for E, sim in zip(trajs, sims):
        upto = min(int(round(alpha * sim / CC.DT)), len(E) - 1)
        pts.append(E[list(range(0, upto, 10)) + [upto]])
    X = np.concatenate(pts); Xs = X @ S.T
    quad = cp.sum(cp.multiply(Xs @ P, Xs), axis=1)
    Vx = quad + (integrals(dm, W, X) @ eta if USE_ETA else 0)
    cons.append(Vx <= 1 - 1e-4)
    prob = cp.Problem(cp.Minimize(cp.trace(P)), cons)
    try:
        prob.solve(solver="CLARABEL", max_iter=400)
    except Exception:
        return None
    if P.value is None or prob.status not in ("optimal", "optimal_inaccurate"): return None
    return dict(P=S @ (0.5 * (P.value + P.value.T)) @ S, eta=(np.maximum(eta.value, 0) if USE_ETA else np.zeros(m)),
                lam=np.maximum(lam.value, 0))


if __name__ == "__main__":
    dm, W, _ = PP.load_start()
    sims = [r["sim_cct_s"] for r in json.load(open(os.path.join(OUT, "cct.json")))["rows"]]
    trajs = [CC.err(CC.fault_traj(kf, T=1.0), L.d0) for kf in range(n)]
    lo, hi = float(os.environ.get("E16_ALO", "0.3")), 1.0; best = None; log = []
    while hi - lo > 0.02:
        mid = (lo + hi) / 2; t0 = time.time(); sol = solve_alpha(dm, W, trajs, sims, mid)
        ok = False
        if sol is not None:
            ver = PP.verify(dm, W, sol); ok = bool(ver["lmi_neg_def"] and ver["P_low_pos_def"] and ver["boxes_ok"])
        log.append(dict(alpha=mid, feasible=sol is not None, proved=ok, seconds=round(time.time() - t0, 1))); print(json.dumps(log[-1]), flush=True)
        if ok: lo, best = mid, sol
        else: hi = mid
    tag = f"popovcct_b{BETA:g}_eta{int(USE_ETA)}"
    res = dict(start=PP.START, beta=BETA, use_eta=USE_ETA, log=log, alpha_proved=lo if best else None)
    if best:
        V, _ = PP.make_V(dm, W, best); rows = []
        for kf in range(n):
            Vt = V(trajs[kf]); out = np.nonzero(Vt > 1)[0]
            rows.append(dict(fault_gen=kf + 1, sim_cct_s=sims[kf], cert_cct_s=float((out[0] - 1) * CC.DT) if len(out) else 1.0))
        res["cct"] = rows; res["verified"] = PP.verify(dm, W, best)
        try:
            res["eval"] = PP.evaluate(dm, W, best)
        except Exception as ex:
            res["eval"] = "error " + repr(ex)[:200]
        np.savez(os.path.join(OUT, tag + ".npz"), **best)
    json.dump(res, open(os.path.join(OUT, tag + ".json"), "w"), indent=1, default=float)
    print("RESULT", json.dumps({kk: res[kk] for kk in res if kk != "log"}, default=float))
