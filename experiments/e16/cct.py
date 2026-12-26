"""E16c: do the certified regions matter for real faults? Certified vs simulated critical clearing times (CCT).

Fault model (stated plainly, it is the classical-model textbook one): a bolted three-phase fault at generator k's internal
bus, so E_k = 0 while the fault is on. In the Kron-reduced model every F, G term that involves k carries E_k, so the
fault-on system is the same swing model with row and column k of F and G set to zero (the droop stays on). The fault is
cleared at t_c and the post-fault network is the pre-fault one (temporary fault), so the post-fault system is exactly the
certified system.
    simulated CCT  = largest t_c whose post-fault trajectory returns to x* (bisection, 20 s horizon, RK4 1 ms)
    certified CCT  = first time the fault-on trajectory leaves the certified set {V <= level}. Clearing before it puts the
                     post-fault state inside a proved invariant set, so stability is PROVED, not simulated.
Ratio certified / simulated is the standard figure of merit of direct (Lyapunov) transient-stability methods.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L

n, M, F, G, coff, umax, Pm = L.n, L.M, L.F, L.G, L.coff, L.umax, L.Pm
d0, om0 = L.d0, L.om0
DT = 1e-3


def f(X, Fm, Gm, Pmv=None):
    Pmv = Pm if Pmv is None else Pmv
    d, w = X[:, :n], X[:, n:]
    dij = d[:, :, None] - d[:, None, :]
    Pe = (Fm * np.sin(dij)).sum(-1) + (Gm * (np.cos(dij) - np.eye(n))).sum(-1)
    u = np.clip(coff * w, -umax, umax)
    return np.concatenate([2 * np.pi * w, (Pmv - u - Pe) / M], 1)


def rk4(X, Fm, Gm, dt=DT, Pmv=None):
    a = f(X, Fm, Gm, Pmv); b = f(X + dt / 2 * a, Fm, Gm, Pmv); c = f(X + dt / 2 * b, Fm, Gm, Pmv); e = f(X + dt * c, Fm, Gm, Pmv)
    return X + dt / 6 * (a + 2 * b + 2 * c + e)


def err(X, dref):
    r = (X[:, 1:n] - X[:, :1]) - (dref[1:] - dref[0])
    return np.concatenate([r, X[:, n:] - om0], 1)


def fault_traj(kf, T=1.5):
    # E_k = 0: every coupling of machine k vanishes, and its self term |E_k|^2 G_kk, which src/data.py folds into
    # Pm_k = P_g,k - |E_k|^2 G_kk, must be added back (fixed 2026-12-26; before, the faulted machine was under-accelerated)
    Fm, Gm = F.copy(), G.copy(); Fm[kf, :] = Fm[:, kf] = 0; Gm[kf, :] = Gm[:, kf] = 0
    Pmf = Pm.copy(); Pmf[kf] += G[kf, kf]
    X = np.concatenate([d0, np.full(n, om0)])[None]
    out = [X[0].copy()]
    for _ in range(int(round(T / DT))):
        X = rk4(X, Fm, Gm, Pmv=Pmf); out.append(X[0].copy())
    return np.array(out)


def stable(X0, T=20.0):
    X = X0.copy()
    for _ in range(int(T / DT)):
        X = rk4(X, F, G)
        if not np.isfinite(X).all(): break
    e = err(X, d0)
    return (np.abs(e[:, :n - 1]).max(1) < 1e-3) & (np.abs(e[:, n - 1:]).max(1) < 1e-3)


def sim_cct(traj):
    # coarse grid 10 ms, then 1 ms refinement inside the first failing bracket
    idx = np.arange(0, len(traj), 10)
    ok = stable(traj[idx])
    if ok.all(): return float(idx[-1] * DT), True
    first_bad = int(np.argmax(~ok))
    if first_bad == 0: return 0.0, False
    lo, hi = idx[first_bad - 1], idx[first_bad]
    fine = np.arange(lo, hi + 1)
    okf = stable(traj[fine])
    last = fine[okf].max() if okf.any() else lo
    return float(last * DT), False


def cert_cct(traj, P, level, dref):
    E = err(traj, dref)
    V = np.einsum("ti,ij,tj->t", E, P, E)
    out = np.nonzero(V > level)[0]
    return float((out[0] - 1) * DT) if len(out) else float((len(traj) - 1) * DT)


if __name__ == "__main__":
    PFILE = os.environ.get("E16_P", "lure_P.npy")
    Plq = np.load(os.path.join(ROOT, "results", "e16", PFILE))
    Pq = np.load(os.path.join(ROOT, "results", "e13", "quad_full_P.npy"))
    rq = json.load(open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json")))["final"]["rho"]
    xs13 = np.load(os.path.join(ROOT, "results", "equilibrium_seed0.npy")).reshape(-1).astype(float)
    rows = []
    for kf in range(n):
        tr = fault_traj(kf)
        cs, capped = sim_cct(tr)
        c16 = cert_cct(tr, Plq, 1.0, d0)
        c13 = cert_cct(tr, Pq, rq, xs13[:n])
        rows.append(dict(fault_gen=kf + 1, sim_cct_s=cs, sim_capped_at_horizon=capped, cert_cct_e16_s=c16, cert_cct_e13_s=c13,
                         ratio_e16=(c16 / cs if cs > 0 else None), ratio_e13=(c13 / cs if cs > 0 else None)))
        print(json.dumps(rows[-1]), flush=True)
    r16 = [r["ratio_e16"] for r in rows if r["ratio_e16"] is not None]
    r13 = [r["ratio_e13"] for r in rows if r["ratio_e13"] is not None]
    summ = dict(median_ratio_e16=float(np.median(r16)), min_ratio_e16=float(np.min(r16)),
                median_ratio_e13=float(np.median(r13)), min_ratio_e13=float(np.min(r13)))
    print(json.dumps(summ))
    os.makedirs(os.path.join(ROOT, "results", "e16"), exist_ok=True)
    json.dump(dict(certificate=PFILE, fault_model="bolted fault at generator internal bus (E_k = 0), temporary, cleared to pre-fault network",
                   rows=rows, summary=summ), open(os.path.join(ROOT, "results", "e16", "cct.json" if PFILE == "lure_P.npy" else "cct_" + PFILE.replace(".npy", "") + ".json"), "w"), indent=1)
