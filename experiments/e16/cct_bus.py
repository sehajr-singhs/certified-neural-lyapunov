"""E16k: certified vs simulated critical clearing time for a bolted three-phase fault at EVERY one of the 39 buses of
NE39, using the network rebuilt from public data (experiments/e18, matches the upstream reduction to 1e-13).

Fault-on system: the faulted bus grounded in the network before Kron reduction, with its own (F, G, Pm) (Pm changes
because the self term |E_i|^2 G_ii is folded into it). Cleared with no topology change, so the post-fault system is the
certified pre-fault system and every proved invariant set applies directly.
  simulated CCT: bisection on clearing time (10 ms grid then 1 ms), RK4 1 ms, 20 s horizon, errors < 1e-3
  certified CCT: first exit of the fault-on trajectory from the proved set, for every certificate listed in CERTS
Runs the 39 faults in parallel (multiprocessing).
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))

DT = 1e-3; T_FAULT = 1.0
KAPPA = float(os.environ.get("E16_KAPPA", "1.0"))   # inertia scale applied to every machine (fault-on and post-fault)


def load():
    import lure_q as L
    import contingency as CT
    return L, CT


def f(X, M, Pm, F, G, coff, umax, n):
    d, w = X[:, :n], X[:, n:]
    dij = d[:, :, None] - d[:, None, :]
    Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
    return np.concatenate([2 * np.pi * w, (Pm - np.clip(coff * w, -umax, umax) - Pe) / M], 1)


def rk4(X, *a):
    k1 = f(X, *a); k2 = f(X + DT / 2 * k1, *a); k3 = f(X + DT / 2 * k2, *a); k4 = f(X + DT * k3, *a)
    return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def one_bus(bus):
    L, CT = load(); n = L.n
    c = CT.build({"kind": "bus_fault", "bus": bus})
    fo = c["fault_on"]; Mk = L.M * KAPPA; pre = (Mk, L.Pm, L.F, L.G, L.coff, L.umax, n)
    fon = (Mk, fo["Pm"], fo["F"], fo["G"], L.coff, L.umax, n)
    X = np.concatenate([L.d0, np.full(n, L.om0)])[None]; tr = [X[0].copy()]
    for _ in range(int(T_FAULT / DT)):
        X = rk4(X, *fon); tr.append(X[0].copy())
    tr = np.array(tr)

    def stable(X0):
        X = X0.copy()
        for _ in range(20000):
            X = rk4(X, *pre)
            if not np.isfinite(X).all(): break
        e = np.concatenate([(X[:, 1:n] - X[:, :1]) - (L.d0[1:] - L.d0[0]), X[:, n:] - L.om0], 1)
        return np.nan_to_num(np.abs(e), nan=9).max(1) < 1e-3

    idx = np.arange(0, len(tr), 10); ok = stable(tr[idx])
    if ok.all():
        sim, capped = T_FAULT, True
    else:
        fb = int(np.argmax(~ok))
        if fb == 0: sim, capped = 0.0, False
        else:
            fine = np.arange(idx[fb - 1], idx[fb] + 1); okf = stable(tr[fine])
            sim, capped = float((fine[okf].max() if okf.any() else idx[fb - 1]) * DT), False
    E = np.concatenate([(tr[:, 1:n] - tr[:, :1]) - (L.d0[1:] - L.d0[0]), tr[:, n:] - L.om0], 1)
    return dict(bus=bus, sim_cct_s=sim, sim_capped=capped), E


def cert_times(E, V):
    out = np.nonzero(V(E) > 1)[0]
    return float((out[0] - 1) * DT) if len(out) else T_FAULT


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("E16_PROCS", str(max(1, (os.cpu_count() or 2) - 1))))) as pool:
        res = pool.map(one_bus, range(1, 40))
    L, CT = load()
    import popov as PP
    R = os.path.join(ROOT, "results")
    q13 = json.load(open(os.path.join(R, "e13", "quad_cert_full.json")))["final"]["rho"]
    P13 = np.load(os.path.join(R, "e13", "quad_full_P.npy"))
    quad = lambda P, lev=1.0: (lambda E: np.einsum("ti,ij,tj->t", E, P, E) / lev)
    certs = {} if KAPPA != 1.0 else {"taylor_quad": quad(P13, q13),
             "sector_uniform_b1": quad(np.load(os.path.join(R, "e16", "lure_P_beta1_v1.npy"))),
             "sector_adaptive_b1": quad(np.load(os.path.join(R, "e16", "adapt_P_b1_d0.5_w0.1_aw.npy"))),
             "sector_adaptive_b0.1": quad(np.load(os.path.join(R, "e16", "adapt_P_b0.1_d0.7_w0.6_aw.npy")))}
    for tag, start, beta in [] if KAPPA != 1.0 else (("lurepostnikov_b0.1", "adapt_b0.1_d0.7_w0.6_aw", 0.1), ("lurepostnikov_b1", "adapt_b1_d0.5_w0.1_aw", 1.0)):
        fn = os.path.join(R, "e16", f"popov_best_b{beta:g}.npz")
        if os.path.exists(fn):
            PP.START = start; dm, W, _ = PP.load_start(); z = np.load(fn)
            certs[tag] = PP.make_V(dm, W, dict(P=z["P"], eta=z["eta"]))[0]
    for extra in os.environ.get("E16_EXTRA", "").split(","):          # more quadratic certificates by file name
        if extra and os.path.exists(os.path.join(R, "e16", extra)):
            certs[extra.replace(".npy", "")] = quad(np.load(os.path.join(R, "e16", extra)))
    rows = []
    for rec, E in res:
        for name, V in certs.items():
            rec["cert_" + name] = cert_times(E, V)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    summ = {}
    for name in certs:
        r = [rw["cert_" + name] / rw["sim_cct_s"] for rw in rows if rw["sim_cct_s"] > 0]
        summ[name] = dict(min_cert_s=min(rw["cert_" + name] for rw in rows), median_ratio=float(np.median(r)), min_ratio=float(np.min(r)))
    out = dict(kappa=KAPPA, fault_model="bolted 3-phase fault at each of the 39 buses, rebuilt NE39 network (e18), no topology change",
               fault_horizon_s=T_FAULT, rows=rows, summary=summ, seconds=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(R, "e16", "cct_bus.json" if KAPPA == 1.0 and not os.environ.get("E16_EXTRA") else f"cct_bus_k{KAPPA:g}.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ, indent=1))
