"""E18 step 4: simulated critical clearing times of line-end faults cleared by tripping the line, rebuilt NE39 model.

For every N-1 branch whose post-fault equilibrium exists (contingencies.json, 35 branches) and both fault ends (70 cases):
    fault-on:   bolted fault at the end bus, all lines in, (F, G, Pm)_fault from contingency.build, start at the pre-fault
                equilibrium (delta = angle(E), omega = 0), RK4 1 ms for 1.5 s
    post-fault: branch open, (F, G, Pm)_post, RK4 1 ms for 20 s from the fault-on state at t_c
    stable(t_c): at 20 s every relative-angle error and every frequency error (Hz) vs the post-fault equilibrium < 1e-3
    CCT: 10 ms grid over [0, 1.5] s (the same coarse grid as experiments/e16/cct.py) to bracket the first failure, then
         bisection to 1 ms inside that bracket. Any stable grid point after the first unstable one is flagged.
Droop: the same saturating droop u = clip(c * omega, -umax, umax) as experiments/e16 (src/data.py constants), no D term.
Severity = shortest simulated CCT. The 10 most severe get their fault-on trajectories saved in the lure_q.py
e-coordinates around the POST-fault equilibrium: e = [r_2..r_10, w_1..w_10], r_i = (delta_i - delta_1) - (delta_i* - delta_1*),
w_i = omega_i - om0*. Outputs: results/e18/cct_lines.json, results/e18/faulton_top10.npz.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import contingency as C

n, M, COFF, UMAX = C.N, C.M, C.COFF, C.UMAX
DT = 1e-3; T_FAULT = 1.5; T_POST = 20.0; TOL = 1e-3


def f(X, Fm, Gm, Pm):
    d, w = X[:, :n], X[:, n:]
    dij = d[:, :, None] - d[:, None, :]
    Pe = (Fm * np.sin(dij)).sum(-1) + (Gm * (np.cos(dij) - np.eye(n))).sum(-1)
    u = np.clip(COFF * w, -UMAX, UMAX)
    return np.concatenate([2 * np.pi * w, (Pm - u - Pe) / M], 1)


def rk4(X, sysm, dt=DT):
    a = f(X, *sysm); b = f(X + dt / 2 * a, *sysm); c = f(X + dt / 2 * b, *sysm); e = f(X + dt * c, *sysm)
    return X + dt / 6 * (a + 2 * b + 2 * c + e)


def to_e(X, eq):
    ds = eq["delta"]
    r = (X[:, 1:n] - X[:, :1]) - (ds[1:] - ds[0])
    return np.concatenate([r, X[:, n:] - eq["om0"]], 1)


def fault_traj(b):
    sysm = (b["fault_on"]["F"], b["fault_on"]["G"], b["fault_on"]["Pm"])
    X = np.concatenate([C.D0, np.zeros(n)])[None]; out = [X[0].copy()]
    for _ in range(int(round(T_FAULT / DT))):
        X = rk4(X, sysm); out.append(X[0].copy())
    return np.array(out)


def stable(X0, b):
    pf = b["post_fault"]; sysm = (pf["F"], pf["G"], pf["Pm"]); X = X0.copy()
    for _ in range(int(round(T_POST / DT))):
        X = rk4(X, sysm)
        if not np.isfinite(X).all():
            X = np.where(np.isfinite(X), X, 1e6)
    e = to_e(X, pf)
    return (np.abs(e[:, :n - 1]).max(1) < TOL) & (np.abs(e[:, n - 1:]).max(1) < TOL)


def sim_cct(traj, b):
    idx = np.arange(0, len(traj), 10)
    ok = stable(traj[idx], b)
    nonmono = bool(ok.any() and (~ok).any() and ok[int(np.argmax(~ok)):].any())
    if ok.all():
        return dict(sim_cct_s=round(idx[-1] * DT, 3), capped_at_fault_horizon=True, non_monotone_on_grid=False, n_sims=len(idx))
    fb = int(np.argmax(~ok))
    if fb == 0:
        return dict(sim_cct_s=0.0, capped_at_fault_horizon=False, non_monotone_on_grid=nonmono, n_sims=len(idx))
    lo, hi = int(idx[fb - 1]), int(idx[fb]); ns = len(idx)       # stable at lo, unstable at hi (step indices)
    while hi - lo > 1:
        mid = (lo + hi) // 2; ns += 1
        if stable(traj[mid:mid + 1], b)[0]: lo = mid
        else: hi = mid
    return dict(sim_cct_s=round(lo * DT, 3), capped_at_fault_horizon=False, non_monotone_on_grid=nonmono, n_sims=ns)


def run_one(cont):
    t0 = time.time()
    b = C.build(cont)
    tr = fault_traj(b)
    rec = dict(branch=cont["branch"], from_bus=int(C.BR[cont["branch"], 0]), to_bus=int(C.BR[cont["branch"], 1]),
               end=cont["end"], fault_bus=b["fault_bus"])
    rec.update(sim_cct(tr, b)); rec["seconds"] = round(time.time() - t0, 1)
    return rec, tr


if __name__ == "__main__":
    cj = json.load(open(os.path.join(ROOT, "results", "e18", "contingencies.json")))
    ok_br = [l["branch"] for l in cj["line_trips"] if l["status"] == "ok"]
    conts = [dict(kind="line_trip", branch=k, end=e) for k in ok_br for e in ("from", "to")]
    print(len(conts), "contingencies", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("E18_PROCS", "7"))) as pool:
        res = pool.map(run_one, conts, chunksize=1)
    rows = [r for r, _ in res]
    for r in rows: print(json.dumps(r), flush=True)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["sim_cct_s"])
    top = order[:10]
    E, T, meta = [], [], []
    P = dict()
    for rank, i in enumerate(top):
        b = C.build(conts[i]); tr = res[i][1]; pf = b["post_fault"]
        E.append(to_e(tr, pf)); T.append(tr)
        for key in ("F", "G", "Pm"):
            P[f"post_{key}_{rank}"] = pf[key]; P[f"fault_{key}_{rank}"] = b["fault_on"][key]
        P[f"post_delta_{rank}"] = pf["delta"]; P[f"post_om0_{rank}"] = np.array(pf["om0"])
        meta.append(dict(rank=rank + 1, **rows[i], cct_step_index=int(round(rows[i]["sim_cct_s"] / DT)),
                         post_om0_hz=pf["om0"], post_max_real_eig=pf["max_real_eig"],
                         e_at_cct_max_abs_angle_rad=float(np.abs(E[-1][int(round(rows[i]["sim_cct_s"] / DT)), :n - 1]).max()),
                         e_at_cct_max_abs_freq_hz=float(np.abs(E[-1][int(round(rows[i]["sim_cct_s"] / DT)), n - 1:]).max())))
    np.savez_compressed(os.path.join(ROOT, "results", "e18", "faulton_top10.npz"),
                        t=np.arange(E[0].shape[0]) * DT, e=np.array(E), state=np.array(T), M=M,
                        cct_s=np.array([m["sim_cct_s"] for m in meta]),
                        labels=np.array([f"fault at bus {m['fault_bus']}, trip {m['from_bus']}-{m['to_bus']}" for m in meta]), **P)
    out = dict(method=__doc__.strip().splitlines()[0], dt=DT, fault_horizon_s=T_FAULT, post_horizon_s=T_POST, tol=TOL,
               n_contingencies=len(rows), wall_seconds=round(time.time() - t0, 1),
               any_non_monotone=any(r["non_monotone_on_grid"] for r in rows),
               n_capped=sum(r["capped_at_fault_horizon"] for r in rows),
               top10=meta, all=sorted(rows, key=lambda r: r["sim_cct_s"]),
               npz_layout="e[k] is (1501, 19) in lure_q e-coordinates around post-fault equilibrium k; state[k] is (1501, 20) "
                          "raw [delta, omega_Hz]; post_*/fault_*_{k} are the matrices; t in s; rank k = 0..9")
    json.dump(out, open(os.path.join(ROOT, "results", "e18", "cct_lines.json"), "w"), indent=1)
    for m in meta: print(m["rank"], m["fault_bus"], m["from_bus"], m["to_bus"], m["sim_cct_s"])
