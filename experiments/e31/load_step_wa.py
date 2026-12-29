"""E31 load-step simulation with the certified K60 wide-area gain.

The controller is the same classical-model controller used by E22:
u = sat(c w + K e), where e is relative angle error and frequency error
from the pre-step operating point. This experiment simulates the 16 buses
and the complete load-step ladder used by E16. It does not claim a proof.
The E16 certificate construction assumes a droop-only post-step system, so
the shifted-equilibrium K60 cases are recorded as unproved unless a separate
interval certificate is supplied.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))

import lure_q as L

KFILE = os.path.join(ROOT, "results", "e22", "wa_k60_d0.5_w4_K.npy")
K = np.load(KFILE)
BUSES = [int(v) for v in os.environ.get(
    "E31_BUSES", "3,4,7,8,15,16,18,20,21,23,24,25,26,27,28,29"
).split(",")]
STEPS = [float(v) for v in os.environ.get("E31_STEPS", "300,600,1000,1500,2000,3000").split(",")]
PROCS = int(os.environ.get("E31_PROCS", "4"))
DT = 1e-3
T_SIM = float(os.environ.get("E31_TSIM", "20"))


def error(X):
    """Return the E22 state error for a batch of classical states."""
    return np.concatenate([
        (X[:, 1:L.n] - X[:, :1]) - (L.d0[1:] - L.d0[0]),
        X[:, L.n:] - L.om0,
    ], 1)


def post_step(bus, step_mw):
    """Rebuild the post-step network and solve its K60 equilibrium."""
    import contingency as CT
    import ne39

    reducer = ne39.Reducer()
    base = reducer.case["baseMVA"]
    idx = reducer.pf["bus_index"][int(bus)]
    reducer.yload = reducer.yload.copy()
    reducer.yload[idx] += (step_mw / base) / reducer.pf["Vm"][idx] ** 2
    p = reducer.params()
    initial = CT.equilibrium(p["F"], p["G"], p["Pm"])
    if initial is None:
        return p, None

    from scipy.optimize import fsolve

    n = L.n
    def residual(z):
        d = np.concatenate([[L.d0[0]], z[:n - 1]])
        om = float(z[n - 1])
        dij = d[:, None] - d[None, :]
        pe = (p["F"] * np.sin(dij)).sum(1) + (p["G"] * (np.cos(dij) - np.eye(n))).sum(1)
        state = np.concatenate([d[None, :], np.full((1, n), om)], axis=1)
        u = np.clip(L.coff * om + error(state)[0] @ K.T, -L.umax, L.umax)
        return p["Pm"] - u - pe

    z0 = np.concatenate([initial["delta"][1:], [initial["om0"]]])
    z = fsolve(residual, z0, xtol=1e-12)
    res = residual(z)
    eq = dict(
        delta=np.concatenate([[L.d0[0]], z[:n - 1]]),
        om0=float(z[n - 1]),
        residual=float(np.abs(res).max()),
        converged=bool(np.abs(res).max() < 1e-9),
    )
    return p, eq


def simulate(p, eq):
    """Simulate the pre-step state in the post-step system for T_SIM seconds."""
    n = L.n

    def field(X):
        d, w = X[:, :n], X[:, n:]
        dij = d[:, :, None] - d[:, None, :]
        pe = (p["F"] * np.sin(dij)).sum(-1) + (p["G"] * (np.cos(dij) - np.eye(n))).sum(-1)
        e = error(X)
        u = np.clip(L.coff * w + e @ K.T, -L.umax, L.umax)
        return np.concatenate([2 * np.pi * w, (p["Pm"] - u - pe) / L.M], 1)

    X = np.concatenate([L.d0, np.full(n, L.om0)])[None]
    for _ in range(int(round(T_SIM / DT))):
        a = field(X)
        b = field(X + DT / 2 * a)
        c = field(X + DT / 2 * b)
        d = field(X + DT * c)
        X = X + DT / 6 * (a + 2 * b + 2 * c + d)
        if not np.isfinite(X).all():
            return dict(sim_survives=False, sim_reason="non-finite state", sim_final_error=None)
    target = np.concatenate([eq["delta"], np.full(n, eq["om0"])])[None]
    final_err = float(np.abs(X - target).max())
    return dict(sim_survives=bool(final_err < 1e-3), sim_reason=None, sim_final_error=final_err)


def one_bus(bus):
    rows = []
    for step in STEPS:
        t0 = time.time()
        p, eq = post_step(bus, step)
        rec = dict(bus=bus, step_mw=step, controller="K60", certificate=None)
        if eq is None or not eq["converged"]:
            rec.update(status="no post-step equilibrium", sim_survives=False, seconds=round(time.time() - t0, 1))
            rows.append(rec)
            continue
        rec["post_om0_hz"] = eq["om0"]
        rec["post_equilibrium_residual"] = eq["residual"]
        rec.update(simulate(p, eq))
        rec.update(
            proved=False,
            status="not certified: no interval certificate for the shifted K60 post-step equilibrium",
            seconds=round(time.time() - t0, 1),
        )
        rows.append(rec)
    return dict(bus=bus, max_proved_step_mw=0.0, ladder=rows)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(PROCS) as pool:
        out_rows = pool.map(one_bus, BUSES)
    path = os.path.join(ROOT, "results", "e31")
    os.makedirs(path, exist_ok=True)
    out = dict(
        experiment="E31 K60 data-center load step",
        controller="u = sat(c w + K e)",
        K_source="results/e22/wa_k60_d0.5_w4_K.npy",
        buses=BUSES,
        steps_mw=STEPS,
        dt=DT,
        simulation_seconds=T_SIM,
        certificate_attempted=False,
        certificate_status="No applicable interval certificate was run for the shifted K60 post-step system.",
        rows=out_rows,
        proved_count_by_step={str(s): sum(any(r.get("step_mw") == s and r.get("proved") for r in x["ladder"]) for x in out_rows) for s in STEPS},
        simulated_survival_by_step={str(s): sum(any(r.get("step_mw") == s and r.get("sim_survives") for r in x["ladder"]) for x in out_rows) for s in STEPS},
        wall_seconds=round(time.time() - t0, 1),
    )
    fn = os.path.join(path, "load_step_wa_k60.json")
    json.dump(out, open(fn, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("proved_count_by_step", "simulated_survival_by_step", "wall_seconds")}))
