"""E31 ANDES checks for shipped machine data and slower TGOV1N lags.

The wide-area term is applied through the same TGOV1N service input as E24:
the co-simulation updates paux0 from K e at the start of each ANDES step.
All checks use fixed clearing times from the existing classical certificates.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e20"))
import sim

BUSES = [int(v) for v in os.environ.get("E31_BUSES", "16,19,25,29,31,33,38").split(",")]
KFILE = os.path.join(ROOT, "results", "e22", "wa_k60_d0.5_w4_K.npy")
K60 = np.load(KFILE)
WA = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e22", "cct_wa_k60_d0.5_w4.json")))["rows"]}
DROOP = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
PROCS = int(os.environ.get("E31_PROCS", "4"))


def make(bus, tcl, controller, tau, kind):
    """Build the E20 ANDES model and add the E24 co-simulated wide-area term."""
    droop = sim.droop_spec(kind, tau)
    ss = sim.make(kind, bus, tcl, droop)
    if controller == "droop":
        return ss, None
    gov = list(ss.TGOV1N.idx.v)
    positions = np.array([gov.index(f"DROOP_{i + 1}") for i in range(10)])
    ss._e31_wa = dict(K=K60, positions=positions, rel0=None, updates=0, max_abs_Ke=0.0)

    def perturb(_t, system):
        state = system._e31_wa
        g = sim.syn_model(system)
        x = system.dae.x
        delta = np.asarray(x[g.delta.a], float)
        omega = np.asarray(x[g.omega.a], float)
        if state["rel0"] is None:
            state["rel0"] = delta[1:] - delta[0]
        e = np.concatenate([(delta[1:] - delta[0]) - state["rel0"], 60.0 * (omega - 1.0)])
        ke = state["K"] @ e
        system.TGOV1N.paux0.v[state["positions"]] = -ke
        state["updates"] += 1
        state["max_abs_Ke"] = max(state["max_abs_Ke"], float(np.abs(ke).max()))

    ss.TDS.callpert = perturb
    return ss, ss._e31_wa


def trial(job):
    controller, tau, dt, kind, bus, tcl = job
    t0 = time.time()
    ss, state = make(bus, tcl, controller, tau, kind)
    result = sim.run(ss, dt=dt)
    verdict = sim.judge(result)
    rec = dict(
        bus=bus,
        controller=controller,
        K_source=(KFILE if controller == "K60" else "none"),
        machine_data=("shipped" if kind == "full_nogov" else "xd2_0.75_xd1"),
        model="TGOV1N",
        governor_tau_s=tau,
        dt_s=dt,
        fixed_clearing_time_s=tcl,
        stable_at_fixed_cct=bool(verdict.get("stable", False)),
        verdict=verdict,
        wall_seconds=round(time.time() - t0, 1),
    )
    if state is not None:
        rec.update(wide_area_updates=state["updates"], max_abs_Ke_pu=state["max_abs_Ke"])
    return rec


def jobs_for_xd2():
    dts = [float(v) for v in os.environ.get("E31_DTS", "0.004166666666666667,0.0020833333333333333").split(",")]
    return [("K60", 0.005, dt, "full_nogov", bus, WA[bus]["cert_cct_s"]) for dt in dts for bus in BUSES]


def jobs_for_governor():
    taus = [float(v) for v in os.environ.get("E31_TAUS", "0.1,0.2").split(",")]
    dt = float(os.environ.get("E31_GOV_DT", str(1 / 120)))
    jobs = []
    for tau in taus:
        for controller in ("droop", "K60"):
            for bus in BUSES:
                tcl = WA[bus]["cert_cct_s"] if controller == "K60" else DROOP[bus]["cert_sector_adaptive_b0.1"]
                jobs.append((controller, tau, dt, "full_nogov_xd2", bus, tcl))
    return jobs


def run(kind):
    jobs = jobs_for_xd2() if kind == "xd2" else jobs_for_governor()
    t0 = time.time()
    with Pool(PROCS) as pool:
        rows = pool.map(trial, jobs)
    out = dict(
        experiment=("E31 K60 shipped machine data" if kind == "xd2" else "E31 governor lag sensitivity"),
        controller=("K60" if kind == "xd2" else "droop and K60"),
        buses=BUSES,
        source=("results/e22/cct_wa_k60_d0.5_w4.json and results/e16/cct_bus.json"),
        rows=rows,
        wall_seconds=round(time.time() - t0, 1),
    )
    fn = os.path.join(ROOT, "results", "e31", "xd2_wa_k60.json" if kind == "xd2" else "gov_tau.json")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(out, open(fn, "w"), indent=1)
    print(json.dumps({"file": fn, "n": len(rows), "stable": sum(r["stable_at_fixed_cct"] for r in rows), "wall_seconds": out["wall_seconds"]}))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "xd2")
