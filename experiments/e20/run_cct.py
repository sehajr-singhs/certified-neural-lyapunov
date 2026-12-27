"""E20 steps 2-4 runner: for each bus, ANDES fault runs cleared at our proved CCTs and at our classical simulated CCT, then
the ANDES CCT by bisection on [0, 1 s] (same 1 s cap as results/e16/cct_bus.json), tolerance 2 ms.

env:
  E20_JOB    full | droop | classical | shipped | full_xd2   (system variant, see JOBS)
  E20_BUSES  comma list (default: all 39, buses with classical CCT < 1 s first)
  E20_PROCS  worker processes (default cpu_count)
  E20_DT     ANDES fixed step (default 1/120 s)
  E20_NOBIS  1 = fixed clearing times only, no bisection
Writes results/e20/cct_{JOB}.jsonl (one line per bus, appended as each bus finishes) and prints the same line.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))

JOBS = {
    "full": dict(kind="full", droop_T1=None),            # MATPOWER case39 + shipped GENROU/IEEEX1/IEEEST/TGOV1N, Sn = 1000
    "droop": dict(kind="full_nogov_xd2", droop_T1=0.005), # full_xd2 with governors replaced by OUR droop (TGOV1N, lag 5 ms)
    "classical": dict(kind="classical", droop_T1=0.005),  # GENCLS replica of our classical model + OUR droop
    "shipped": dict(kind="shipped", droop_T1=None),       # ieee39_full.xlsx as shipped (own dispatch, Sn), Toggler off
    "full_xd2": dict(kind="full_xd2", droop_T1=None),     # "full" with xd2 = xq2 = 0.75 x'_d (my choice, see build.py)
    "full_xd2_06": dict(kind="full_xd2_06", droop_T1=None),  # same with xd2 = xq2 = 0.6 x'_d
}
JOB = os.environ.get("E20_JOB", "full")
CCT = json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))
ROWS = {r["bus"]: r for r in CCT["rows"]}
FIXED = [("cert_sector_adaptive_b1", "cert_sector_adaptive_b1"), ("cert_sector_adaptive_b0.1", "cert_sector_adaptive_b0.1"),
         ("sim_cct_s", "classical_sim_cct")]


def one(bus):
    import sim
    spec = JOBS[JOB]
    droop = sim.droop_spec(spec["kind"], spec["droop_T1"]) if spec["droop_T1"] else None
    t0 = time.time()
    rec = dict(job=JOB, bus=bus, dt=sim.DT, angle_limit_deg=float(np.degrees(sim.ANG_LIM)), classical_sim_cct_s=ROWS[bus]["sim_cct_s"],
               classical_sim_capped=ROWS[bus]["sim_capped"], fixed={})
    for key, lab in FIXED:
        tc = float(ROWS[bus][key])
        if tc <= 0:
            rec["fixed"][lab] = dict(tcl=tc, note="no clearing time (0)"); continue
        j = sim.trial(spec["kind"], bus, tc, droop)
        rec["fixed"][lab] = dict(tcl=tc, **j)
    if os.environ.get("E20_NOBIS", "0") != "1":
        known = [(v["tcl"], v["stable"]) for v in rec["fixed"].values() if "stable" in v]
        cct, capped, log = sim.bisect_cct(spec["kind"], bus, droop, hi=1.0, tol=2e-3, known=known)
        rec.update(andes_cct_s=cct, andes_capped=capped, bisect_log=log)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    order = sorted(ROWS, key=lambda b: (ROWS[b]["sim_capped"], ROWS[b]["sim_cct_s"], b))
    buses = [int(b) for b in os.environ["E20_BUSES"].split(",")] if os.environ.get("E20_BUSES") else order
    out_dir = os.path.join(ROOT, "results", "e20"); os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, f"cct_{JOB}{os.environ.get('E20_TAG', '')}.jsonl")
    procs = int(os.environ.get("E20_PROCS", str(os.cpu_count() or 1)))
    t0 = time.time()
    with Pool(procs) as pool:
        for rec in pool.imap_unordered(one, buses):
            line = json.dumps(rec)
            with open(fn, "a") as fh:
                fh.write(line + "\n")
            print("REC " + line, flush=True)
    print(f"DONE {JOB} {len(buses)} buses in {time.time() - t0:.0f} s", flush=True)
