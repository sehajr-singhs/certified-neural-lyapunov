"""E24 runner: per bus, fixed clearing-time runs then the ANDES CCT by bisection on [0, 1 s], tolerance 2 ms
(the same bisection, cap and stability criterion as experiments/e20/run_cct.py and sim.py).

env:
  E24_JOB    wa   : full-order droop job + wide-area K (results/e22/wa_k60_d0.5_w4_K.npy);
                    fixed run at the wide-area certified CCT (results/e22/cct_wa_k60_d0.5_w4.json cert_cct_s) = safety check
             zero : same co-simulation with K = 0 (must reproduce the E20 droop job); fixed runs = the E20 fixed points
                    (results/e16/cct_bus.json), so the bisection bracket is the one E20 used
  E24_KIND   full_nogov_xd2 (default, the E20 droop job) | classical (E20 GENCLS replica, implementation check only)
  E20_ANGLIM 180 default; 1e9 = settle-only criterion (the criterion of experiments/e22/cct_wa.py, used for the
             classical implementation check)
  E24_BUSES  comma list; E24_PROCS workers; E24_TAG suffix for the output file
Writes results/e24/cct_{JOB}{TAG}.jsonl, one line per bus, appended as each bus finishes.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
JOB = os.environ.get("E24_JOB", "wa")
E16 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
WA = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e22", "cct_wa_k60_d0.5_w4.json")))["rows"]}
E16_FIXED = [("cert_sector_adaptive_b1", "cert_sector_adaptive_b1"), ("cert_sector_adaptive_b0.1", "cert_sector_adaptive_b0.1"),
             ("sim_cct_s", "classical_sim_cct")]


def one(bus):
    import cosim as C
    t0 = time.time()
    kname = "wa" if JOB == "wa" else "zero"
    rec = dict(job=JOB, kind=C.KIND, bus=bus, dt=C.sim.DT, angle_limit_deg=float(np.degrees(C.sim.ANG_LIM)),
               K=os.path.relpath(C.KFILE, ROOT).replace("\\", "/") if kname == "wa" else "zero", fixed={})
    if kname == "wa":
        pts = [("wa_cert_cct", WA[bus]["cert_cct_s"])]
    else:
        pts = [(lab, E16[bus][key]) for key, lab in E16_FIXED]
    for lab, tc in pts:
        tc = float(tc)
        if tc <= 0:
            rec["fixed"][lab] = dict(tcl=tc, note="no clearing time (0)"); continue
        rec["fixed"][lab] = dict(tcl=tc, **C.trial(bus, tc, kname))
    if os.environ.get("E24_NOBIS", "0") != "1":
        known = [(v["tcl"], v["stable"]) for v in rec["fixed"].values() if "stable" in v]
        cct, capped, log = C.bisect_cct(bus, kname, hi=1.0, tol=2e-3, known=known)
        rec.update(andes_cct_s=cct, andes_capped=capped, bisect_log=log)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    order = sorted(WA, key=lambda b: (E16[b]["sim_capped"], E16[b]["sim_cct_s"], b))   # worst classical (droop) first
    buses = [int(b) for b in os.environ["E24_BUSES"].split(",")] if os.environ.get("E24_BUSES") else order
    out = os.path.join(ROOT, "results", "e24"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"cct_{JOB}{os.environ.get('E24_TAG', '')}.jsonl")
    procs = int(os.environ.get("E24_PROCS", str(os.cpu_count() or 1)))
    t0 = time.time()
    with Pool(procs) as pool:
        for rec in pool.imap_unordered(one, buses):
            line = json.dumps(rec)
            with open(fn, "a") as fh:
                fh.write(line + "\n")
            print("REC " + line, flush=True)
    print(f"DONE {JOB} {len(buses)} buses in {time.time() - t0:.0f} s", flush=True)
