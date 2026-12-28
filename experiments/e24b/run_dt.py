"""E24b step-refinement check of the E20/E24 headline numbers (all computed at ANDES step 1/120 s).
Same system, co-simulation, bisection, cap and criterion as experiments/e24/run_e24.py (job "droop" = full_nogov_xd2,
via the verbatim copy experiments/e24b/cosim.py); only the step changes, through E20_DT (read by e20/sim.py at import,
so it also sets the zero-order hold of K e to one step).
env: E24B_DTJOB wa | zero;  E20_DT step;  E24B_BUSES;  E24B_PROCS.
  wa  : K = results/e22/wa_k60_d0.5_w4_K.npy, fixed run at its cert_cct_s (results/e22/cct_wa_k60_d0.5_w4.json) = safety
  zero: K = 0 (droop), no fixed run
Writes results/e24b/dt_{JOB}_dt{1/E20_DT}.jsonl.
"""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
JOB = os.environ.get("E24B_DTJOB", "wa")
WA = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e22", "cct_wa_k60_d0.5_w4.json")))["rows"]}


def one(bus):
    import cosim as C
    t0 = time.time()
    kname = "wa" if JOB == "wa" else "zero"
    rec = dict(job=JOB, kind=C.KIND, bus=bus, dt=C.sim.DT, fixed={})
    if kname == "wa":
        tc = float(WA[bus]["cert_cct_s"])
        rec["fixed"]["wa_cert_cct"] = dict(tcl=tc, **C.trial(bus, tc, kname))
    known = [(v["tcl"], v["stable"]) for v in rec["fixed"].values()]
    cct, capped, log = C.bisect_cct(bus, kname, hi=1.0, tol=2e-3, known=known)
    rec.update(andes_cct_s=cct, andes_capped=capped, bisect_log=log, wall_s=round(time.time() - t0, 1))
    return rec


if __name__ == "__main__":
    import cosim as C
    buses = [int(b) for b in os.environ.get("E24B_BUSES", "38,29,33,31,16,19,25").split(",")]
    out = os.path.join(ROOT, "results", "e24b"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"dt_{JOB}_dt{int(round(1 / C.sim.DT))}.jsonl")
    t0 = time.time()
    with Pool(int(os.environ.get("E24B_PROCS", str(os.cpu_count() or 1)))) as pool:
        for rec in pool.imap_unordered(one, buses):
            with open(fn, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print("REC " + json.dumps(rec), flush=True)
    print(f"DONE dt {JOB} {C.sim.DT} {len(buses)} buses in {time.time() - t0:.0f} s", flush=True)
