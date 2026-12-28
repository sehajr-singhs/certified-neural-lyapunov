"""E24b task 2 runner: per bus, a fixed run cleared at the design's certified CCT (the safety check), then the ANDES CCT
by bisection on [0, 1 s], 2 ms (same bisection, cap and criterion as E20/E24), wide-area term through the 50 Hz PMU
with latency tau (experiments/e24b/cosim_pmu.py).

env:
  E24B_K       K file (repo-relative), or "zero"
  E24B_TAU_MS  PMU latency in ms
  E24B_CERT    json with per-bus cert times: results/e22/cct_*.json (rows[].cert_cct_s) or
               "results/e24b/cert_exit.json:<design>" (rows[].cert_exit_s)
  E24B_NAME    design label for the output; E24B_BUSES comma list (default all 39, worst classical first);
  E24B_PROCS   workers; E24B_NOBIS=1 fixed runs only
  E24B_K0CHECK 1 = K = 0 grid check: fixed runs at the E24 droop bracket (results/e24/cct_zero.jsonl: andes_cct_s and the
               smallest unstable point above it), no bisection
Writes results/e24b/pmu_{NAME}_tau{TAU}.jsonl, one line per bus, appended as each bus finishes.
"""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
KREL = os.environ.get("E24B_K", "zero")
KPATH = KREL if KREL == "zero" else os.path.join(ROOT, KREL)
TAU = float(os.environ.get("E24B_TAU_MS", "0")) * 1e-3
NAME = os.environ.get("E24B_NAME", "x")
E16 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
K0CHECK = os.environ.get("E24B_K0CHECK", "0") == "1"


def certs():
    spec = os.environ.get("E24B_CERT", "")
    if not spec:
        return {}
    if ":" in spec and spec.split(":")[0].endswith("cert_exit.json"):
        f, d = spec.split(":")
        return {r["bus"]: r["cert_exit_s"] for r in json.load(open(os.path.join(ROOT, f)))[d]["rows"]}
    return {r["bus"]: r["cert_cct_s"] for r in json.load(open(os.path.join(ROOT, spec)))["rows"]}


CERT = certs()
ZERO = {}
if K0CHECK:
    for line in open(os.path.join(ROOT, "results", "e24", "cct_zero.jsonl")):
        r = json.loads(line); ZERO[r["bus"]] = r


def one(bus):
    import cosim_pmu as P
    t0 = time.time()
    rec = dict(design=NAME, K=KREL, tau_s=TAU, pmu_hz=P.PMU_HZ, bus=bus, dt=P.C.sim.DT, fixed={},
               cert_source=os.environ.get("E24B_CERT", ""))
    pts = []
    if K0CHECK:
        z = ZERO[bus]
        if not z["andes_capped"]:
            ups = [t for t, s in z["bisect_log"] if isinstance(t, float) and not s and t > z["andes_cct_s"]]
            pts = [("e24_droop_cct", z["andes_cct_s"]), ("e24_droop_first_unstable", min(ups))]
        else:
            pts = [("e24_droop_cap", 1.0)]
    elif bus in CERT:
        pts = [("cert_cct", CERT[bus])]
    for lab, tc in pts:
        tc = float(tc)
        if tc <= 0:
            rec["fixed"][lab] = dict(tcl=tc, note="no clearing time (0)"); continue
        rec["fixed"][lab] = dict(tcl=tc, **P.trial(bus, tc, KPATH, TAU))
    if not K0CHECK and os.environ.get("E24B_NOBIS", "0") != "1":
        known = [(v["tcl"], v["stable"]) for v in rec["fixed"].values() if "stable" in v]
        cct, capped, log = P.bisect_cct(bus, KPATH, TAU, hi=1.0, tol=2e-3, known=known)
        rec.update(andes_cct_s=cct, andes_capped=capped, bisect_log=log)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    order = sorted(E16, key=lambda b: (E16[b]["sim_capped"], E16[b]["sim_cct_s"], b))   # worst classical first
    buses = [int(b) for b in os.environ["E24B_BUSES"].split(",")] if os.environ.get("E24B_BUSES") else order
    out = os.path.join(ROOT, "results", "e24b"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"pmu_{NAME}_tau{int(round(TAU * 1e3))}.jsonl")
    procs = int(os.environ.get("E24B_PROCS", str(os.cpu_count() or 1)))
    t0 = time.time()
    with Pool(procs) as pool:
        for rec in pool.imap_unordered(one, buses):
            line = json.dumps(rec, default=float)
            with open(fn, "a") as fh:
                fh.write(line + "\n")
            print("REC " + line, flush=True)
    print(f"DONE {NAME} tau {TAU} {len(buses)} buses in {time.time() - t0:.0f} s", flush=True)
