"""E24b task 1: are the E20 job "full" failures at buses 30, 33, 34, 38 numerical or model behaviour?

Job "full" (experiments/e20/run_cct.py JOBS["full"]): MATPOWER case39 + the dynamic data shipped with ANDES
(ieee39_full.xlsx: GENROU, IEEEX1, IEEEST, TGOV1N), Sn = 1000 MVA, shipped xd2 = xq2 (below xl on 9 of 10 machines).
E20 found it unstable at the beta = 0.1 certified CCT on exactly these four buses (ANDES CCT 17 ms at 33, 34, 38).

Variants (each: fixed runs at the two certified CCTs and the classical simulated CCT, then the ANDES CCT by the same
bisection as E20: [0, 1 s], 2 ms, same stability criterion experiments/e20/sim.judge):
  numerical, shipped data:  base (dt 1/120, Newton tol 1e-4, max_iter 15, chord Newton, E20 clearance fix)
                            dt 1/240, dt 1/480, tight Newton (tol 1e-7, max_iter 50, honest = full Newton every
                            iteration), dt 1/480 + tight Newton, stock ANDES clearance (fix off) at dt 1/120 and 1/480
  physical:                 xd2 = xq2 = f x'_d for f in {0.5, 0.6, 0.75, 0.9}; shipped xd2 with ra = 0 (removes the
Diagnostics per run (from the stored trajectory): faulted machine speed during the fault, its electrical torque te
over the pre-fault tm, its peak stator current and the stator loss ra I^2, the machine farthest from the centre of
inertia at the worst instant, and IEEEX1 regulator limit hits (LA_y at VRMAX v or VRMIN v).
Usage: python xd2_check.py   env E24B_VARIANTS (comma list, default all), E24B_BUSES (default 30,33,34,38),
       E24B_PROCS, E24B_TAG.  Writes results/e24b/xd2_runs{TAG}.jsonl (one line per (variant, bus)).
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e20"))

BASE = dict(xd2=None, ra0=False, dt=1 / 120, tol=1e-4, max_iter=15, honest=0, fix=True, method="trapezoid")
VARIANTS = {
    "base": {},
    "dt240": dict(dt=1 / 240),
    "dt480": dict(dt=1 / 480),
    "tight": dict(tol=1e-7, max_iter=50, honest=1),
    "dt480_tight": dict(dt=1 / 480, tol=1e-7, max_iter=50, honest=1),
    "nofix": dict(fix=False),
    "nofix_dt480": dict(fix=False, dt=1 / 480),
    "ra0": dict(ra0=True),
    # second pass (added after the first 48 jobs showed the shipped-data CCT is not converged at dt 1/480):
    "dt1920": dict(dt=1 / 1920), "dt960": dict(dt=1 / 960),
    "beuler": dict(method="backeuler"), "beuler_dt480": dict(method="backeuler", dt=1 / 480),
    "xd2_0.5_dt480": dict(xd2=0.5, dt=1 / 480), "xd2_0.75_dt480": dict(xd2=0.75, dt=1 / 480),
    "xd2_0.5": dict(xd2=0.5), "xd2_0.6": dict(xd2=0.6), "xd2_0.75": dict(xd2=0.75), "xd2_0.9": dict(xd2=0.9),
}
CCT = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
FIXED = [("cert_sector_adaptive_b1", "cert_sector_adaptive_b1"), ("cert_sector_adaptive_b0.1", "cert_sector_adaptive_b0.1"),
         ("sim_cct_s", "classical_sim_cct")]


def spec(name):
    v = dict(BASE); v.update(VARIANTS[name]); return v


def make(v, bus, tcl):
    import sim, build as B
    from andes.models import timer as T
    T.Fault.apply_fault = sim._apply if v["fix"] else sim._orig_apply
    T.Fault.clear_fault = sim._clear if v["fix"] else sim._orig_clear
    ss = B.load_base()
    saved = B.SHEETS["GENROU"]
    if v["ra0"]:
        df = saved.copy(); df["ra"] = 0.0; B.SHEETS["GENROU"] = df
    try:
        B.add_full_dynamics(ss, xd2_frac=v["xd2"])        # shipped TGOV1N, IEEEX1, IEEEST as in job "full"
    finally:
        B.SHEETS["GENROU"] = saved
    B.add_fault(ss, bus, sim.T_ON, sim.T_ON + tcl)
    ss.setup()
    ss.TDS.config.method = v["method"]       # TDS.init calls set_method(config.method)
    ss.TDS.config.tol = v["tol"]; ss.TDS.config.max_iter = v["max_iter"]; ss.TDS.config.honest = v["honest"]
    return ss


def diag(ss, bus, tcl):
    ts = ss.dae.ts; t = np.asarray(ts.t); x = np.asarray(ts.x); y = np.asarray(ts.y)
    g = ss.GENROU; ex = ss.IEEEX1
    d = x[:, g.delta.a]; w = x[:, g.omega.a]; M = g.M.v
    out = {}
    if not (np.isfinite(d).all() and len(t) > 1):
        return dict(note="non-finite trajectory")
    coi = (d * M).sum(1) / M.sum(); rel = d - coi[:, None]
    k = int(np.argmax(d.max(1) - d.min(1)))
    far = int(np.argmax(np.abs(rel[k] - rel[0])))
    out.update(worst_t=float(t[k]), worst_spread_deg=float(np.degrees(d[k].max() - d[k].min())),
               farthest_machine=far + 1, farthest_machine_bus=int(g.bus.v[far]),
               farthest_dev_from_prefault_deg=float(np.degrees(rel[k, far] - rel[0, far])))
    on = (t > 1.0 + 1e-9) & (t <= 1.0 + tcl + 1e-9)
    if 30 <= bus <= 39 and on.any():
        m = bus - 30
        tm0 = float(y[0, g.tm.a[m]]); te = y[on, g.te.a[m]]
        Id = y[on, g.Id.a[m]]; Iq = y[on, g.Iq.a[m]]; I = np.sqrt(Id ** 2 + Iq ** 2)
        loss = g.ra.v[m] * I ** 2
        wd = 60.0 * (w[on, m] - 1.0)
        out["faulted_machine"] = dict(machine=m + 1, tm0_pu=tm0, te_mean_over_tm0=float(te.mean() / tm0),
                                      te_max_over_tm0=float(te.max() / tm0),
                                      I_peak_pu_sysbase=float(I.max()), stator_loss_mean_pu=float(loss.mean()),
                                      stator_loss_share_of_te=float(loss.mean() / te.mean()) if te.mean() != 0 else None,
                                      speed_dev_end_of_fault_hz=float(wd[-1]), speed_dev_min_hz=float(wd.min()),
                                      speed_dev_max_hz=float(wd.max()), decelerates=bool(wd[-1] < 0),
                                      ra_pu_sysbase=float(g.ra.v[m]), xd2_pu_sysbase=float(g.xd2.v[m]),
                                      xl_pu_sysbase=float(g.xl.v[m]))
    vr = x[:, ex.LA_y.a]; vt = y[:, ex.v.a]
    up = vr >= ex.VRMAX.v * vt - 1e-3; lo = vr <= ex.VRMIN.v * vt + 1e-3
    out["avr_limit_hits"] = dict(machines_at_upper=[i + 1 for i in range(ex.n) if up[:, i].any()],
                                 machines_at_lower=[i + 1 for i in range(ex.n) if lo[:, i].any()],
                                 frac_steps_upper=[round(float(up[:, i].mean()), 3) for i in range(ex.n)],
                                 frac_steps_lower=[round(float(lo[:, i].mean()), 3) for i in range(ex.n)])
    return out


def trial(v, bus, tcl, with_diag=False):
    import sim
    ss = make(v, bus, tcl)
    r = sim.run(ss, dt=v["dt"])
    j = sim.judge(r)
    j["wall_s"] = round(r.get("wall", 0.0), 2)
    if r.get("ok"):
        j["n_steps"] = int(len(r["t"]))
    if with_diag and r.get("ok"):
        try:
            j["diag"] = diag(ss, bus, tcl)
        except Exception as exc:          # diagnostics must never change the verdict
            j["diag"] = dict(error=repr(exc))
    return j


def bisect(v, bus, known, hi=1.0, tol=2e-3):
    log = list(known)
    stab = [t for t, s in known if s]; unst = [t for t, s in known if not s]
    if not any(abs(t - hi) < 1e-12 for t, _ in known):
        jh = trial(v, bus, hi); log.append((hi, jh["stable"])); (stab if jh["stable"] else unst).append(hi)
    if hi in stab and not unst:
        return hi, True, log
    lo_t = max([0.0] + [t for t in stab if t < min(unst)]); hi_t = min(unst)
    while hi_t - lo_t > tol:
        mid = round(0.5 * (lo_t + hi_t), 4)
        j = trial(v, bus, mid); log.append((mid, j["stable"]))
        if j["stable"]:
            lo_t = mid
        else:
            hi_t = mid
    nonmono = any(s and t > hi_t for t, s in log) or any((not s) and t < lo_t for t, s in log)
    return lo_t, False, log + [("non_monotone", bool(nonmono))]


def one(job):
    name, bus = job
    v = spec(name); t0 = time.time()
    rec = dict(variant=name, spec={k: (round(val, 8) if isinstance(val, float) else val) for k, val in v.items()},
               bus=bus, fixed={})
    for key, lab in FIXED:
        tc = float(CCT[bus][key])
        rec["fixed"][lab] = dict(tcl=tc, **trial(v, bus, tc, with_diag=True))
    known = [(f["tcl"], f["stable"]) for f in rec["fixed"].values()]
    cct, capped, log = bisect(v, bus, known)
    rec.update(andes_cct_s=cct, andes_capped=capped, bisect_log=log)
    # diagnostics at the CCT bracket (last stable and first unstable bisection points)
    if not capped:
        stab = [t for t, s in log if isinstance(t, float) and s and t <= cct + 1e-12]
        uns = [t for t, s in log if isinstance(t, float) and not s and t > cct]
        if uns:
            rec["at_first_unstable"] = dict(tcl=min(uns), **trial(v, bus, min(uns), with_diag=True))
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    names = os.environ.get("E24B_VARIANTS", ",".join(VARIANTS)).split(",")
    buses = [int(b) for b in os.environ.get("E24B_BUSES", "30,33,34,38").split(",")]
    jobs = [(n, b) for n in names for b in buses]
    out = os.path.join(ROOT, "results", "e24b"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"xd2_runs{os.environ.get('E24B_TAG', '')}.jsonl")
    t0 = time.time()
    with Pool(int(os.environ.get("E24B_PROCS", str(os.cpu_count() or 1)))) as pool:
        for rec in pool.imap_unordered(one, jobs):
            line = json.dumps(rec)
            with open(fn, "a") as fh:
                fh.write(line + "\n")
            print("REC " + line, flush=True)
    print(f"DONE xd2 {len(jobs)} jobs in {time.time() - t0:.0f} s", flush=True)
