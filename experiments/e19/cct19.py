"""E19: computer-assisted proof of critical clearing times for bolted faults at the NE39 buses.

For bus b and clearing time t_c = m / 1024 s (dyadic, so every step length and their sum are exact floats):
  1. validated enclosure of the fault-on trajectory from the pre-fault equilibrium point (lure_q d0, om0) over [0, t_c]
     (integ.Lohner, base step 2^-8 s halved on demand, the same fault-on (F, G, Pm) as e16/cct_bus.py);
  2. validated enclosure of the post-fault (pre-fault network, the certified system) trajectory from that set, with
     adaptive steps, until the rigorous upper bound of e^T P e over the enclosure is < 1 for one of the proved
     invariant sets S_P (P = adapt_P_b0.1_d0.7_w0.6_aw, adapt_P_b1_d0.5_w0.1_aw). Then by invariance of S_P the system
     recovers: a proof for (b, t_c).
  3. bisection on m between the last fault-on grid time whose enclosure is already in S (trivially proved) and
     ceil(1024 * (sim_cct + 4 ms)) (16 buses whose simulated CCT is capped at the 1 s horizon are searched up to 1 s).
Bisection presumes monotonicity only to SEARCH; the reported value is a single t_c that was actually proved.
Per-bus JSON in results/e19/bus/, summary in results/e19/cct19.json.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ivm import IV, matmul
from integ import Model, Lohner
from drive import point_state, advance, ne39, Cert

RES = os.path.join(ROOT, "results", "e19"); BUSDIR = os.path.join(RES, "bus")
HF = 2.0 ** -7                    # fault-on base step (grid of saved states); queries at 2^-10 resolution
P_ORDER = int(os.environ.get("E19_P", "10"))
T_POST = float(os.environ.get("E19_TPOST", "15"))
W_FAIL = 0.05
P_FILES = ["adapt_P_b0.1_d0.7_w0.6_aw.npy", "adapt_P_b1_d0.5_w0.1_aw.npy"]


def wid(st):
    xh, B, r = st
    return float(2 * (IV(xh) + matmul(B, r)).r.max())


class Bus:
    def __init__(self, bus):
        L, CT = ne39(); self.L = L; self.bus = bus
        fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
        self.mf = Model(L.M, fo["Pm"], fo["F"], fo["G"], L.coff, L.umax)
        self.mp = Model(L.M, L.Pm, L.F, L.G, L.coff, L.umax)
        self.certs = [Cert(np.load(os.path.join(ROOT, "results", "e16", f)), L.d0, L.om0) for f in P_FILES]
        self.x0 = np.concatenate([L.d0, np.full(L.n, L.om0)])
        self.grid = [point_state(self.x0)]       # fault-on enclosure at k * HF
        self.lof = Lohner(self.mf, p=P_ORDER, strad_tol=1e-8); self.fail_fault = None

    def fault_state(self, m):
        """Enclosure of the fault-on state at t = m / 1024."""
        k, rem = divmod(m, 8)
        while len(self.grid) <= k and self.fail_fault is None:
            st, why = advance(self.lof, self.grid[-1], HF, max_depth=22)
            if st is None:
                self.fail_fault = (len(self.grid) - 1) * HF; break
            self.grid.append(st)
        if len(self.grid) <= k: return None
        st = self.grid[k]
        for e, bit in ((8, 4), (9, 2), (10, 1)):          # remaining m mod 8 in steps 2^-8, 2^-9, 2^-10
            if rem & bit:
                st, why = advance(self.lof, st, 2.0 ** -e, max_depth=22)
                if st is None: return None
        return st

    def vs(self, st):
        return [c.vsup(st) for c in self.certs]

    def post(self, st):
        lo = Lohner(self.mp, p=P_ORDER); h = 2.0 ** -8; t = 0.0; good = 0; nsteps = 0; maxw = wid(st)
        v = self.vs(st)
        if min(v) < 1: return dict(proved=True, t_enter=0.0, cert=int(np.argmin(v)), steps=0, max_width=maxw, v=v)
        while t < T_POST:
            w = wid(st)
            lo.strad_tol = max(1e-8, 5e-2 * w)
            new, Y, info = lo.step(st, h)
            rtol_ = max(1e-10, 1e-2 * w)
            if new is None or info["rem"] > rtol_:
                h *= 0.5; good = 0
                if h < 2.0 ** -24:
                    return dict(proved=False, reason=f"step underflow ({info if new is None else 'rem'})", t=t, steps=nsteps, max_width=maxw)
                continue
            st = new; t += h; nsteps += 1; good += 1
            w = wid(st); maxw = max(maxw, w)
            if w > W_FAIL: return dict(proved=False, reason="enclosure width > 0.05", t=t, steps=nsteps, max_width=maxw)
            if self.certs[0].vpoint(st[0]) > 1e4: return dict(proved=False, reason="diverged", t=t, steps=nsteps, max_width=maxw)
            v = self.vs(st)
            if min(v) < 1:
                return dict(proved=True, t_enter=t, cert=int(np.argmin(v)), v=v, steps=nsteps, max_width=maxw)
            if good >= 3 and info["strad"] == 0 and info["rem"] < 1e-2 * rtol_ and h < 2.0 ** -7:
                h *= 2; good = 0
        return dict(proved=False, reason="timeout", t=t, steps=nsteps, max_width=maxw)

    def attempt(self, m):
        t0 = time.time()
        st = self.fault_state(m)
        if st is None: return dict(m=m, proved=False, reason=f"fault-on enclosure failed at {self.fail_fault}")
        r = self.post(st); r.update(m=m, t_clear=m / 1024, width_at_clearing=wid(st), sec=round(time.time() - t0, 1))
        return r


def run_bus(bus, sim, capped):
    fn = os.path.join(BUSDIR, f"bus_{bus:02d}.json")
    if os.path.exists(fn): return json.load(open(fn))
    t0 = time.time(); B = Bus(bus); log = []
    m_hi = 1024 if capped else int(np.ceil((sim + 0.004) * 1024))
    # trivially proved: fault-on enclosure already inside S at a grid time
    m_in = 0
    for k in range(1, m_hi // 8 + 1):
        st = B.fault_state(8 * k)
        if st is None or min(B.vs(st)) >= 1: break
        m_in = 8 * k
    lo_m, hi_m = m_in, None
    r = B.attempt(m_hi); log.append(r); print(bus, json.dumps(r), flush=True)
    if r["proved"]: lo_m = m_hi
    else: hi_m = m_hi
    while hi_m is not None and hi_m - lo_m > 1:
        mid = (lo_m + hi_m) // 2
        r = B.attempt(mid); log.append(r); print(bus, json.dumps(r), flush=True)
        if r["proved"]: lo_m = mid
        else: hi_m = mid
    best = next((x for x in log if x["m"] == lo_m and x["proved"]), None)
    out = dict(bus=bus, sim_cct_s=sim, sim_capped=capped, m_hi_searched=m_hi, trivially_proved_s=m_in / 1024,
               proved_cct_s=lo_m / 1024, first_unproved_s=(hi_m / 1024 if hi_m is not None else None),
               ratio=(lo_m / 1024) / sim if sim > 0 else None, best=best, attempts=log,
               fault_widths=[dict(t=k * HF, w=wid(s)) for k, s in enumerate(B.grid) if k % 8 == 0],
               seconds=round(time.time() - t0, 1))
    os.makedirs(BUSDIR, exist_ok=True)
    json.dump(out, open(fn, "w"), indent=1)
    return out


def summarize():
    e16 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
    rows = []
    for b in range(1, 40):
        fn = os.path.join(BUSDIR, f"bus_{b:02d}.json")
        if not os.path.exists(fn): continue
        o = json.load(open(fn)); r0 = e16[b]
        old = max(r0["cert_sector_adaptive_b0.1"], r0["cert_sector_adaptive_b1"])
        rows.append(dict(bus=b, sim_cct_s=o["sim_cct_s"], sim_capped=o["sim_capped"], proved_cct_s=o["proved_cct_s"],
                         first_unproved_s=o["first_unproved_s"], ratio=o["ratio"], e16_cert_s=old,
                         e16_ratio=old / o["sim_cct_s"], cert_used=(P_FILES[o["best"]["cert"]] if o["best"] else "fault-on in S"),
                         t_enter_post_s=(o["best"]["t_enter"] if o["best"] else 0.0), seconds=o["seconds"]))
    unc = [r for r in rows if not r["sim_capped"]]
    summ = dict(n_buses=len(rows), n_uncapped=len(unc),
                median_ratio_uncapped=float(np.median([r["ratio"] for r in unc])) if unc else None,
                min_ratio_uncapped=float(np.min([r["ratio"] for r in unc])) if unc else None,
                median_e16_ratio_uncapped=float(np.median([r["e16_ratio"] for r in unc])) if unc else None,
                median_ratio_all=float(np.median([r["ratio"] for r in rows])) if rows else None,
                n_capped_proved_to_1s=sum(r["sim_capped"] and r["proved_cct_s"] >= 1.0 for r in rows))
    json.dump(dict(method=__doc__, rows=rows, summary=summ), open(os.path.join(RES, "cct19.json"), "w"), indent=1)
    return rows, summ


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        rows, s = summarize(); [print(r) for r in rows]; print(s); sys.exit()
    e16 = json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]
    buses = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else \
        [r["bus"] for r in sorted(e16, key=lambda r: (r["sim_capped"], r["sim_cct_s"]))]
    info = {r["bus"]: r for r in e16}
    procs = int(os.environ.get("E19_PROCS", "1"))
    jobs = [(b, info[b]["sim_cct_s"], info[b]["sim_capped"]) for b in buses]
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool: pool.starmap(run_bus, jobs, chunksize=1)
    else:
        for j in jobs: run_bus(*j)
    print(summarize()[1])
