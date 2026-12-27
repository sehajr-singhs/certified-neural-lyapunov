"""E19 consistency check (float, not a proof): every proved clearing time must be stable in an accurate simulation,
and the proved CCT can then be compared with a finer simulated CCT than the e16 RK4 / 1 ms one.

For each bus with a result in results/e19/bus/: DOP853 (rtol 1e-12, atol 1e-13, max_step 2 ms) fault-on to t_c,
post-fault 20 s, stable iff max |e| < 1e-3 at the end (the e16 criterion). Checked at the proved t_c and at the first
unproved t_c; plus a fine simulated CCT by bisection to 2^-14 s (0.06 ms) between them and the e16 bracket.
Writes results/e19/sim_check.json.
"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from drive import ne39

L, CT = ne39(); n = L.n


def rhs(M, Pm, F, G):
    F = np.array(F); G = np.array(G); np.fill_diagonal(F, 0); np.fill_diagonal(G, 0)

    def f(t, x):
        d, w = x[:n], x[n:]
        dij = d[:, None] - d[None, :]
        Pe = (F * np.sin(dij) + G * np.cos(dij)).sum(1)
        return np.concatenate([2 * np.pi * w, (Pm - np.clip(L.coff * w, -L.umax, L.umax) - Pe) / M])
    return f


def stable(bus, tc, fo):
    kw = dict(method="DOP853", rtol=1e-12, atol=1e-13, max_step=2e-3)
    x0 = np.concatenate([L.d0, np.full(n, L.om0)])
    s1 = solve_ivp(rhs(L.M, fo["Pm"], fo["F"], fo["G"]), (0, tc), x0, **kw)
    s2 = solve_ivp(rhs(L.M, L.Pm, L.F, L.G), (0, 20.0), s1.y[:, -1], **kw)
    X = s2.y[:, -1]
    e = np.concatenate([(X[1:n] - X[0]) - (L.d0[1:] - L.d0[0]), X[n:] - L.om0])
    return bool(np.all(np.isfinite(e)) and np.abs(e).max() < 1e-3)


if __name__ == "__main__":
    # optional: python sim_check.py <bus,bus,...> nofine  -> merge into the existing json, skip the fine bisection
    sel = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else None
    fine = not (len(sys.argv) > 2 and sys.argv[2] == "nofine")
    fnj = os.path.join(ROOT, "results", "e19", "sim_check.json")
    out = [r for r in json.load(open(fnj)) if sel is None or r["bus"] not in sel] if (sel and os.path.exists(fnj)) else []
    bd = os.path.join(ROOT, "results", "e19", "bus")
    for fn in sorted(os.listdir(bd)):
        o = json.load(open(os.path.join(bd, fn))); b = o["bus"]
        if sel is not None and b not in sel: continue
        fo = CT.build({"kind": "bus_fault", "bus": b})["fault_on"]
        tp = o["proved_cct_s"]; tu = o["first_unproved_s"]
        rec = dict(bus=b, proved_cct_s=tp, stable_at_proved=stable(b, tp, fo), sim_cct_e16_s=o["sim_cct_s"])
        if tu is not None:
            rec["stable_at_first_unproved"] = stable(b, tu, fo)
        if tu is not None and fine:
            lo, hi = tp, None
            # fine bisection of the simulated CCT: start from an unstable time above
            for cand in (tu, o["sim_cct_s"] + 0.002, o["sim_cct_s"] + 0.01, o["sim_cct_s"] + 0.05):
                if not stable(b, cand, fo): hi = cand; break
                lo = max(lo, cand)
            if hi is not None:
                while hi - lo > 2.0 ** -14:
                    mid = 0.5 * (lo + hi)
                    if stable(b, mid, fo): lo = mid
                    else: hi = mid
                rec["fine_sim_cct_s"] = lo; rec["ratio_to_fine_sim"] = tp / lo
        out.append(rec); print(json.dumps(rec), flush=True)
    out.sort(key=lambda r: r["bus"])
    json.dump(out, open(fnj, "w"), indent=1)
