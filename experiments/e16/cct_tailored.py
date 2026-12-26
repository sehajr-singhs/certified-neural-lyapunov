"""E16e: fault-tailored certificates. For each fault, bisect the clearing time tau: is there a sector certificate whose
set contains the fault-on trajectory up to tau? (each trajectory point x(t) gives the LMI [[1, x^T], [x, Q]] >= 0).
Every certificate found is then proved on its own exactly like the general one (interval arithmetic, lure_q.verify), and
the certified CCT is read off with the PROVED P on the 1 ms trajectory grid (first exit from {V <= 1}).
A union of proved invariant sets is a proved inner estimate of the region of attraction, so per-fault certificates are as
sound as one global certificate; the price is one LMI per fault.
Env: E16_B (beta, default 1), E16_CONFIGS "dmax:wfloor,..." (sector boxes tried for each fault).
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L
import cct as C

BETA = float(os.environ.get("E16_B", "1.0"))
CONFIGS = [tuple(float(v) for v in c.split(":")) for c in os.environ.get("E16_CONFIGS", "0.5:0.05,0.7:0.05,1.0:0.05").split(",")]
head = (L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff)
FAULTS = [int(v) for v in os.environ.get("E16_FAULTS", "1,2,3,4,5,6,7,8,9,10").split(",")]


def try_tau(E, tau_idx, dmax, W):
    pts = [E[i] for i in list(range(10, tau_idx, 10)) + [tau_idx]]
    rec, sol = L.solve(dmax, W, beta=BETA, points=pts)
    return sol


def tailor(kf):
    tr = C.fault_traj(kf - 1, T=1.0)
    E = C.err(tr, L.d0)
    sim = json.load(open(os.path.join(ROOT, "results", "e16", "cct.json")))["rows"][kf - 1]["sim_cct_s"]
    best = dict(cert_cct_s=0.0)
    for (dmax, wf) in CONFIGS:
        W = np.maximum(head, wf)
        lo, hi = 1, min(len(E) - 1, int(round(sim / C.DT)))
        good = try_tau(E, 10, dmax, W)
        if good is None: continue
        while hi - lo > 5:                     # 5 ms resolution on the search, the PROVED value is read exactly below
            mid = (lo + hi) // 2
            sol = try_tau(E, mid, dmax, W)
            if sol is not None: lo, good = mid, sol
            else: hi = mid
        if good is None: continue
        ver = L.verify(dmax, W, good["P"], good["lam"], beta=BETA)
        if not (ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]): continue
        cert = C.cert_cct(tr, good["P"], 1.0, L.d0)
        if cert > best["cert_cct_s"]:
            best = dict(cert_cct_s=cert, dmax=dmax, w_floor=wf, verified=ver, P=good["P"].tolist(), lam=good["lam"].tolist())
    best.update(fault_gen=kf, sim_cct_s=sim, ratio=(best["cert_cct_s"] / sim if sim > 0 else None))
    return best


if __name__ == "__main__":
    out_dir = os.path.join(ROOT, "results", "e16"); rows = []
    for kf in FAULTS:
        t0 = time.time(); b = tailor(kf); b["seconds"] = round(time.time() - t0, 1); rows.append(b)
        print(json.dumps({x: b[x] for x in b if x not in ("P", "lam")}), flush=True)
        json.dump(dict(beta=BETA, configs=CONFIGS, rows=rows), open(os.path.join(out_dir, f"cct_tailored_b{BETA:g}.json"), "w"), indent=1)
