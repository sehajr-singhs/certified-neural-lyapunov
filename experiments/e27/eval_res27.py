"""E27 task 4 evaluation: K alone vs K + phi (trained residual res27.pt), same simulator and criteria as run_e27.py.
Tests: nominal and kappa 0.7 bus faults (39), N-1 (10), load-step survival (16 buses x 1000..3000 MW), and PMU dropout:
fixed dropout sets (seeded, 1 to 3 machines) applied from fault inception for the 39 nominal bus faults, for K alone,
K + phi and droop (droop has no PMU input, so it is the dropout-proof reference). Also ||K (D_S - I)||_2 per dropout set,
the cone gain the certificate would need to cover that dropout.
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
R27 = os.path.join(ROOT, "results", "e27")
KWA = os.environ.get("E27_KWA", os.path.join(R27, "kn24_kaggle", "wn_kn24_q0.02_K.npy")); TW = float(os.environ.get("E27_TW", "5"))
# dropout sets (0-based machine index; 9 = the large equivalent machine at bus 39): fixed, chosen to mix sizes 1 to 3
DROPS = [(9,), (5,), (1, 8), (0, 4, 7)]
PART = os.environ.get("E27_EVAL_PART", "all")      # main (no dropout), drop (dropout only) or all


def phi_fn():
    import torch, train_res27 as T
    js = json.load(open(os.path.join(R27, "res27_train.json")))
    net = T.Residual(js["gamma"]); net.load_state_dict(torch.load(os.path.join(R27, "res27.pt"), map_location="cpu")); net = net.double()
    return T.numpy_phi(net)[0]


def make(variant, drop=(), delay=0.0):
    import wsim as S
    if variant == "droop": return S.Ctrl(None, 0.0, delay_ms=delay)
    return S.Ctrl(np.load(KWA), TW, delay_ms=delay, phi=(phi_fn() if variant == "K+phi" else None), drop=drop)


def job(a):
    kind, arg, variant, drop = a
    import wsim as S, contingency as CT, load_step as LS
    ref = (S.D_BASE, S.OM_BASE); row = dict(kind=kind, arg=arg, variant=variant, drop=list(drop))
    if kind in ("bus", "kappa"):
        kap = 0.7 if kind == "kappa" else 1.0
        fo = CT.build({"kind": "bus_fault", "bus": arg})["fault_on"]
        r = S.fault_cct(make(variant, drop), S.Sys(fo["Pm"], fo["F"], fo["G"], kap), S.Sys(S.L.Pm, S.L.F, S.L.G, kap), ref, dict(delta=S.D_BASE, om0=S.OM_BASE))
        row.update(sim_cct_s=r["sim_cct_s"], capped=r["sim_capped"])
    elif kind == "n1":
        z = np.load(os.path.join(ROOT, "results", "e18", "faulton_top10.npz"), allow_pickle=True); ci = arg
        eq = dict(delta=z[f"post_delta_{ci}"].astype(float), om0=float(z[f"post_om0_{ci}"]))
        r = S.fault_cct(make(variant, drop), S.Sys(z[f"fault_Pm_{ci}"], z[f"fault_F_{ci}"], z[f"fault_G_{ci}"]),
                        S.Sys(z[f"post_Pm_{ci}"], z[f"post_F_{ci}"], z[f"post_G_{ci}"]), ref, eq)
        row.update(sim_cct_s=r["sim_cct_s"], capped=r["sim_capped"])
    elif kind == "load":
        b, dP = arg; p, eq = LS.post_step(b, dP)
        row["survives"] = (S.step_survives(make(variant, drop), S.Sys(p["Pm"], p["F"], p["G"]), ref, eq) if eq is not None and eq["converged"] else None)
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    t0 = time.time(); jobs = []
    for v in ("K", "K+phi"):
        if PART in ("main", "all"):
            jobs += [("bus", b, v, ()) for b in range(1, 40)] + [("kappa", b, v, ()) for b in range(1, 40)] + [("n1", ci, v, ()) for ci in range(10)]
            jobs += [("load", (b, dP), v, ()) for b in (3, 4, 7, 8, 15, 16, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29) for dP in (1000.0, 1500.0, 2000.0, 3000.0)]
        if PART in ("drop", "all"):
            jobs += [("bus", b, v, d) for d in DROPS for b in range(1, 40)]
    with Pool(int(os.environ.get("E27_PROCS", "4")), maxtasksperchild=8) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    K = np.load(KWA); norms = {}
    for d in DROPS:
        Dm = np.ones(19)
        for j in d:
            Dm[9 + j] = 0
            if j > 0: Dm[j - 1] = 0
        norms[str(d)] = float(np.linalg.norm(K @ np.diag(Dm - 1), 2))
    json.dump(dict(drops=[list(d) for d in DROPS], dropout_gain_needed=norms, rows=rows, seconds=round(time.time() - t0, 1)),
              open(os.path.join(R27, f"res27_eval_{PART}.json"), "w"), indent=1, default=float)
    print("DONE", round(time.time() - t0, 1))
