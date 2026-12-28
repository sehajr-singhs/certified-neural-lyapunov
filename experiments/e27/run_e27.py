"""E27 driver: stress tests of the delay-tolerant wide-area controller vs droop.

Controllers (CTRLS):
  droop    K = 0                                         certificates at beta 0.1 and 0.02, best per case kept
  wa_wo    K = kn24 (E22 wn_kn24_q0.02), washout Tw = 5 s   29-state certificate, beta 0.02 (0.1 is infeasible: slow mode)
  wa_ref   K = kn24, no washout, K e referenced to the post-event equilibrium (reference assumed updated at the event)
  k60_wo / k60_ref   the full-gain wa_k60_d0.5_w4, same two variants
Modes (E27_MODE): n1 (10 worst line trips, faulton_top10), kappa (39 bus faults at inertia E27_KAPPA), load (load steps).
Each case: adaptive interval-proved certificate of the post-event system (fixed K), then simulated CCT / survival with no
latency and with 100 ms PMU latency (50 Hz). Output: results/e27/<mode>_<tag>.json (one row per case and controller).
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
R27 = os.path.join(ROOT, "results", "e27")
KWA = os.environ.get("E27_KWA", os.path.join(R27, "kn24_kaggle", "wn_kn24_q0.02_K.npy"))
K60 = os.environ.get("E27_K60", os.path.join(ROOT, "results", "e22", "wa_k60_d0.5_w4_K.npy"))
TW = float(os.environ.get("E27_TW", "5")); IT = int(os.environ.get("E27_IT", "8"))
CTRLS = os.environ.get("E27_CTRLS", "droop,wa_wo,wa_ref,k60_wo,k60_ref").split(",")
DELAYS = [float(v) for v in os.environ.get("E27_DELAYS", "0,100").split(",")]
SIMONLY = os.environ.get("E27_SIMONLY", "") == "1"    # rerun simulations only, reuse the proved P files of an earlier run
MODE = os.environ.get("E27_MODE", "n1"); KAPPA = float(os.environ.get("E27_KAPPA", "0.7"))


def ctrl_spec(name):
    if name == "droop": return None, 0.0, (0.1, 0.02)
    K = np.load(KWA if name.startswith("wa") else K60)
    return (K, TW, (0.02,)) if name.endswith("_wo") else (K, 0.0, (0.1,))


def certify(name, sysargs, points=None):
    """Adaptive (or, with points, point-constrained) interval-proved certificates, one per beta.
    Returns (list of proved P, list of info)."""
    import wcert as W
    W.set_system(**sysargs); K, Tw, betas = ctrl_spec(name); Ps = []; infos = []
    for b in betas:
        t0 = time.time()
        if points is None:
            r = W.adaptive(K, Tw, beta=b, iters=IT)
            info = dict(beta=b, ok=r is not None)
            if r is not None:
                info.update(logdet_e=r["logdet"], pivots=r["verified"]["lmi_pivots_ok"], size=r["verified"]["lmi_size"]); Ps.append(r["P"])
        else:
            r = point_cert(W, K, Tw, b, points)
            info = dict(beta=b, ok=r is not None)
            if r is not None: info.update(r[1]); Ps.append(r[0])
        info["seconds"] = round(time.time() - t0, 1); infos.append(info)
    W.set_system()
    return Ps, infos


def cert_exit(P, x, dt=1e-3):
    V = np.einsum("ti,ij,tj->t", x, P, x); out = np.nonzero(V > 1)[0]
    return float((out[0] - 1) * dt) if len(out) else float((len(x) - 1) * dt)


def point_cert(W, K, Tw, beta, points):
    """Is there a proved certificate whose set contains the given deviation? Tries several box configurations."""
    import lure_q as L
    pairs = W.pairs_now()
    if K is None:
        head = np.maximum((L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff), 1e-4)
        cfgs = [(d, L.coff * np.maximum(head, wf)) for (d, wf) in ((0.7, 0.6), (1.0, 0.6), (0.5, 0.1), (0.7, 0.1), (0.4, 0.05))]
    else:
        cfgs = [(d, np.maximum(L.umax, 1e-3) * f) for (d, f) in ((0.7, 4.0), (1.0, 4.0), (0.5, 4.0), (0.7, 2.0), (0.5, 1.0))]
    for (d, Wv) in cfgs:
        dm = {p: d for p in pairs}; sol = W.solve(dm, Wv, K, Tw, beta, points=points)
        if sol is None: continue
        ver = W.verify(dm, Wv, K, Tw, beta, sol)
        if W.proved(ver):
            V = float(np.max([np.asarray(x) @ sol["P"] @ np.asarray(x) for x in points]))
            return sol["P"], dict(box=d, V_point=V, proved_point=bool(V <= 1.0), pivots=ver["lmi_pivots_ok"], size=ver["lmi_size"])
    return None


def delays_for(name):
    """droop has no PMU input (latency irrelevant); the full gain K60 is known to lose stability at 48 ms (E22c), so
    it is simulated without latency only."""
    return [0.0] if name == "droop" or name.startswith("k60") else DELAYS


def sim_ctrl(name, delay):
    import wsim as S
    K, Tw, _ = ctrl_spec(name)
    return S.Ctrl(K, Tw, delay_ms=delay)


# ---------------- N-1 ----------------
def job_n1(args):
    ci, name = args
    import wsim as S
    z = np.load(os.path.join(ROOT, "results", "e18", "faulton_top10.npz"), allow_pickle=True)
    post = dict(F=z[f"post_F_{ci}"], G=z[f"post_G_{ci}"], Pm=z[f"post_Pm_{ci}"], d0=z[f"post_delta_{ci}"].astype(float), om0=float(z[f"post_om0_{ci}"]))
    eq = dict(delta=post["d0"], om0=post["om0"]); ref = (S.D_BASE, S.OM_BASE)
    import glob
    if SIMONLY:
        Ps = [np.load(f) for f in sorted(glob.glob(os.path.join(R27, "P", f"n1_{ci}_{name}_b*.npy")))]; info = "reused from the first run"
    else: Ps, info = certify(name, post)
    t0 = time.time()
    fs = S.Sys(z[f"fault_Pm_{ci}"], z[f"fault_F_{ci}"], z[f"fault_G_{ci}"]); ps = S.Sys(post["Pm"], post["F"], post["G"])
    rp = None if name.endswith("_wo") or name == "droop" else (eq["delta"], eq["om0"])
    row = dict(index=ci, label=str(z["labels"][ci]), ctrl=name, cert=info, e18_droop_sim_cct_s=float(z["cct_s"][ci]))
    for dl in delays_for(name):
        r = S.fault_cct(sim_ctrl(name, dl), fs, ps, ref, eq, TF=1.0, ref_post=rp, keep_traj=(dl == 0))
        row[f"sim_cct_s_d{dl:g}"] = r["sim_cct_s"]; row[f"capped_d{dl:g}"] = r["sim_capped"]
        if dl == 0:
            row["cert_cct_by_beta_s"] = [cert_exit(P, r["x_dev"]) for P in Ps]
            row["cert_cct_s"] = max(row["cert_cct_by_beta_s"]) if Ps else None
    row["seconds"] = round(time.time() - t0, 1); print(json.dumps(row, default=float), flush=True)
    if not SIMONLY:
        for P, inf in zip(Ps, [i for i in info if i["ok"]]): np.save(os.path.join(R27, "P", f"n1_{ci}_{name}_b{inf['beta']:g}.npy"), P)
    return row


# ---------------- inertia ----------------
def job_kappa_cert(name):
    Ps, info = certify(name, dict(kappa=KAPPA))
    for P, inf in zip(Ps, [i for i in info if i["ok"]]): np.save(os.path.join(R27, "P", f"kappa{KAPPA:g}_{name}_b{inf['beta']:g}.npy"), P)
    print(json.dumps(dict(ctrl=name, cert=info), default=float), flush=True)
    return name, info


def job_kappa_bus(args):
    bus, name = args
    import wsim as S, contingency as CT
    fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    fs = S.Sys(fo["Pm"], fo["F"], fo["G"], KAPPA); ps = S.Sys(S.L.Pm, S.L.F, S.L.G, KAPPA)
    ref = (S.D_BASE, S.OM_BASE); eq = dict(delta=S.D_BASE, om0=S.OM_BASE)
    import glob
    Ps = [np.load(f) for f in sorted(glob.glob(os.path.join(R27, "P", f"kappa{KAPPA:g}_{name}_b*.npy")))]
    row = dict(bus=bus, ctrl=name)
    for dl in delays_for(name):
        r = S.fault_cct(sim_ctrl(name, dl), fs, ps, ref, eq, TF=1.0, keep_traj=(dl == 0))
        row[f"sim_cct_s_d{dl:g}"] = r["sim_cct_s"]; row[f"capped_d{dl:g}"] = r["sim_capped"]
        if dl == 0:
            row["cert_cct_by_P_s"] = [cert_exit(P, r["x_dev"]) for P in Ps]; row["cert_cct_s"] = max(row["cert_cct_by_P_s"]) if Ps else None
    print(json.dumps(row), flush=True)
    return row


# ---------------- load steps ----------------
STEPS = [float(v) for v in os.environ.get("E27_STEPS", "300,600,1000,1500").split(",")]
SIM_ONLY = [float(v) for v in os.environ.get("E27_SIMSTEPS", "2000,3000").split(",") if v]
PROOF_CTRLS = os.environ.get("E27_PROOF_CTRLS", "droop,wa_wo,wa_ref").split(",")


def job_load(args):
    bus, name = args
    import wsim as S, load_step as LS
    ref = (S.D_BASE, S.OM_BASE); X0 = np.concatenate([ref[0], np.full(S.n, ref[1])])[None]
    K, Tw, _ = ctrl_spec(name); rows = []; prove = name in PROOF_CTRLS and not SIMONLY
    for dP in STEPS + SIM_ONLY:
        t0 = time.time(); p, eq = LS.post_step(bus, dP); rec = dict(bus=bus, ctrl=name, step_mw=dP)
        if eq is None or not eq["converged"]:
            rec["status"] = "no post-step equilibrium"; rows.append(rec); continue
        rec["post_om0_hz"] = float(eq["om0"]); ps = S.Sys(p["Pm"], p["F"], p["G"])
        rp = None if (name.endswith("_wo") or name == "droop") else (eq["delta"], eq["om0"])
        for dl in delays_for(name):
            rec[f"sim_survives_d{dl:g}"] = S.step_survives(sim_ctrl(name, dl), ps, ref, eq, ref_post=rp)
        if prove and dP in STEPS and not any(r.get("proof_stop") for r in rows):
            c = sim_ctrl(name, 0); x0 = S.aug_dev(X0, np.zeros((1, S.n)), c, ref, eq, c.K)[0]
            sysargs = dict(F=p["F"], G=p["G"], Pm=p["Pm"], d0=eq["delta"], om0=eq["om0"])
            Ps, info = certify(name, sysargs, points=[x0]); rec["cert"] = info
            rec["proved"] = bool(any(i.get("proved_point") for i in info))
            if not rec["proved"]: rec["proof_stop"] = True
        rec["seconds"] = round(time.time() - t0, 1); rows.append(rec); print(json.dumps(rec, default=float), flush=True)
    proved = [r["step_mw"] for r in rows if r.get("proved")]
    return dict(bus=bus, ctrl=name, max_proved_step_mw=(max(proved) if proved else 0.0), ladder=rows)


if __name__ == "__main__":
    os.makedirs(os.path.join(R27, "P"), exist_ok=True); t0 = time.time(); tag = os.environ.get("E27_TAG", MODE)
    procs = int(os.environ.get("E27_PROCS", "4"))
    with Pool(procs, maxtasksperchild=4) as pool:
        if MODE == "n1":
            idx = [int(v) for v in os.environ.get("E27_IDX", "0,1,2,3,4,5,6,7,8,9").split(",")]
            jobs = [(ci, c) for ci in idx for c in CTRLS]
            out = dict(rows=pool.map(job_n1, jobs, chunksize=1))
        elif MODE == "kappa":
            certs = {} if SIMONLY else dict(pool.map(job_kappa_cert, CTRLS, chunksize=1))
            buses = [int(v) for v in os.environ.get("E27_BUSES", ",".join(map(str, range(1, 40)))).split(",")]
            out = dict(kappa=KAPPA, certs=certs, rows=pool.map(job_kappa_bus, [(b, c) for b in buses for c in CTRLS], chunksize=1))
        elif MODE == "load":
            buses = [int(v) for v in os.environ.get("E27_BUSES", "3,4,7,8,15,16,18,20,21,23,24,25,26,27,28,29").split(",")]
            out = dict(steps_mw=STEPS, sim_only_steps_mw=SIM_ONLY, rows=pool.map(job_load, [(b, c) for b in buses for c in CTRLS], chunksize=1))
    out.update(mode=MODE, Tw=TW, ctrls=CTRLS, delays_ms=DELAYS, K_wa=KWA, K_60=K60, seconds=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(R27, f"{tag}.json"), "w"), indent=1, default=float)
    print("DONE", tag, round(time.time() - t0, 1), "s")
