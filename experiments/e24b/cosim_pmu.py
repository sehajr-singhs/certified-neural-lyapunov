"""E24b task 2: the E24 co-simulation (experiments/e24b/cosim.py, a verbatim copy of experiments/e24/cosim.py) with a
PMU model for the wide-area term, the same model as experiments/e22/cct_wa_delay.py:
    u(t) = sat(c w(t) + K e(t_j)),   t_j = latest PMU sample time with t_j + tau <= t,
PMU samples at t_j = j / 50 s (50 Hz reporting) from the GENROU rotor angles and speeds, delivered tau later and held
until the next delivery. The local droop term c w stays instantaneous (TGOV1N on the local speed, as in E24).

Exact sampling and delivery instants: the ANDES step (1/120 s, as E24) is cut so that a step starts exactly at every
sample instant j/50 and every delivery instant j/50 + tau (wrapper around TDS.calc_h, which ANDES calls before each
step; it only shortens h, the nominal step stays 1/120 s). The hook TDS.callpert runs at the start of each step with the
converged state at that time: it first takes any due sample, then applies any due delivery, then writes
paux0_i = -(K e(t_j))_i into DROOP_i for the step. An instant that falls within 1e-6 s of an ANDES event time is not
forced; it is then handled at the next step start and the skew is recorded (max_event_skew_s, samples from t = 0.5 s
on; the first ANDES hook call comes one step after t = 0, where e = 0 anyway).
Before the fault e = 0, so the PMU buffer starts at 0 (the equilibrium).
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cosim as C   # noqa: E402  (verbatim copy of experiments/e24/cosim.py; imports e20 sim with the clearance fix)

PMU_HZ = 50.0
EPS = 1e-9


def _pert(t, system):
    st = system._wa
    g = C.sim.syn_model(system); x = system.dae.x
    d = np.asarray(x[g.delta.a], float); om = np.asarray(x[g.omega.a], float)
    if st["rel0"] is None:
        st["rel0"] = d[1:] - d[0]
    e = np.concatenate([(d[1:] - d[0]) - st["rel0"], 60.0 * (om - 1.0)])
    # take due samples (normally exactly one, at t = j / PMU_HZ)
    while st["k_next"] / PMU_HZ <= t + EPS:
        ts = st["k_next"] / PMU_HZ
        if 0.5 <= ts and t < st["t_end"] - 1e-6:   # skip the pre-fault start (e = 0) and the extra call at t_end
            st["skew"] = max(st["skew"], t - ts)
        st["buf"].append((ts, e.copy())); st["k_next"] += 1; st["n_samp"] += 1
    # apply due deliveries (latest sample with ts + tau <= t)
    while st["buf"] and st["buf"][0][0] + st["tau"] <= t + EPS:
        ts, es = st["buf"].pop(0)
        if 0.5 <= ts and t < st["t_end"] - 1e-6:
            st["skew"] = max(st["skew"], t - (ts + st["tau"]))
        st["u"] = st["K"] @ es; st["n_deliv"] += 1
    u = st["u"]
    system.TGOV1N.paux0.v[st["pos"]] = -u
    st["n_upd"] += 1
    st["max_abs_Ke"] = max(st["max_abs_Ke"], float(np.abs(u).max()))
    st["n_sat"] += int(np.any(np.abs(st["coff"] * 60.0 * (om - 1.0) + u) > st["umax"]))


def _install_grid(ss, tau, t_end):
    tds = ss.TDS
    orig = tds.calc_h
    T = np.arange(0, int(np.ceil(t_end * PMU_HZ)) + 2) / PMU_HZ
    grid = np.unique(np.round(np.concatenate([T, T + tau]), 12))
    grid = grid[(grid > 0) & (grid <= t_end)]
    state = dict(grid=grid, filtered=False)

    def calc_h(resume=False):
        h = orig(resume)
        if not state["filtered"] and getattr(ss, "switch_times", None) is not None:
            sw = np.asarray(ss.switch_times, float)
            if sw.size:
                keep = np.min(np.abs(state["grid"][:, None] - sw[None, :]), 1) > 1e-6
                state["grid"] = state["grid"][keep]
            state["filtered"] = True
        t = float(ss.dae.t)
        gr = state["grid"]
        i = int(np.searchsorted(gr, t + 1e-9))
        if i < len(gr) and h > 0 and t + h > gr[i] + 1e-12:
            h = float(gr[i] - t)
            tds.h = h
        return tds.h

    tds.calc_h = calc_h


def make(bus, tcl, K, tau):
    ss = C.make(bus, tcl, K)          # E24 system + hook state (K, positions, droop data)
    ss._wa.update(tau=float(tau), buf=[], k_next=0, u=np.zeros(10), skew=0.0, n_samp=0, n_deliv=0,
                  t_end=C.sim.T_END)
    ss.TDS.callpert = _pert
    _install_grid(ss, float(tau), C.sim.T_END)
    return ss


_K = {}


def get_K(path):
    if path == "zero":
        return np.zeros((10, 19))
    if path not in _K:
        _K[path] = np.load(path)
    return _K[path]


def trial(bus, tcl, kpath, tau):
    ss = make(bus, tcl, get_K(kpath), tau)
    r = C.sim.run(ss)
    j = C.sim.judge(r)
    j["wall_s"] = round(r.get("wall", 0.0), 2)
    st = ss._wa
    j.update(n_updates=st["n_upd"], n_samples=st["n_samp"], n_deliveries=st["n_deliv"],
             max_event_skew_s=st["skew"], max_abs_Ke_pu=st["max_abs_Ke"], n_steps_total_sat=st["n_sat"])
    return j


def bisect_cct(bus, kpath, tau, hi=1.0, tol=2e-3, known=()):
    """Same bisection as experiments/e20/sim.bisect_cct and e24 cosim.bisect_cct, with the PMU trial."""
    log = list(known)
    stab = [t for t, s in known if s]; unst = [t for t, s in known if not s]
    if not any(abs(t - hi) < 1e-12 for t, _ in known):
        jh = trial(bus, hi, kpath, tau); log.append((hi, jh["stable"]))
        (stab if jh["stable"] else unst).append(hi)
    if hi in stab and not unst:
        return hi, True, log
    lo_t = max([0.0] + [t for t in stab if t < min(unst)]); hi_t = min(unst)
    while hi_t - lo_t > tol:
        mid = round(0.5 * (lo_t + hi_t), 4)
        j = trial(bus, mid, kpath, tau); log.append((mid, j["stable"]))
        if j["stable"]:
            lo_t = mid
        else:
            hi_t = mid
    nonmono = any(s and t > hi_t for t, s in log) or any((not s) and t < lo_t for t, s in log)
    return lo_t, False, log + [("non_monotone", bool(nonmono))]


if __name__ == "__main__":
    bus = int(sys.argv[1]); tcl = float(sys.argv[2]); kpath = sys.argv[3]; tau = float(sys.argv[4])
    t0 = time.time(); print(trial(bus, tcl, kpath, tau), round(time.time() - t0, 1))
