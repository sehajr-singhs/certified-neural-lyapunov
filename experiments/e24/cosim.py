"""E24: the E22 wide-area controller u = sat(c w + K e) in ANDES full order (GENROU + IEEEX1 + IEEEST, case39), by
co-simulation on top of the E20 "droop" job.

System: exactly the E20 "droop" job (experiments/e20/run_cct.py JOBS["droop"]): kind "full_nogov_xd2" (shipped
governors removed, xd2 = xq2 = 0.75 x'_d) with OUR droop as TGOV1N DROOP_1..10 (5 ms lag, valve limits pm0 +- umax).

Wide-area term: before every ANDES integration step (TDS.callpert hook, called at the start of each step with the
converged state at the current time t) we compute
    e = [ (delta_i - delta_1) - (delta_i^eq - delta_1^eq), i = 2..10 ;  60 (omega_i - 1), i = 1..10 ]
from the GENROU rotor angles (rad, ANDES state GENROU.delta, same array e20 sim.run stores) and rotor speeds (pu), and
write paux0_i = -(K e)_i into the droop TGOV1N. The value is held over the step (zero-order hold at the ANDES step,
1/120 s, shortened by ANDES only at the fault on/off instants).
TGOV1N computes pd = -(omega - 1)/R + pref + paux on the 100 MVA system base (ANDES converts R, VMAX, VMIN from the
machine base at setup; paux0 is a service and is not converted), so the valve command is
    pm0 - [ c_i 60 (omega_i - 1) + (K e)_i ]
and its anti-windup lag (T1 = 5 ms) clips the total to [pm0 - umax, pm0 + umax]: the same total saturation
|c w + K e| <= umax as experiments/e22/cct_wa.py, applied to the lagged command.
Equilibrium reference: the full-order pre-fault equilibrium from ANDES TDS initialisation (angles at t = 0, omega = 1).
In the classical model the reference is (d0, om0) of lure_q.py; om0 is a small common frequency offset there, while
ANDES initialises with pm0 balancing the network at omega = 1, so here the speed reference is exactly 0 Hz.
Machine order: GENROU_k at bus 29 + k, the same order as lure_q / src/data.py (buses 30..39), checked at setup.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e20"))
import sim  # noqa: E402  (applies the E20 clearance fix on import)

KIND = os.environ.get("E24_KIND", "full_nogov_xd2"); T1 = 0.005   # "classical": E20 GENCLS replica (implementation check)
KFILE = os.environ.get("E24_K", os.path.join(ROOT, "results", "e22", "wa_k60_d0.5_w4_K.npy"))
_K = {}


def get_K(name):
    if name == "zero":
        return np.zeros((10, 19))
    if name not in _K:
        _K[name] = np.load(KFILE if name == "wa" else name)
    return _K[name]


def _pert(t, system):
    st = system._wa
    g = sim.syn_model(system); x = system.dae.x
    d = np.asarray(x[g.delta.a], float); om = np.asarray(x[g.omega.a], float)
    if st["rel0"] is None:
        st["rel0"] = d[1:] - d[0]
    e = np.concatenate([(d[1:] - d[0]) - st["rel0"], 60.0 * (om - 1.0)])
    u = st["K"] @ e
    system.TGOV1N.paux0.v[st["pos"]] = -u
    st["n_upd"] += 1
    a = float(np.abs(u).max()); st["max_abs_Ke"] = max(st["max_abs_Ke"], a)
    st["n_sat"] += int(np.any(np.abs(st["coff"] * 60.0 * (om - 1.0) + u) > st["umax"]))


def make(bus, tcl, K):
    droop = sim.droop_spec(KIND, T1)
    ss = sim.make(KIND, bus, tcl, droop)
    assert [int(b) for b in sim.syn_model(ss).bus.v] == list(range(30, 40)), ss.GENROU.bus.v
    gov = list(ss.TGOV1N.idx.v)
    pos = np.array([gov.index(f"DROOP_{i+1}") for i in range(10)])
    ss._wa = dict(K=np.asarray(K, float), pos=pos, rel0=None, n_upd=0, max_abs_Ke=0.0, n_sat=0,
                  coff=droop["coff"], umax=droop["umax"])
    ss.TDS.callpert = _pert
    return ss


def trial(bus, tcl, kname):
    ss = make(bus, tcl, get_K(kname))
    r = sim.run(ss)
    j = sim.judge(r)
    j["wall_s"] = round(r.get("wall", 0.0), 2)
    st = ss._wa
    j.update(n_updates=st["n_upd"], max_abs_Ke_pu=st["max_abs_Ke"], n_steps_total_sat=st["n_sat"])
    return j


def bisect_cct(bus, kname, hi=1.0, tol=2e-3, known=()):
    """Same bisection as experiments/e20/sim.bisect_cct (bracket from known points, [0, 1 s], 2 ms), with trial()."""
    log = list(known)
    stab = [t for t, s in known if s]; unst = [t for t, s in known if not s]
    if not any(abs(t - hi) < 1e-12 for t, _ in known):
        jh = trial(bus, hi, kname); log.append((hi, jh["stable"]))
        (stab if jh["stable"] else unst).append(hi)
    if hi in stab and not unst:
        return hi, True, log
    lo_t = max([0.0] + [t for t in stab if t < min(unst)]); hi_t = min(unst)
    while hi_t - lo_t > tol:
        mid = round(0.5 * (lo_t + hi_t), 4)
        j = trial(bus, mid, kname); log.append((mid, j["stable"]))
        if j["stable"]:
            lo_t = mid
        else:
            hi_t = mid
    nonmono = any(s and t > hi_t for t, s in log) or any((not s) and t < lo_t for t, s in log)
    return lo_t, False, log + [("non_monotone", bool(nonmono))]


if __name__ == "__main__":
    bus = int(sys.argv[1]); tcl = float(sys.argv[2]); kname = sys.argv[3] if len(sys.argv) > 3 else "wa"
    t0 = time.time(); print(trial(bus, tcl, kname), round(time.time() - t0, 1))
