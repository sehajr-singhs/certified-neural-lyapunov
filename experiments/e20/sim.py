"""E20: one ANDES fault simulation and the synchrony criterion.

Criterion (fixed before any result was seen, applied to every run in E20):
  stable  <=> (a) the time-domain simulation reaches t = T_END without a solver failure, and
              (b) max over t in [0, T_END] of max_{i,j} |delta_i - delta_j| < 180 deg (rotor angles of the 10 machines), and
              (c) in the last 1 s, max_i |omega_i - omega_coi| < 1e-3 pu (0.06 Hz): relative speeds have settled.
  T_END = 21 s (fault applied at t = 1 s, so 20 s after fault inception).
  omega_coi is the inertia-weighted mean speed. Also reported: |omega_coi - 1| at the end, so a common frequency offset
  (governors) is visible but does not count as loss of synchronism.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build as B

T_ON = 1.0
T_END = float(os.environ.get("E20_TEND", "21.0"))
DT = float(os.environ.get("E20_DT", str(1 / 120)))
ANG_LIM = np.radians(float(os.environ.get("E20_ANGLIM", "180")))   # E20_ANGLIM=1e9: settle-only criterion (c)
W_TOL = 1e-3
V_SPURIOUS = 1e-2

# ANDES Fault restores only the pre-fault voltage MAGNITUDES (and other algebraic variables) at clearance, not the bus
# angles. After a long fault the rotors have moved, and Newton can then converge to a spurious post-clearance solution
# with a bus voltage at exactly 0 (in polar form V_k = 0 satisfies bus k's own equations, and the rest of the network then
# sees bus k as grounded). Found on bus 29, tcl 0.34 s (bus 29 stayed at 0; with only an angle shift, bus 38 fell to 0).
# Fix: at clearance, set every bus voltage (magnitude and angle) to the classical-network prediction
#     V = W (E_pre * exp(j (delta_now - delta_pre))),   W = Yrr^-1 Yrn  (loads as their TDS constant impedances,
#     machines as EMF behind x'_d on the system base), E_pre = least-squares fit of the pre-fault bus voltages.
# This is exact for the classical replica and only a Newton starting point for GENROU. Every run also records the minimum
# bus voltage right after clearance and is flagged (spurious_clear) if any bus is still below V_SPURIOUS.
from andes.models import timer as _timer
_orig_apply, _orig_clear = _timer.Fault.apply_fault, _timer.Fault.clear_fault


def _syn(system):
    return system.GENROU if system.GENROU.n else system.GENCLS


def _W(system):
    nb = system.Bus.n
    Y = np.array(matrix_dense(system.Line.build_ybus()))
    if system.Shunt.n:
        np.add.at(Y, (system.Shunt.a.a, system.Shunt.a.a), system.Shunt.u.v * (system.Shunt.g.v + 1j * system.Shunt.b.v))
    pq = system.PQ
    v0 = system.dae.y[pq.v.a] if not hasattr(system, "_pq_v0") else system._pq_v0
    np.add.at(Y, (pq.a.a, pq.a.a), pq.u.v * (pq.p0.v - 1j * pq.q0.v) / np.maximum(v0, 1e-6) ** 2)
    g = _syn(system); gb = np.asarray(g.a.a); yd = 1 / (1j * np.asarray(g.xd1.v))
    np.add.at(Y, (gb, gb), yd)
    Yrn = np.zeros((nb, g.n), complex); Yrn[gb, np.arange(g.n)] = yd
    return np.linalg.solve(Y, Yrn)


def matrix_dense(sp):
    from kvxopt import matrix
    return np.array(matrix(sp))


def _apply(self, is_time):
    sysm = self.system
    if not hasattr(sysm, "_pq_v0"):
        sysm._pq_v0 = np.array(sysm.dae.y[sysm.PQ.v.a])     # pre-fault load-bus voltages (TDS constant-Z base)
    act = _orig_apply(self, is_time)
    if act:
        y = sysm.dae.y; B_ = sysm.Bus
        Vpre = y[B_.v.a] * np.exp(1j * y[B_.a.a])
        g = _syn(sysm)
        self._W = _W(sysm)
        self._E = np.linalg.lstsq(self._W, Vpre, rcond=None)[0]
        self._d0 = np.array(sysm.dae.x[g.delta.a])
    return act


def _clear(self, is_time):
    act = _orig_clear(self, is_time)
    if act and getattr(self, "_W", None) is not None:
        sysm = self.system; B_ = sysm.Bus; g = _syn(sysm)
        V = self._W @ (self._E * np.exp(1j * (sysm.dae.x[g.delta.a] - self._d0)))
        sysm.dae.y[B_.a.a] = np.angle(V); sysm.dae.y[B_.v.a] = np.abs(V)
        _consistent_y(sysm)
    return act


def _alg_newton(sysm, idx, iters):
    dae = sysm.dae
    for _ in range(iters):
        sysm.vars_to_models(); sysm.TDS.fg_update(models=sysm.exist.pflow_tds)
        sysm.j_update(models=sysm.exist.pflow_tds)
        g = np.asarray(dae.g, float)[idx]
        if np.abs(g).max() < 1e-10:
            break
        gy = np.array(matrix_dense(dae.gy))[np.ix_(idx, idx)]
        dae.y[idx] -= np.linalg.solve(gy, g)
    sysm.vars_to_models(); sysm.TDS.fg_update(models=sysm.exist.pflow_tds)
    return float(np.abs(np.asarray(dae.g, float)).max())


def _consistent_y(sysm):
    """With the states fixed and the bus voltages at the network prediction: (1) Newton on the non-bus algebraic
    variables only (machine currents, fluxes, controller outputs), then (2) Newton on all algebraic variables, kept only
    if no bus voltage collapses below V_SPURIOUS."""
    B_ = sysm.Bus; m = sysm.dae.m
    busv = np.concatenate([np.asarray(B_.a.a), np.asarray(B_.v.a)])
    other = np.setdiff1d(np.arange(m), busv)
    try:
        _alg_newton(sysm, other, 8)
        y1 = sysm.dae.y.copy()
        _alg_newton(sysm, np.arange(m), 15)
        if sysm.dae.y[B_.v.a].min() < V_SPURIOUS or not np.isfinite(sysm.dae.y).all():
            sysm.dae.y[:] = y1; sysm.vars_to_models()
    except Exception:
        pass


if os.environ.get("E20_NOFIX", "0") != "1":       # E20_NOFIX=1: stock ANDES clearance (to document the failure)
    _timer.Fault.apply_fault = _apply
    _timer.Fault.clear_fault = _clear


def make(kind, bus=None, tcl=None, droop=None, shipped_toggle_off=True):
    if kind == "shipped":
        ss = B.load_shipped()
    else:
        ss = B.load_base()
        if kind == "classical":
            B.add_classical(ss)
        elif kind == "full":
            B.add_full_dynamics(ss)
        elif kind == "full_nogov":
            B.add_full_dynamics(ss, gov=False)
        elif kind == "full_xd2":
            B.add_full_dynamics(ss, xd2_frac=0.75)
        elif kind == "full_xd2_06":
            B.add_full_dynamics(ss, xd2_frac=0.6)
        elif kind == "full_nogov_xd2":
            B.add_full_dynamics(ss, gov=False, xd2_frac=0.75)
        else:
            raise ValueError(kind)
    if droop is not None:
        B.add_droop(ss, **droop)
    if bus is not None:
        B.add_fault(ss, bus, T_ON, T_ON + tcl)
    ss.setup()
    if kind == "shipped" and shipped_toggle_off:
        ss.Toggle.u.v[:] = 0
    return ss


def syn_model(ss):
    return ss.GENROU if ss.GENROU.n else ss.GENCLS


def run(ss, t_end=T_END, dt=DT):
    ss.PFlow.run()
    if not ss.PFlow.converged:
        return dict(ok=False, reason="pflow")
    ss.TDS.config.tf = t_end
    ss.TDS.config.tstep = dt
    ss.TDS.config.no_tqdm = 1
    # ANDES stops the run once max_ij |delta_i - delta_j| > limit: criterion (b), early. For the settle-only variant the
    # run is stopped only past 3600 deg (pole slipping many times, it can no longer settle).
    ss.TDS.config.criteria = 1
    ss.TDS.config.ddelta_limit = min(float(np.degrees(ANG_LIM)), 3600.0)
    t0 = time.time()
    ss.TDS.init()
    g = syn_model(ss)
    init_ok = bool(np.isfinite(ss.dae.x).all())
    ss.TDS.run()
    ts = ss.dae.ts
    t = np.asarray(ts.t)
    x = np.asarray(ts.x)
    d = x[:, g.delta.a]; w = x[:, g.omega.a]
    M = g.M.v
    vpost = None; persist = False
    if ss.Fault.n:
        tc = float(ss.Fault.tc.v[0]); y = np.asarray(ts.y)
        k = int(np.searchsorted(t, tc + 1e-9))
        if k < len(t):
            vpost = float(np.min(y[k, ss.Bus.v.a]))
            # persistent collapse: some bus at |V| < 1e-3 for >= 5 consecutive stored steps after clearance (the
            # spurious polar-form solution; a genuine pole slip passes through low voltage only momentarily)
            low = (np.abs(y[k:, ss.Bus.v.a]) < 1e-3)
            run_ = np.zeros(low.shape[1], int); best = 0
            for row in low:
                run_ = np.where(row, run_ + 1, 0); best = max(best, int(run_.max()))
            persist = best >= 5
    return dict(ok=True, v_faultbus_post=vpost, v_collapse_persistent=persist, init_ok=init_ok, t=t, delta=d, omega=w, M=M, wall=time.time() - t0,
                t_reached=float(t[-1]), busted=bool(getattr(ss.TDS, "busted", False)))


def judge(r, t_end=T_END):
    if not r.get("ok"):
        return dict(stable=False, reason=r.get("reason", "fail"))
    t, d, w, M = r["t"], r["delta"], r["omega"], r["M"]
    reached = r["t_reached"] >= t_end - 1e-6
    finite = bool(np.isfinite(d).all() and np.isfinite(w).all())
    spread = (d.max(1) - d.min(1)) if finite else np.array([np.inf])
    max_spread = float(np.nanmax(spread))
    wcoi = (w * M).sum(1) / M.sum()
    last = t >= t[-1] - 1.0
    rel = float(np.abs(w[last] - wcoi[last, None]).max()) if finite else np.inf
    st = bool(reached and finite and max_spread < ANG_LIM and rel < W_TOL)
    # back at the pre-fault equilibrium (no pole slip): final relative angles within 5 deg of the initial ones
    rel_dev = float(np.degrees(np.abs((d[-1, 1:] - d[-1, 0]) - (d[0, 1:] - d[0, 0])).max())) if finite else np.inf
    if ANG_LIM > np.radians(1000):     # settle-only variant: also require return to the same equilibrium
        st = bool(st and rel_dev < 5.0)
    fail_mode = None if st else ("angle>180" if max_spread >= ANG_LIM else
                                 ("solver_stop" if not reached or not finite else "not_settled"))
    return dict(stable=st, fail_mode=fail_mode, reached=bool(reached), max_spread_deg=float(np.degrees(max_spread)),
                rel_speed_last_pu=rel, coi_dev_end_pu=float(abs(wcoi[-1] - 1)) if finite else None,
                angle_ok=bool(max_spread < ANG_LIM), settled=bool(rel < W_TOL), final_relangle_dev_deg=rel_dev,
                pre_spread_deg=float(np.degrees(spread[0])) if finite else None, t_reached=r["t_reached"],
                v_faultbus_post=r.get("v_faultbus_post"),
                spurious_clear=bool((r.get("v_faultbus_post") is not None and abs(r["v_faultbus_post"]) < V_SPURIOUS)
                                    or r.get("v_collapse_persistent", False)))


def trial(kind, bus, tcl, droop=None):
    ss = make(kind, bus, tcl, droop)
    r = run(ss)
    j = judge(r)
    j["wall_s"] = round(r.get("wall", 0.0), 2)
    return j


if __name__ == "__main__":
    kind = sys.argv[1]; bus = int(sys.argv[2]); tcl = float(sys.argv[3])
    print(trial(kind, bus, tcl))


_PM0 = {}


def pm0_for(kind):
    """Steady mechanical power per machine (100 MVA base) of the unfaulted system, from TDS initialisation."""
    if kind not in _PM0:
        ss = make(kind)
        ss.PFlow.run(); ss.TDS.config.no_tqdm = 1; ss.TDS.init()
        _PM0[kind] = np.asarray(syn_model(ss).tm.v, float).copy()
    return _PM0[kind]


def droop_spec(kind, T1):
    """Our droop (src/data.py linear_coff, max_action) as TGOV1N on the given system (see build.add_droop)."""
    sys.path.insert(0, os.path.join(B.ROOT, "src"))
    from data import load_system
    s = load_system()
    pref = "GENROU" if kind.startswith("full") else "GENCLS"
    Sn = np.full(10, 1000.0 if kind.startswith("full") else 100.0)
    return dict(syn_prefix=pref, coff=np.asarray(s["linear_coff"], float).reshape(-1),
                umax=np.asarray(s["max_action"], float).reshape(-1), pm0=pm0_for(kind), Sn=Sn, T1=T1)


def bisect_cct(kind, bus, droop=None, hi=1.0, tol=2e-3, known=()):
    """Largest stable clearing time in [0, hi] by bisection (assumes one stable/unstable switch).
    known: (tcl, stable) pairs already simulated, used to narrow the bracket.
    Returns (cct, capped, log). capped = True if clearing at hi is still stable."""
    log = list(known)
    stab = [t for t, s in known if s]; unst = [t for t, s in known if not s]
    if not any(abs(t - hi) < 1e-12 for t, _ in known):
        jh = trial(kind, bus, hi, droop); log.append((hi, jh["stable"]))
        (stab if jh["stable"] else unst).append(hi)
    if hi in stab and not unst:
        return hi, True, log
    lo_t = max([0.0] + [t for t in stab if t < min(unst)]); hi_t = min(unst)
    while hi_t - lo_t > tol:
        mid = round(0.5 * (lo_t + hi_t), 4)
        j = trial(kind, bus, mid, droop); log.append((mid, j["stable"]))
        if j["stable"]:
            lo_t = mid
        else:
            hi_t = mid
    nonmono = any(s and t > hi_t for t, s in log) or any((not s) and t < lo_t for t, s in log)
    return lo_t, False, log + [("non_monotone", bool(nonmono))]
