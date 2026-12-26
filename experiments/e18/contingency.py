"""E18 step 3: contingency builder for the rebuilt NE39 reduction, in the (M, Pm, F, G) swing form of src/data.py.

    build(contingency) -> dict with fault-on (F, G, Pm) and post-fault (F, G, Pm, equilibrium) matrices.

contingency is one of
    {"kind": "bus_fault", "bus": b}                         bolted 3-phase fault at MATPOWER bus b (1..39), cleared with no
                                                            topology change: post-fault network = pre-fault network
    {"kind": "line_trip", "branch": k, "end": "from"|"to"}   bolted 3-phase fault at the chosen end bus of branch k (0-based
                                                            row of mpc.branch), cleared by opening branch k

Modelling choices (classical model, stated plainly):
  * a bolted fault holds the faulted bus at V = 0, so in the Kron reduction that bus is grounded (row and column removed
    before eliminating the network). A fault "near a line end" is modelled as the fault at that end bus, the standard
    textbook simplification (the line is still in service while the fault is on).
  * |E_i| and the load admittances stay at their pre-fault power-flow values in every phase (constant-impedance loads,
    constant EMF behind x'_d). Mechanical power P_g stays at the pre-fault dispatch.
  * In the src/data.py form the self term |E_i|^2 G_ii is folded into Pm (Pm_i = A_i = P_g,i - |E_i|^2 G_ii), so Pm CHANGES
    whenever the network changes. Both fault-on Pm and post-fault Pm are returned and must be used with their F, G.
    (experiments/e16/cct.py kept the pre-fault Pm during its internal-bus fault; this builder does not.)
  * post-fault equilibrium: zero of Pm - sat(c * om) - Pe(delta) with delta_1 fixed at its pre-fault value and one common
    frequency om (the same equations as lure_q.equilibrium), solved by damped Newton with the exact Jacobian from the
    pre-fault equilibrium. It is accepted if the residual is below 1e-12 and the network is not split into islands that
    each hold generators (no common-frequency equilibrium exists then). Small-signal stability of the accepted point is
    reported (largest real part of the 19x19 Jacobian in the e coordinates of lure_q, droop slope 0 where saturated).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "src"))
import ne39
from data import load_system

_S = load_system()
COFF = np.asarray(_S["linear_coff"], float).reshape(-1)
UMAX = np.asarray(_S["max_action"], float).reshape(-1)
RED = ne39.Reducer()
N = RED.ng
M = RED.M()
BASE = RED.params()
D0 = RED.delta0()            # pre-fault equilibrium angles (omega = 0 there, residual in match.json)
BR = RED.case["branch"]
BUSIDX = RED.pf["bus_index"]


def pe(d, F, G):
    dij = d[:, None] - d[None, :]
    return (F * np.sin(dij)).sum(1) + (G * (np.cos(dij) - np.eye(len(d)))).sum(1)


def dpe(d, F, G):
    """Jacobian dPe_i / d delta_j."""
    dij = d[:, None] - d[None, :]
    Jo = F * np.cos(dij) - G * np.sin(dij)
    np.fill_diagonal(Jo, 0.0)
    return np.diag(Jo.sum(1)) - Jo


def islands(in_service):
    """Connected components of the bus graph; returns list of sets of MATPOWER bus numbers."""
    nb = RED.nb; parent = list(range(nb))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for k in np.nonzero(in_service)[0]:
        a, b = find(BUSIDX[int(BR[k, 0])]), find(BUSIDX[int(BR[k, 1])])
        parent[a] = b
    comp = {}
    for i in range(nb):
        comp.setdefault(find(i), set()).add(int(RED.case["bus"][i, 0]))
    return list(comp.values())


def equilibrium(F, G, Pm, d_init=None, tol=1e-12, maxit=100):
    d1 = D0[0]
    z = np.concatenate([(D0 if d_init is None else d_init)[1:], [0.0]])

    def res(z):
        d = np.concatenate([[d1], z[:N - 1]]); om = z[N - 1]
        return Pm - np.clip(COFF * om, -UMAX, UMAX) - pe(d, F, G)

    r = res(z); it = 0
    for it in range(maxit):
        if np.abs(r).max() < tol: break
        d = np.concatenate([[d1], z[:N - 1]]); om = z[N - 1]
        J = np.zeros((N, N))
        J[:, :N - 1] = -dpe(d, F, G)[:, 1:]
        J[:, N - 1] = -np.where(np.abs(COFF * om) < UMAX, COFF, 0.0)
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return None
        a = 1.0
        while a > 1e-6:
            zn = z + a * step; rn = res(zn)
            if np.abs(rn).max() < np.abs(r).max() * (1 - 1e-4 * a) or np.abs(rn).max() < tol:
                break
            a /= 2
        z, r = zn, rn
    d = np.concatenate([[d1], z[:N - 1]]); om = float(z[N - 1])
    return dict(delta=d, om0=om, residual=float(np.abs(r).max()), newton_iters=it, converged=bool(np.abs(r).max() < tol))


def small_signal(F, G, d, om):
    """Largest real eigenvalue of the linearization in e = [r_2..r_10, w_1..w_10] (lure_q coordinates)."""
    k = 2 * N - 1; A = np.zeros((k, k)); Jp = dpe(d, F, G)
    for i in range(1, N):
        A[i - 1, N - 1 + i] = 2 * np.pi; A[i - 1, N - 1] = -2 * np.pi
    slope = np.where(np.abs(COFF * om) < UMAX, COFF, 0.0)
    for i in range(N):
        A[N - 1 + i, :N - 1] = -Jp[i, 1:] / M[i]      # r_j = delta_j - delta_1 shifts, delta_1 drops out of Pe
        A[N - 1 + i, N - 1 + i] = -slope[i] / M[i]
    return float(np.linalg.eigvals(A).real.max())


def build(cont):
    allon = np.ones(len(BR), bool)
    if cont["kind"] == "bus_fault":
        fb = int(cont["bus"]); post_on = allon
    elif cont["kind"] == "line_trip":
        k = int(cont["branch"]); fb = int(BR[k, 0] if cont.get("end", "from") == "from" else BR[k, 1])
        post_on = allon.copy(); post_on[k] = False
    else:
        raise ValueError(cont)
    fo = RED.params(allon, fault_bus=fb)
    out = dict(contingency=dict(cont), fault_bus=fb, M=M.copy(),
               fault_on=dict(F=fo["F"], G=fo["G"], Pm=fo["Pm"]),
               prefault=dict(F=BASE["F"], G=BASE["G"], Pm=BASE["Pm"], delta=D0.copy(), om0=0.0))
    isl = islands(post_on)
    gen_buses = set(int(b) for b in RED.case["gen"][:, 0])
    gen_islands = [c for c in isl if c & gen_buses]
    split = len(gen_islands) > 1
    out["islands"] = [sorted(c) for c in isl] if len(isl) > 1 else None
    if split:
        out["post_fault"] = None; out["status"] = "islanded: generators split, no common-frequency equilibrium"
        return out
    try:
        po = RED.params(post_on)
    except np.linalg.LinAlgError:
        out["post_fault"] = None; out["status"] = "singular post-fault network"
        return out
    eq = equilibrium(po["F"], po["G"], po["Pm"])
    if eq is None or not eq["converged"]:
        out["post_fault"] = None; out["status"] = "Newton did not converge"
        out["newton"] = None if eq is None else dict(residual=eq["residual"], iters=eq["newton_iters"])
        return out
    eq["max_real_eig"] = small_signal(po["F"], po["G"], eq["delta"], eq["om0"])
    out["post_fault"] = dict(F=po["F"], G=po["G"], Pm=po["Pm"], **eq)
    out["status"] = "ok"
    return out


def all_line_trips():
    return [dict(kind="line_trip", branch=k, end=e) for k in range(len(BR)) for e in ("from", "to")]


if __name__ == "__main__":
    rows = []
    # (a) bus faults at all 39 buses: post-fault = pre-fault network, so the equilibrium must be the pre-fault one
    for b in RED.case["bus"][:, 0].astype(int):
        r = build(dict(kind="bus_fault", bus=int(b))); pf_ = r["post_fault"]
        rows.append(dict(kind="bus_fault", bus=int(b), status=r["status"], eq_residual=pf_["residual"],
                         newton_iters=pf_["newton_iters"], om0=pf_["om0"],
                         max_abs_delta_shift_from_prefault=float(np.abs(pf_["delta"] - D0).max()),
                         max_real_eig=pf_["max_real_eig"],
                         faulton_Pm_change_max_abs=float(np.abs(r["fault_on"]["Pm"] - BASE["Pm"]).max())))
    lines = []
    for k in range(len(BR)):
        r = build(dict(kind="line_trip", branch=k, end="from")); pf_ = r["post_fault"]
        rec = dict(branch=k, from_bus=int(BR[k, 0]), to_bus=int(BR[k, 1]), transformer=bool(BR[k, 8] != 0),
                   status=r["status"], islands=r["islands"])
        if pf_ is not None:
            rec.update(eq_residual=pf_["residual"], newton_iters=pf_["newton_iters"], om0_hz=pf_["om0"],
                       max_real_eig=pf_["max_real_eig"], small_signal_stable=bool(pf_["max_real_eig"] < 0),
                       max_rel_angle_shift_rad=float(np.abs((pf_["delta"] - pf_["delta"][0]) - (D0 - D0[0])).max()),
                       droop_saturated=[int(i + 1) for i in np.nonzero(np.abs(COFF * pf_["om0"]) >= UMAX)[0]])
        lines.append(rec)
        print(json.dumps({kk: rec[kk] for kk in rec if kk != "islands"}), flush=True)
    ok = [l for l in lines if l["status"] == "ok"]
    summ = dict(n_branches=len(BR), n_ok=len(ok), n_ok_small_signal_stable=sum(l["small_signal_stable"] for l in ok),
                ok_branches=[(l["from_bus"], l["to_bus"]) for l in ok],
                failed=[dict(branch=(l["from_bus"], l["to_bus"]), status=l["status"]) for l in lines if l["status"] != "ok"],
                bus_faults_all_ok=all(r["status"] == "ok" for r in rows),
                bus_faults_max_eq_shift=max(r["max_abs_delta_shift_from_prefault"] for r in rows))
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.join(ROOT, "results", "e18"), exist_ok=True)
    json.dump(dict(summary=summ, line_trips=lines, bus_faults=rows),
              open(os.path.join(ROOT, "results", "e18", "contingencies.json"), "w"), indent=1)
