"""E18 step 1: rebuild the Kron-reduced NE39 classical swing model from public data.

Sources (full citations in results/e18/SOURCES.md):
  network, loads, generator dispatch, voltage setpoints: MATPOWER data/case39.m (copied verbatim to data/case39.m)
  transient reactances x'_d, inertia H, damping D (100 MVA system base): Pai, Energy Function Analysis for Power System
  Stability (1989), as transcribed in test_system_10gen.m of the pg-sync-models toolbox (Nishikawa and Motter 2015),
  which is the toolbox upstream names as the source of IEEE_39bus_Kron.mat.

Model (same steps as the EN model of Nishikawa and Motter, NJP 17 015012, 2015):
  1. AC power flow (Newton-Raphson, MATPOWER bus types and makeYbus branch model, no Q limits, as MATPOWER runpf).
  2. Loads become constant shunt admittances y = (Pd - j Qd) / V^2 at the power-flow voltage.
  3. Each generator gets an internal bus behind j x'_d with EMF E = (V + Q x'_d / V + j P x'_d / V) e^{j phi}.
  4. Kron-reduce the (internal + network) admittance matrix to the 10 internal buses: Y_EN.
  5. K = |E_i||E_j||Y_EN,ij|, gamma = angle(Y_EN) - pi/2, A = P_g - |E|^2 Re(Y_EN,ii).
  The swing model form of src/data.py then follows: F = K cos(gamma) = |E_i||E_j| B_ij, G = -K sin(gamma) = |E_i||E_j| G_ij,
  Pm = A, M = 2 H / omega_R * 2 pi.

Generator order is MATPOWER gen order: buses 30, 31, ..., 39 (generator 10 = bus 39, the H = 500 equivalent).
"""
import os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.join(HERE, "data", "case39.m")

# Pai (1989) classical-model data on the 100 MVA base, as in pg-sync-models test_system_10gen.m (x'_d, H, D)
GEN_DYN = np.array([
    [0.0310, 42.0, 50], [0.0697, 30.3, 50], [0.0531, 35.3, 50], [0.0436, 28.6, 50], [0.1320, 26.0, 50],
    [0.0500, 34.8, 50], [0.0490, 26.4, 50], [0.0570, 24.3, 50], [0.0570, 34.5, 50], [0.0060, 500.0, 50]])
OMEGA_R = 2 * np.pi * 60.0


def _block(txt, name):
    m = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", txt, re.S)
    rows = []
    for line in m.group(1).split("\n"):
        line = line.split("%")[0].strip().rstrip(";")
        if line:
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def load_case(path=CASE):
    txt = open(path).read()
    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", txt).group(1))
    return dict(baseMVA=base, bus=_block(txt, "bus"), gen=_block(txt, "gen"), branch=_block(txt, "branch"))


def make_ybus(case, in_service=None):
    """MATPOWER makeYbus (pi model, off-nominal tap on the from side, phase shift). in_service: bool mask over branches."""
    bus, br, base = case["bus"], case["branch"], case["baseMVA"]
    nb = bus.shape[0]
    idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    on = br[:, 10] > 0 if in_service is None else (np.asarray(in_service, bool) & (br[:, 10] > 0))
    Y = np.zeros((nb, nb), complex)
    for k in np.nonzero(on)[0]:
        f, t = idx[int(br[k, 0])], idx[int(br[k, 1])]
        r, x, b = br[k, 2], br[k, 3], br[k, 4]
        tap = br[k, 8] if br[k, 8] != 0 else 1.0
        tap = tap * np.exp(1j * np.pi / 180 * br[k, 9])
        ys = 1 / (r + 1j * x); ytt = ys + 1j * b / 2
        Y[f, f] += ytt / (tap * np.conj(tap)); Y[t, t] += ytt
        Y[f, t] += -ys / np.conj(tap); Y[t, f] += -ys / tap
    Y[np.arange(nb), np.arange(nb)] += (bus[:, 4] + 1j * bus[:, 5]) / base
    return Y


def power_flow(case, tol=1e-12, maxit=30):
    """Newton-Raphson AC power flow in polar form, flat start, MATPOWER semantics (gen Vg sets PV and slack magnitudes)."""
    bus, gen, base = case["bus"], case["gen"], case["baseMVA"]
    nb = bus.shape[0]; idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    Y = make_ybus(case)
    typ = bus[:, 1].astype(int)
    gi = np.array([idx[int(b)] for b in gen[:, 0]])
    Vm = np.ones(nb); Va = np.zeros(nb)
    Vm[gi] = gen[:, 5]
    Sg = np.zeros(nb, complex); np.add.at(Sg, gi, (gen[:, 1] + 1j * gen[:, 2]) / base)
    Sd = (bus[:, 2] + 1j * bus[:, 3]) / base
    Ssp = Sg - Sd
    pv = np.nonzero(typ == 2)[0]; pq = np.nonzero(typ == 1)[0]; ref = np.nonzero(typ == 3)[0]
    pvpq = np.concatenate([pv, pq])
    it = 0
    for it in range(maxit):
        V = Vm * np.exp(1j * Va)
        mis = V * np.conj(Y @ V) - Ssp
        Fv = np.concatenate([mis.real[pvpq], mis.imag[pq]])
        if np.abs(Fv).max() < tol:
            break
        # MATPOWER dSbus_dV
        Ib = Y @ V; dV = np.diag(V); dI = np.diag(Ib); dVn = np.diag(V / np.abs(V))
        dS_dVa = 1j * dV @ np.conj(dI - Y @ dV)
        dS_dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
        J = np.block([[dS_dVa.real[np.ix_(pvpq, pvpq)], dS_dVm.real[np.ix_(pvpq, pq)]],
                      [dS_dVa.imag[np.ix_(pq, pvpq)], dS_dVm.imag[np.ix_(pq, pq)]]])
        dx = -np.linalg.solve(J, Fv)
        Va[pvpq] += dx[:len(pvpq)]; Vm[pq] += dx[len(pvpq):]
    V = Vm * np.exp(1j * Va)
    S = V * np.conj(Y @ V) + Sd          # generation needed at each bus
    gen_out = gen.copy()
    # reassign: slack P and Q, PV Q (one generator per bus in case39)
    for g, b in enumerate(gi):
        if typ[b] == 3:
            gen_out[g, 1] = S[b].real * base
        if typ[b] in (2, 3):
            gen_out[g, 2] = S[b].imag * base
    mis = V * np.conj(Y @ V) - Ssp
    return dict(Vm=Vm, Va=Va, gen=gen_out, iters=it, max_mismatch=float(np.abs(np.concatenate(
        [mis.real[pvpq], mis.imag[pq]])).max()), bus_index=idx, gen_bus_idx=gi)


class Reducer:
    """Holds the base power flow, the load admittances and the internal EMFs; Kron-reduces any modified network."""

    def __init__(self, case=None, gen_dyn=GEN_DYN):
        self.case = load_case() if case is None else case
        self.pf = power_flow(self.case)
        c, pf = self.case, self.pf
        base = c["baseMVA"]; bus = c["bus"]
        self.nb = bus.shape[0]; self.ng = c["gen"].shape[0]
        self.xd = gen_dyn[:, 0].copy(); self.H = gen_dyn[:, 1].copy(); self.Dmp = gen_dyn[:, 2].copy()
        gi = pf["gen_bus_idx"]; self.gi = gi
        Pg = pf["gen"][:, 1] / base; Qg = pf["gen"][:, 2] / base
        V = pf["Vm"][gi]; phi = pf["Va"][gi]
        self.Pg = Pg; self.Qg = Qg
        self.E = ((V + Qg * self.xd / V) + 1j * (Pg * self.xd / V)) * np.exp(1j * phi)
        self.yload = (bus[:, 2] - 1j * bus[:, 3]) / base / pf["Vm"] ** 2
        self.nbr = c["branch"].shape[0]

    def y_en(self, in_service=None, fault_bus=None):
        """Reduced 10x10 admittance. fault_bus: MATPOWER bus number held at zero voltage (bolted 3-phase fault)."""
        Y0 = make_ybus(self.case, in_service)
        Yrr = Y0 + np.diag(self.yload)
        yd = 1 / (1j * self.xd)
        np.add.at(Yrr, (self.gi, self.gi), yd)
        Ynr = np.zeros((self.ng, self.nb), complex); Ynr[np.arange(self.ng), self.gi] = -yd
        Ynn = np.diag(yd)
        keep = np.ones(self.nb, bool)
        if fault_bus is not None:
            keep[self.pf["bus_index"][int(fault_bus)]] = False
        Yk = Yrr[np.ix_(keep, keep)]; Nk = Ynr[:, keep]
        return Ynn - Nk @ np.linalg.solve(Yk, Nk.T)

    def params(self, in_service=None, fault_bus=None):
        """(K, gamma, A) and the swing form (F, G, Pm) for a network state, with the EMFs frozen at the base flow."""
        Yen = self.y_en(in_service, fault_bus)
        aE = np.abs(self.E)
        K = np.outer(aE, aE) * np.abs(Yen)
        gamma = np.angle(Yen) - np.pi / 2
        A = self.Pg - aE ** 2 * Yen.diagonal().real
        F = np.outer(aE, aE) * Yen.imag          # = K cos(gamma)
        G = np.outer(aE, aE) * Yen.real          # = -K sin(gamma)
        return dict(K=K, gamma=gamma, A=A, F=F, G=G, Pm=A.copy(), Y_EN=Yen)

    def delta0(self):
        return np.angle(self.E)

    def M(self):
        return self.H * 2.0 / OMEGA_R * 2.0 * np.pi
