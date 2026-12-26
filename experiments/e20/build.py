"""E20: ANDES builders for the higher-order cross-check of the classical NE39 results.

ANDES: H. Cui, F. Li, K. Tomsovic, "Hybrid symbolic-numeric framework for power system modeling and analysis",
IEEE Trans. Power Systems 36(2), 1373-1384, 2021. Version used: andes 2.0.0 (pip), venv C:/Users/sehaj/.venvs/andes-e20.

Systems built here (all with MATPOWER case39 network unless noted, the same file experiments/e18 uses):
  "classical"  : MATPOWER case39 + GENCLS per generator with OUR data (x'_d, H from experiments/e18/ne39.GEN_DYN, 100 MVA
                 base, D = 0, ra = 0), constant-impedance loads, plus OUR saturating droop realized as a TGOV1N with a fast
                 lag (see add_droop). This is a replica of the e16/e18 classical model inside ANDES.
  "full"       : MATPOWER case39 + the dynamic data shipped in andes/cases/ieee39/ieee39_full.xlsx (GENROU, IEEEX1,
                 IEEEST, TGOV1N), attached by generator bus. Machine base Sn = 1000 MVA for every unit (see SN_MODE).
  "shipped"    : andes ieee39_full.xlsx as shipped (its own network data, dispatch, Sn), Toggler disabled.
Loads: ANDES PQ default TDS conversion p2z = q2z = 1 (constant impedance), the same load model as e18.
"""
import os
import numpy as np
import pandas as pd
import andes

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
CASE39 = os.path.join(ROOT, "experiments", "e18", "data", "case39.m")
FULL = andes.get_case("ieee39/ieee39_full.xlsx")
SHEETS = pd.read_excel(FULL, sheet_name=None)
# our classical data (copy of experiments/e18/ne39.GEN_DYN; x'_d, H on 100 MVA, generator buses 30..39)
GEN_DYN = np.array([
    [0.0310, 42.0, 50], [0.0697, 30.3, 50], [0.0531, 35.3, 50], [0.0436, 28.6, 50], [0.1320, 26.0, 50],
    [0.0500, 34.8, 50], [0.0490, 26.4, 50], [0.0570, 24.3, 50], [0.0570, 34.5, 50], [0.0060, 500.0, 50]])
GEN_BUSES = list(range(30, 40))
SN_MODE = os.environ.get("E20_SN", "1000")   # "1000": Sn = 1000 MVA for every GENROU; "shipped": the xlsx Sn values


def _clean(rec):
    out = {}
    for k, v in rec.items():
        if k in ("uid",):
            continue
        if isinstance(v, float) and np.isnan(v):
            continue
        out[k] = v
    return out


def _gen_idx(ss):
    """MATPOWER-loaded static generator idx (PV or Slack) by bus."""
    m = {}
    for mdl in (ss.PV, ss.Slack):
        for idx, bus in zip(mdl.idx.v, mdl.bus.v):
            m[int(bus)] = idx
    return m


OPTS = ["System.numba=1"] if os.environ.get("E20_NUMBA", "1") == "1" else []


def load_base():
    andes.config_logger(40)
    return andes.load(CASE39, setup=False, default_config=True, no_output=True, config_option=OPTS)


def add_full_dynamics(ss, sn_mode=SN_MODE, gov=True, avr=True, pss=True, xd2_frac=None):
    gidx = _gen_idx(ss)
    vn = {int(b): float(v) for b, v in zip(ss.Bus.idx.v, ss.Bus.Vn.v)}
    for rec in SHEETS["GENROU"].to_dict("records"):
        r = _clean(rec); b = int(r["bus"])
        r["gen"] = gidx[b]; r["Vn"] = vn[b]
        if sn_mode == "1000":
            r["Sn"] = 1000.0
        if xd2_frac is not None:
            # sensitivity only: the shipped xd2 (= the PSS/E source reactance) is below xl on 9 of 10 machines, which
            # GENROU flags as atypical; replace by xd2 = xq2 = xd2_frac * x'_d (a value I chose, not from any data set)
            r["xd2"] = r["xq2"] = xd2_frac * float(r["xd1"])
        r.pop("coi", None); r.pop("coi2", None)
        ss.add("GENROU", r)
    if gov:
        for rec in SHEETS["TGOV1N"].to_dict("records"):
            r = _clean(rec); ss.add("TGOV1N", r)
    if avr:
        for rec in SHEETS["IEEEX1"].to_dict("records"):
            ss.add("IEEEX1", _clean(rec))
    if pss and avr:
        for rec in SHEETS["BusFreq"].to_dict("records"):
            ss.add("BusFreq", _clean(rec))
        for rec in SHEETS["IEEEST"].to_dict("records"):
            r = _clean(rec); r.pop("busr", None); ss.add("IEEEST", r)
    return ss


def add_classical(ss):
    gidx = _gen_idx(ss)
    vn = {int(b): float(v) for b, v in zip(ss.Bus.idx.v, ss.Bus.Vn.v)}
    for i, b in enumerate(GEN_BUSES):
        xd1, H, _ = GEN_DYN[i]
        ss.add("GENCLS", dict(idx=f"GENCLS_{i+1}", bus=b, gen=gidx[b], Sn=100.0, Vn=vn[b], fn=60.0,
                              D=0.0, M=2 * H, ra=0.0, xd1=xd1))
    return ss


def add_droop(ss, syn_prefix, coff, umax, pm0, Sn, T1=0.005, keep_existing=False):
    """Our droop u_i = sat(coff_i * w_i[Hz]) (pu on 100 MVA), realized as TGOV1N:
        valve = clip(pm0 - (omega - 1)/R, VMIN, VMAX) after a lag T1, T2 = T3 (no lead-lag), Dt = 0,
        1/R on 100 MVA = coff * 60  ->  R (machine base Sn) = Sn / (100 * 60 * coff),
        VMAX/VMIN (machine base) = (pm0 +- umax) * 100 / Sn.
    pm0: steady mechanical power per machine on 100 MVA (from an initialised run). The lag T1 is the only
    difference from our instantaneous droop."""
    for i in range(10):
        ss.add("TGOV1N", dict(idx=f"DROOP_{i+1}", syn=f"{syn_prefix}_{i+1}", wref0=1.0,
                              R=Sn[i] / (100.0 * 60.0 * coff[i]),
                              VMAX=(pm0[i] + umax[i]) * 100.0 / Sn[i], VMIN=(pm0[i] - umax[i]) * 100.0 / Sn[i],
                              T1=T1, T2=1.0, T3=1.0, Dt=0.0))
    return ss


def add_fault(ss, bus, t_on, t_clear, xf=1e-4, rf=0.0):
    ss.add("Fault", dict(idx="F1", bus=bus, tf=t_on, tc=t_clear, xf=xf, rf=rf))
    return ss


def load_shipped():
    andes.config_logger(40)
    ss = andes.load(FULL, setup=False, default_config=True, no_output=True, config_option=OPTS)
    return ss
