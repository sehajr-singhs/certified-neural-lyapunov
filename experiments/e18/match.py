"""E18 step 2: compare the rebuilt reduction with upstream/IEEE_39bus_Kron.mat entry by entry. Writes results/e18/match.json."""
import json, os, sys
import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "src"))
import ne39
from data import load_system

R = ne39.Reducer(); p = R.params(); s = load_system()
up = sio.loadmat(os.path.join(ROOT, "upstream", "IEEE_39bus_Kron.mat"))["Kron_39bus"][0, 0]


def cmp(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    nz = np.abs(b) > 0
    return dict(max_abs_err=float(np.abs(a - b).max()),
                max_rel_err_entrywise=float((np.abs(a - b)[nz] / np.abs(b)[nz]).max()) if nz.any() else None,
                max_err_over_max_abs=float(np.abs(a - b).max() / np.abs(b).max()))


pf = R.pf; c = R.case
out = dict(
    power_flow=dict(newton_iters=pf["iters"], max_mismatch_pu=pf["max_mismatch"],
                    max_abs_Vm_diff_vs_case_file=float(np.abs(pf["Vm"] - c["bus"][:, 7]).max()),
                    max_abs_Va_diff_deg_vs_case_file=float(np.abs(np.degrees(pf["Va"]) - c["bus"][:, 8]).max()),
                    max_abs_gen_P_diff_MW_vs_case_file=float(np.abs(pf["gen"][:, 1] - c["gen"][:, 1]).max()),
                    max_abs_gen_Q_diff_MVAr_vs_case_file=float(np.abs(pf["gen"][:, 2] - c["gen"][:, 2]).max())),
    K=cmp(p["K"], up["K"]), gamma=cmp(p["gamma"], up["gamma"]), A_Pm=cmp(p["A"], np.asarray(up["A"]).ravel()),
    F=cmp(p["F"], s["F"]), G=cmp(p["G"], s["G"]), Pm_vs_data_py=cmp(p["Pm"], s["Pm"]),
    H=cmp(R.H, np.asarray(up["H"]).ravel()), D=cmp(R.Dmp, np.asarray(up["D"]).ravel()),
    omega_R_abs_err=float(abs(ne39.OMEGA_R - float(np.asarray(up["omega_R"]).ravel()[0]))),
    M_vs_data_py=cmp(R.M(), s["M"]),
    E_abs=np.abs(R.E).tolist(), delta0_rad=R.delta0().tolist(),
    conventions=dict(baseMVA=c["baseMVA"], generator_order="MATPOWER gen order, buses 30..39; gen 10 = bus 39 (H=500)",
                     load_model="constant impedance at the power-flow voltage, including the loads at gen buses 31 and 39",
                     E="E = (V + Q x'_d/V + j P x'_d/V) e^{j phi} from the solved flow, |E| frozen"),
)
# pre-fault equilibrium check: delta = angle(E), omega = 0 must zero the swing residual (droop term vanishes at omega 0)
d = R.delta0(); dij = d[:, None] - d[None, :]; n = len(d)
Pe = (p["F"] * np.sin(dij)).sum(1) + (p["G"] * (np.cos(dij) - np.eye(n))).sum(1)
out["prefault_eq_residual_at_pf_angles"] = float(np.abs(p["Pm"] - Pe).max())
os.makedirs(os.path.join(ROOT, "results", "e18"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "e18", "match.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("E_abs", "delta0_rad")}, indent=1))
