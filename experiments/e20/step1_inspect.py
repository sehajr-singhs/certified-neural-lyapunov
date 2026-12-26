"""E20 step 1: record what ANDES ships for IEEE 39-bus and how it compares with our classical data.
Writes results/e20/andes_models.json. Every number is read from ANDES or from the case files."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import andes
import build as B

R = os.path.join(B.ROOT, "results", "e20"); os.makedirs(R, exist_ok=True)
case_dir = os.path.dirname(andes.get_case("ieee39/ieee39.xlsx"))
out = dict(andes_version=andes.__version__, case_dir_listing=sorted(os.listdir(case_dir)),
           citation="H. Cui, F. Li, K. Tomsovic, Hybrid symbolic-numeric framework for power system modeling and "
                    "analysis, IEEE Trans. Power Systems 36(2), 1373-1384, 2021")
andes.config_logger(40)
cases = {}
for c in ["ieee39/ieee39.xlsx", "ieee39/ieee39_full.xlsx", "ieee39/ieee39.raw"]:
    try:
        ss = andes.load(andes.get_case(c), default_config=True, no_output=True)
        cases[c] = {k: int(m.n) for k, m in ss.models.items() if m.n > 0}
    except Exception as e:
        cases[c] = f"load failed: {e!r}"
out["cases_models"] = cases

S = B.SHEETS
out["full_dynamic_sheets"] = {k: S[k].drop(columns=["uid"], errors="ignore").replace({np.nan: None}).to_dict("records")
                              for k in ["GENROU", "TGOV1N", "IEEEX1", "IEEEST", "BusFreq", "ACEc", "Toggler"]}
g = S["GENROU"]
sn = g["Sn"].to_numpy(float)
cmp = []
for i, b in enumerate(B.GEN_BUSES):
    row = g[g["bus"] == b].iloc[0]
    xd1_m, M_m, Sn = float(row["xd1"]), float(row["M"]), float(row["Sn"])
    cmp.append(dict(bus=b, Sn_shipped=Sn,
                    xd1_machine=xd1_m, H_machine=M_m / 2,
                    xd1_sys100_with_shipped_Sn=xd1_m * 100 / Sn, H_sys100_with_shipped_Sn=M_m / 2 * Sn / 100,
                    xd1_sys100_with_Sn1000=xd1_m * 100 / 1000, H_sys100_with_Sn1000=M_m / 2 * 1000 / 100,
                    ours_xd1_sys100=float(B.GEN_DYN[i, 0]), ours_H_sys100=float(B.GEN_DYN[i, 1]),
                    xd2=float(row["xd2"]), xl=float(row["xl"]), xd2_below_xl=bool(row["xd2"] < row["xl"]),
                    D_shipped=float(row["D"])))
out["machine_data_vs_ours"] = cmp
out["Sn1000_matches_ours_exactly"] = bool(all(abs(c["xd1_sys100_with_Sn1000"] - c["ours_xd1_sys100"]) < 1e-12 and
                                              abs(c["H_sys100_with_Sn1000"] - c["ours_H_sys100"]) < 1e-9 for c in cmp))

# operating point: shipped full case vs MATPOWER case39 (ours)
ssf = B.load_shipped(); ssf.setup(); ssf.PFlow.run()
ssm = B.load_base(); ssm.setup(); ssm.PFlow.run()


def gen_p(ss):
    d = {}
    for idx, bus in zip(ss.PV.idx.v, ss.PV.bus.v):
        d[int(bus)] = float(ss.PV.p0.v[ss.PV.idx.v.index(idx)])
    for k, bus in enumerate(ss.Slack.bus.v):
        d[int(bus)] = float(ss.Slack.p.v[k]) if hasattr(ss.Slack, "p") else float(ss.Slack.p0.v[k])
    return {b: d[b] for b in sorted(d)}


out["operating_point"] = dict(
    shipped=dict(pflow_converged=bool(ssf.PFlow.converged), gen_p_pu100=gen_p(ssf), load_p_total_pu=float(ssf.PQ.p0.v.sum()),
                 load_q_total_pu=float(ssf.PQ.q0.v.sum()), n_PQ=int(ssf.PQ.n), slack_bus=int(ssf.Slack.bus.v[0]),
                 n_line=int(ssf.Line.n)),
    matpower_case39=dict(pflow_converged=bool(ssm.PFlow.converged), gen_p_pu100=gen_p(ssm), load_p_total_pu=float(ssm.PQ.p0.v.sum()),
                         load_q_total_pu=float(ssm.PQ.q0.v.sum()), n_PQ=int(ssm.PQ.n), slack_bus=int(ssm.Slack.bus.v[0]),
                         n_line=int(ssm.Line.n)))
lf, lm = ssf.Line, ssm.Line
pairs_f = {(int(a), int(b)): (r, x, bb) for a, b, r, x, bb in zip(lf.bus1.v, lf.bus2.v, lf.r.v, lf.x.v, lf.b.v)}
diff = 0.0; matched = 0
for a, b, r, x, bb in zip(lm.bus1.v, lm.bus2.v, lm.r.v, lm.x.v, lm.b.v):
    k = (int(a), int(b)) if (int(a), int(b)) in pairs_f else (int(b), int(a))
    if k in pairs_f:
        matched += 1; diff = max(diff, abs(pairs_f[k][0] - r), abs(pairs_f[k][1] - x), abs(pairs_f[k][2] - bb))
out["line_rxb_max_abs_diff_shipped_vs_matpower"] = dict(matched=matched, max_abs_diff=diff)
out["pq_tds_conversion"] = {k: float(v) for k, v in ssm.PQ.config.as_dict().items()} if hasattr(ssm.PQ.config, "as_dict") else str(ssm.PQ.config)
json.dump(out, open(os.path.join(R, "andes_models.json"), "w"), indent=1, default=str)
print(json.dumps({k: out[k] for k in ["andes_version", "case_dir_listing", "cases_models", "Sn1000_matches_ours_exactly",
                                      "operating_point", "line_rxb_max_abs_diff_shipped_vs_matpower"]}, indent=1, default=str))
