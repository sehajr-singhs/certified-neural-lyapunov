"""Writes numbers.tex (one LaTeX macro per number) and the generated tables, reading only result files under results/
(and, for one overwritten file, its committed version in git; see SMALLSIG below). The paper holds no hand-typed number.

Results that are still running (the gain-norm-bounded wide-area designs re-synthesized and interval-proved on Kaggle:
results/e22/wn_kn*_q*.json, cct_wn_kn*.json, cctdelay_wn_kn*_tau{0,100,150,250}.json) are picked up when present; when
absent their macros render as a bold "pending" and \\NhaveWN is 0.

Every macro written here is listed with its source file in numbers_sources.txt (CHANGES.md summarizes it).
Run:  python make_numbers.py && python make_figs.py   (then pdflatex, bibtex, pdflatex, pdflatex on main.tex)
"""
import glob, json, os, re, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); R = os.path.join(ROOT, "results")
J = lambda *p: json.load(open(os.path.join(R, *p)))
ex = lambda *p: os.path.exists(os.path.join(R, *p))
PEND = "\\textbf{pending}"
m, src = {}, {}


def put(k, v, fmt="{:.3g}", source=""):
    assert re.fullmatch(r"[A-Za-z]+", k), k
    m[k] = v if isinstance(v, str) else fmt.format(v)
    src[k] = source


def sci(x, d=1):
    e = int(np.floor(np.log10(abs(x)))); return ("\\ensuremath{%." + str(d) + "f\\times10^{%d}}") % (x / 10 ** e, e)


ms = lambda s: 1000.0 * s
med = lambda v: float(np.median(v))
rows = lambda d: {r["bus"]: r for r in d["rows"]}

# ==== E18: rebuilt network
S = "results/e18/match.json"; mt = J("e18", "match.json")
put("pfMismatch", sci(mt["power_flow"]["max_mismatch_pu"]), source=S)
put("pfIters", mt["power_flow"]["newton_iters"], "{:d}", S)
put("matchRel", sci(max(mt[k]["max_rel_err_entrywise"] for k in ("F", "G", "A_Pm", "K", "gamma"))), source=S)
put("prefaultRes", sci(mt["prefault_eq_residual_at_pf_angles"]), source=S)
S = "results/e18/contingencies.json"; ctg = J("e18", "contingencies.json")["summary"]
put("nBranches", ctg["n_branches"], "{:d}", S); put("nTrippable", ctg["n_ok"], "{:d}", S)
put("nIslanding", ctg["n_branches"] - ctg["n_ok"], "{:d}", S)
S = "results/e18/cct_lines.json"; cl = J("e18", "cct_lines.json")
put("nLineEnd", cl["n_contingencies"], "{:d}", S); put("nLineEndCapped", cl["n_capped"], "{:d}", S)
put("lineTopMin", ms(min(r["sim_cct_s"] for r in cl["top10"])), "{:.0f}", S)
put("lineTopMax", ms(max(r["sim_cct_s"] for r in cl["top10"])), "{:.0f}", S)

# ==== droop data: saturation frequencies
S = "results/e16/nnctrl_analysis.json (droop_gain) and src/data.py (MAX_ACTION)"
nnA = J("e16", "nnctrl_analysis.json")
cgain = np.array(nnA["rnn_lyap_fixed_seed0.pt"]["droop_gain"])
txt = open(os.path.join(ROOT, "src", "data.py")).read()
umax = np.array([float(x) for x in re.search(r"MAX_ACTION = np.array\(\s*\[([^\]]*)\]", txt).group(1).replace("\n", " ").split(",")])
wsat = umax / cgain
put("satOne", wsat[0], "{:.4f}", S); put("satTen", wsat[9], "{:.3f}", S)
put("satMin", np.min(wsat[1:9]), "{:.2f}", S); put("satMax", np.max(wsat[1:9]), "{:.2f}", S)

# ==== E13/E15/E16: certificate size and checks
q13 = J("e13", "quad_cert_full.json")["final"]
uni = J("e16", "check.json")
a1 = J("e16", "adapt_b1_d0.5_w0.1_aw.json"); a01 = J("e16", "adapt_b0.1_d0.7_w0.6_aw.json")
c1 = J("e16", "check_adapt_P_b1_d0.5_w0.1_aw.json"); c01 = J("e16", "check_adapt_P_b0.1_d0.7_w0.6_aw.json")
pop = J("e16", "popov_summary.json"); eq = J("e16", "lure_q.json"); fam = J("e16", "fam_eval.json")
put("eqres", sci(eq["equilibrium_residual"]), source="results/e16/lure_q.json")
put("pivots", eq["best"]["lmi_pivots_ok"], "{:d}", "results/e16/lure_q.json")
put("rhoE", sci(q13["rho"], 2), source="results/e13/quad_cert_full.json")
if ex("e15", "true_roa_full.json"):
    roa = J("e15", "true_roa_full.json")
    put("covE", 100 * roa["coverage_ratio_median"], "{:.2f}", "results/e15/true_roa_full.json")
else:
    put("covE", PEND, "{:.2f}", "missing: results/e15/true_roa_full.json")
put("nDirs", c01["directions"], "{:d}", "results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
for tag, c, s in (("U", uni, "check.json"), ("A", c1, "check_adapt_P_b1_d0.5_w0.1_aw.json"), ("B", c01, "check_adapt_P_b0.1_d0.7_w0.6_aw.json")):
    S = "results/e16/" + s
    put("cov" + tag, 100 * c["coverage_e16_median"], "{:.1f}", S)
    put("covMin" + tag, 100 * c["coverage_e16_min"], "{:.1f}", S); put("covMax" + tag, 100 * c["coverage_e16_max"], "{:.1f}", S)
    put("gain" + tag, c["gain_median"], "{:.0f}", S); put("chk" + tag, c["sample_check_max"], "{:.2f}", S)
S = "results/e16/popov_summary.json"
put("covLPB", 100 * pop["beta_0.1"]["eval"]["coverage_median"], "{:.1f}", S)
put("covLPA", 100 * pop["beta_1"]["eval"]["coverage_median"], "{:.1f}", S)
put("etaNonzeroB", pop["beta_0.1"]["eta_nonzero"], "{:d}", S); put("etaNonzeroA", pop["beta_1"]["eta_nonzero"], "{:d}", S)
S = "results/e16/fam_eval.json"
put("famN", fam["n_members"], "{:d}", S)
put("famUnion", 100 * fam["family_union"]["test_median"], "{:.1f}", S); put("famSingle", 100 * fam["single_b0.1"]["test_median"], "{:.1f}", S)
for tag, a, s in (("A", a1, "adapt_b1_d0.5_w0.1_aw.json"), ("B", a01, "adapt_b0.1_d0.7_w0.6_aw.json")):
    S = "results/e16/" + s; ang, fr = a["rel_angle_extent_rad"], a["freq_extent_hz"]
    put("angMin" + tag, min(ang), "{:.2f}", S); put("angMax" + tag, max(ang), "{:.2f}", S)
    put("frMin" + tag, min(fr), "{:.2f}", S); put("frMax" + tag, max(fr), "{:.2f}", S); put("frOne" + tag, fr[0], "{:.2f}", S)
S = "results/e16/adapt_b0.1_d0.7_w0.6_aw.json, results/e16/lure_q.json"
nst = len(a01["rel_angle_extent_rad"]) + len(a01["freq_extent_hz"]); ng = len(a01["freq_extent_hz"])
put("nState", nst, "{:d}", S); put("nMach", ng, "{:d}", S); put("nChan", eq["best"]["lmi_pivots_ok"] - nst, "{:d}", S)
put("nCoupling", eq["best"]["lmi_pivots_ok"] - nst - ng, "{:d}", S)
put("satx", a1["freq_extent_hz"][0] / wsat[0], "{:.0f}", "results/e16/adapt_b1_d0.5_w0.1_aw.json with the saturation frequency above")
put("satxB", a01["freq_extent_hz"][0] / wsat[0], "{:.0f}", "results/e16/adapt_b0.1_d0.7_w0.6_aw.json with the saturation frequency above")

# ==== E16k: 39 bus faults (rebuilt network, droop)
S = "results/e16/cct_bus.json"
cb = J("e16", "cct_bus.json"); brows = cb["rows"]; unc = [r for r in brows if not r["sim_capped"]]
put("nbus", len(brows), "{:d}", S)
put("nbusCapped", sum(r["sim_capped"] for r in brows), "{:d}", S); put("nbusUnc", len(unc), "{:d}", S)
put("busSimMin", ms(min(r["sim_cct_s"] for r in unc)), "{:.0f}", S); put("busSimMax", ms(max(r["sim_cct_s"] for r in unc)), "{:.0f}", S)
put("busSimMed", ms(med([r["sim_cct_s"] for r in brows])), "{:.0f}", S)
for key, tag in (("sector_adaptive_b1", "A"), ("sector_adaptive_b0.1", "B"), ("lurepostnikov_b0.1", "LP"), ("sector_uniform_b1", "U")):
    put("busMin" + tag, ms(min(r["cert_" + key] for r in brows)), "{:.0f}", S)
    put("busMax" + tag, ms(max(r["cert_" + key] for r in brows)), "{:.0f}", S)
    put("busRatio" + tag, 100 * med([r["cert_" + key] / r["sim_cct_s"] for r in unc]), "{:.0f}", S)
put("busTaylorMax", ms(max(r["cert_taylor_quad"] for r in brows)), "{:.0f}", S)
put("busCyclesB", 60 * min(r["cert_sector_adaptive_b0.1"] for r in brows), "{:.1f}", S)
put("faultHorizon", ms(cb["fault_horizon_s"]), "{:.0f}", S)

# ==== N-1 line trips
lines = []
for fn in sorted(glob.glob(os.path.join(R, "e16", "cct_lines_b*.json"))):
    d = json.load(open(fn))
    for r in d["rows"]: r["beta"] = d["beta"]; lines.append(r)
S = "results/e16/cct_lines_b*.json"
by = {}
for r in lines: by.setdefault(r["index"], {})[r["beta"]] = r
ok01 = [r for r in lines if r["beta"] == 0.1 and r.get("cert_cct_s", -1) >= 0]; ok1 = [r for r in lines if r["beta"] == 1.0 and r.get("cert_cct_s", -1) >= 0]
put("nLines", len(by), "{:d}", S); put("nLinesB", len(ok01), "{:d}", S); put("nLinesA", len(ok1), "{:d}", S)
put("lineMinB", ms(min(r["cert_cct_s"] for r in ok01)), "{:.0f}", S); put("lineMaxB", ms(max(r["cert_cct_s"] for r in ok01)), "{:.0f}", S)
put("lineRatioB", 100 * med([r["ratio"] for r in ok01]), "{:.0f}", S)
put("lineMinA", ms(min(r["cert_cct_s"] for r in ok1)), "{:.0f}", S); put("lineRatioA", 100 * med([r["ratio"] for r in ok1]), "{:.0f}", S)
put("linePivots", min(r["verified"]["lmi_pivots_ok"] for r in lines if "verified" in r), "{:d}", S)
with open(os.path.join(HERE, "lines_table.tex"), "w") as f:
    f.write("\\begin{tabular}{rlccc}\\toprule\n\\# & contingency & simulated & proved, $\\beta{=}1$ & proved, $\\beta{=}0.1$\\\\\\midrule\n")
    for i in sorted(by):
        b = by[i]; any_ = next(iter(b.values()))
        g = lambda bb: (("%.0f" % ms(b[bb]["cert_cct_s"])) if b[bb]["cert_cct_s"] >= 0 else "none") if bb in b and "cert_cct_s" in b[bb] else "n/p"
        f.write("%d & %s & %.0f & %s & %s \\\\\n" % (i + 1, any_["label"].replace("-", "--"), ms(any_["sim_cct_s"]), g(1.0), g(0.1)))
    f.write("\\bottomrule\\end{tabular}\n")

# ==== inertia robustness
rob = {}
for nm in ("robustM_b0.1_k0.7-1.3", "robustM_b0.1_k0.85-1.15"):
    S = "results/e16/" + nm + ".json"; d = J("e16", nm + ".json"); rob[nm] = d
    t = "W" if "0.7" in nm else "N"
    put("robAngMin" + t, min(d["rel_angle_extent_rad"]), "{:.2f}", S); put("robAngMax" + t, max(d["rel_angle_extent_rad"]), "{:.2f}", S)
    put("robFrMin" + t, min(d["freq_extent_hz"]), "{:.2f}", S); put("robFrMax" + t, max(d["freq_extent_hz"]), "{:.2f}", S)
    put("robChk" + t, d["sample_check_max"], "{:.2f}", S)
krows = []
for fn in sorted(glob.glob(os.path.join(R, "e16", "cct_bus_k*.json"))):
    d = json.load(open(fn)); kap = d["kappa"]
    for key in [k for k in d["rows"][0] if k.startswith("cert_robustM")]:
        krows.append((kap, key, min(r[key] for r in d["rows"])))
S = "results/e16/cct_bus_k*.json"
with open(os.path.join(HERE, "kappa_table.tex"), "w") as f:
    f.write("\\begin{tabular}{ccc}\\toprule\ninertia scale $\\kappa$ & certificate & smallest proved CCT over 39 bus faults (ms)\\\\\\midrule\n")
    for kap, nm, mn in sorted(krows):
        f.write("%.2f & %s & %.0f \\\\\n" % (kap, "$\\kappa\\in[0.7,1.3]$" if "0.7-1.3" in nm else "$\\kappa\\in[0.85,1.15]$", ms(mn)))
    f.write("\\bottomrule\\end{tabular}\n")
w = [mn for kap, nm, mn in krows if "0.7-1.3" in nm]
put("kapMinW", ms(min(w)), "{:.0f}", S); put("nKappa", len(set(k for k, _, _ in krows)), "{:d}", S)

# ==== E19: validated integration
S = "results/e19/cct19.json"; e19 = J("e19", "cct19.json"); r19 = rows(e19); u19 = [r for r in e19["rows"] if not r["sim_capped"]]
put("vNunc", len(u19), "{:d}", S)
put("vRatioMin", min(r["ratio"] for r in u19), "{:.4f}", S); put("vRatioMax", max(r["ratio"] for r in u19), "{:.4f}", S)
put("vRatioMed", e19["summary"]["median_ratio_uncapped"], "{:.4f}", S)
put("vRegionMed", 100 * e19["summary"]["median_e16_ratio_uncapped"], "{:.0f}", S)
put("vCappedProved", e19["summary"]["n_capped_proved_to_1s"], "{:d}", S)
put("vMinProved", ms(min(r["proved_cct_s"] for r in e19["rows"])), "{:.0f}", S)
put("vBusEightProved", round(1024 * r19[38]["proved_cct_s"]), "{:d}", S)
put("vBusEightFirst", round(1024 * r19[38]["first_unproved_s"]), "{:d}", S)
put("vBusEightSim", ms(r19[38]["sim_cct_s"]), "{:.0f}", S)
put("vOrder", 10, "{:d}", "experiments/e19/cct19.py P_ORDER default (method constant)")
S = "results/e19/sim_check.json"; sc = J("e19", "sim_check.json")
put("vSimCheckN", len(sc), "{:d}", S); put("vSimCheckOK", sum(x["stable_at_proved"] for x in sc), "{:d}", S)
S = "results/e19/validation.json"; vv = J("e19", "validation.json")
put("vLibmN", vv["libm"]["n"], "{:,d}", S); put("vLibmErr", sci(max(vv["libm"]["max_abs_err_sin"], vv["libm"]["max_abs_err_cos"])), source=S)
put("vLibmBound", sci(vv["libm"]["assumed_bound"]), source=S)
put("vNeTest", len(vv["ne39"]), "{:d}", S); put("vNeOK", sum(x["ok"] for x in vv["ne39"]), "{:d}", S)
S = "results/e19/equilibrium_residual.json"; er = J("e19", "equilibrium_residual.json")
put("vEqRes", sci(max(er["max_abs_Mi_wdot_upper"], er["max_abs_ddot_upper"])), source=S)
S = "results/e19/cover_final.json"; covf = J("e19", "cover_final.json"); covsum = covf["summary"]
put("vCoverRunN", covsum["n_buses_run"], "{:d}", S)
put("vCoverN", covsum["n_buses_finished"], "{:d}", S)
put("vCoverMed", covsum["median_coverage_percent"], "{:.0f}", S)
put("vCoverWorst", covsum["worst_coverage_percent"], "{:.0f}", S)

# ==== E21 learned decentralized controller, E16 sign-aware
S = "results/e16/nnctrl_analysis.json"; nn = nnA["rnn_lyap_fixed_seed0.pt"]
put("nnZero", sum(1 for a, b in zip(nn["slope_left"], nn["slope_right"]) if min(a, b) < 1e-6), "{:d}", S)
put("nnEig", sci(nn["max_real_eig_lower_sector"]), source=S)
S = "results/e16/signaware_b0.01.json"
if ex("e16", "signaware_b0.01.json"):
    sa = J("e16", "signaware_b0.01.json")
    put("signStatus", sa["log"][-1]["status"], source=S); put("signBeta", sa["beta"], "{:.2f}", S)
else:
    put("signStatus", PEND, source="missing: " + S); put("signBeta", PEND, "{:.2f}", "missing: " + S)
S = "results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json"
if ex("e21", "rnn_certaware_seed0.json") and ex("e21", "rnn_certaware_sym_seed0.json"):
    ca = J("e21", "rnn_certaware_seed0.json"); cs = J("e21", "rnn_certaware_sym_seed0.json")
    put("caCost", ca["eval_cost_learned"], "{:.3f}", S); put("caSymCost", cs["eval_cost_learned"], "{:.3f}", S)
    put("caDroopCost", ca["eval_cost_droop"], "{:.3f}", S)
    put("caSymSlopeMax", max(cs["b"]), "{:.1f}", S); put("caSymSlopeMin", min(cs["a"]), "{:.1f}", S)
else:
    for nm in ("caCost", "caSymCost", "caDroopCost", "caSymSlopeMax", "caSymSlopeMin"):
        put(nm, PEND, "{:.3f}", "missing: results/e21/rnn_certaware_seed0.json and rnn_certaware_sym_seed0.json")
put("droopGainMin", min(cgain), "{:.1f}", "results/e16/nnctrl_analysis.json"); put("droopGainMax", max(cgain), "{:.1f}", "results/e16/nnctrl_analysis.json")

# ==== E22: wide-area synthesis
def design(tag, stem, cctf, d0src=None):
    S = "results/e22/%s.json, %s.json" % (stem, cctf)
    d = J("e22", stem + ".json"); c = J("e22", cctf + ".json")["summary"]
    put(tag + "Logdet", d["logdet_Pinv"], "{:.1f}", S); put(tag + "Pivots", d["verified"]["lmi_pivots_ok"], "{:d}", S)
    put(tag + "SimMin", ms(c["min_sim_s"]), "{:.0f}", S); put(tag + "SimMed", ms(c["median_sim_s"]), "{:.0f}", S)
    put(tag + "CertMin", ms(c["min_cert_s"]), "{:.0f}", S); put(tag + "Capped", c["n_capped"], "{:d}", S)
    put(tag + "Knorm", np.linalg.norm(np.load(os.path.join(R, "e22", stem + "_K.npy")), 2), "{:.1f}", "results/e22/%s_K.npy" % stem)
    return d, c
dk0, ck0 = design("dr", "wa_k0_d0.5_w4", "cct_wa_k0_d0.5_w4")
dk60, ck60 = design("wa", "wa_k60_d0.5_w4", "cct_wa_k60_d0.5_w4")
dk20, ck20 = design("waT", "wa_k20_d0.5_w4", "cct_wa_k20_d0.5_w4")
dkw, ckw = design("waW", "wa_k60_d0.7_w4", "cct_wa_k60_d0.7_w4")
for a, t in (("0.2", "Two"), ("0.3", "Three"), ("0.5", "Five")):
    design("wr" + t, "wr_k60d07_a" + a, "cct_wr_k60d07_a" + a)
put("waKmax", dk60["kmax"], "{:.0f}", "results/e22/wa_k60_d0.5_w4.json"); put("waTKmax", dk20["kmax"], "{:.0f}", "results/e22/wa_k20_d0.5_w4.json")
put("waDpair", dk60["d0"], "{:.1f}", "results/e22/wa_k60_d0.5_w4.json"); put("waWDpair", dkw["d0"], "{:.1f}", "results/e22/wa_k60_d0.7_w4.json")
put("waWv", dk60["wv_factor"], "{:.0f}", "results/e22/wa_k60_d0.5_w4.json")
put("waKentry", np.abs(np.load(os.path.join(R, "e22", "wa_k60_d0.5_w4_K.npy"))).max(), "{:.1f}", "results/e22/wa_k60_d0.5_w4_K.npy")
put("waSolveS", dk60["solve"]["seconds"], "{:.0f}", "results/e22/wa_k60_d0.5_w4.json")
put("waGainWorst", 100 * (ck60["min_sim_s"] / ck0["min_sim_s"] - 1), "{:.0f}", "results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json")
put("waGainMed", 100 * (ck60["median_sim_s"] / ck0["median_sim_s"] - 1), "{:.0f}", "results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json")
put("waCertX", ck60["min_cert_s"] / ck0["min_cert_s"], "{:.0f}", "results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json")
put("waVolX", np.exp((dk60["logdet_Pinv"] - dk0["logdet_Pinv"]) / 2 / 19.0), "{:.1f}", "results/e22/wa_k60_d0.5_w4.json, wa_k0_d0.5_w4.json")
D0R = rows(J("e22", "cct_wa_k0_d0.5_w4.json"))


def vs_droop(f, tag, tol=0.0015):
    A = rows(J("e22", f + ".json")); S = "results/e22/%s.json vs cct_wa_k0_d0.5_w4.json" % f
    bet = [b for b in A if A[b]["sim_cct_s"] > D0R[b]["sim_cct_s"] + tol]; wor = [b for b in A if A[b]["sim_cct_s"] < D0R[b]["sim_cct_s"] - tol]
    put(tag + "Better", len(bet), "{:d}", S); put(tag + "Worse", len(wor), "{:d}", S)
    if bet:
        dd = [ms(A[b]["sim_cct_s"] - D0R[b]["sim_cct_s"]) for b in bet]
        put(tag + "GainLo", min(dd), "{:.0f}", S); put(tag + "GainHi", max(dd), "{:.0f}", S)
    put(tag + "WorseBuses", ", ".join(str(b) for b in sorted(wor)) if wor else "none", source=S)
    return bet, wor
vs_droop("cct_wa_k60_d0.5_w4", "wa")
put("drCertAdaptMin", m["busMinB"], source="results/e16/cct_bus.json")
W60c = rows(J("e22", "cct_wa_k60_d0.5_w4.json")); CB = {r["bus"]: r for r in brows}
S = "results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json and results/e16/cct_bus.json"
put("waCertBeatUni", sum(W60c[x]["cert_cct_s"] > D0R[x]["cert_cct_s"] for x in W60c), "{:d}", S)
put("waCertBeatAdapt", sum(W60c[x]["cert_cct_s"] > CB[x]["cert_sector_adaptive_b0.1"] for x in W60c), "{:d}", S)
put("waCertLoseAdapt", ", ".join(str(x) for x in sorted(W60c) if W60c[x]["cert_cct_s"] <= CB[x]["cert_sector_adaptive_b0.1"]) or "none", source=S)

# ==== E23 residual
S = "results/e22/wa_k20_d0.5_w4_gamma.json"; gm = J("e22", "wa_k20_d0.5_w4_gamma.json")
put("gammaProved", gm["gamma_proved"], "{:.3f}", S); put("gammaLogdet", gm["logdet_Pinv"], "{:.1f}", S)
put("gammaPivots", max(x["verify"]["pivots"] for x in gm["log"] if x.get("proved")), "{:d}", S)
put("gammaSteps", len(gm["log"]), "{:d}", S)
S = "results/e22/wa_k20_d0.5_w4_residual_g0.5.json"; rs = J("e22", "wa_k20_d0.5_w4_residual_g0.5.json")
put("resGamma", rs["gamma"], "{:.1f}", S); put("resHidden", rs["hidden"], "{:d}", S); put("resEpochs", rs["epochs"], "{:d}", S)
put("resLayers", len(rs["layer_spectral_norms"]), "{:d}", S)
A = rows(J("e22", "cct_wa_k20_resid_g0.5.json")); B = rows(J("e22", "cct_wa_k20_d0.5_w4.json"))
S = "results/e22/cct_wa_k20_resid_g0.5.json vs cct_wa_k20_d0.5_w4.json"
dd = [ms(A[b]["sim_cct_s"] - B[b]["sim_cct_s"]) for b in A]
put("resLonger", sum(x > 0.5 for x in dd), "{:d}", S); put("resShorter", sum(x < -0.5 for x in dd), "{:d}", S)
put("resLo", min(x for x in dd if x > 0.5), "{:.0f}", S); put("resHi", max(dd), "{:.0f}", S)
put("resSimMin", ms(J("e22", "cct_wa_k20_resid_g0.5.json")["summary"]["min_sim_s"]), "{:.0f}", "results/e22/cct_wa_k20_resid_g0.5.json")

# ==== E24 ANDES wide-area
S = "results/e24/summary.json"; e24 = J("e24", "summary.json")
put("anDrMin", ms(e24["andes_droop"]["min"]), "{:.1f}", S); put("anDrMed", ms(e24["andes_droop"]["median"]), "{:.1f}", S)
put("anWaMin", ms(e24["andes_wa"]["min"]), "{:.1f}", S); put("anWaMed", ms(e24["andes_wa"]["median"]), "{:.1f}", S)
put("anWorstBus", e24["andes_wa"]["worst_bus"], "{:d}", S)
put("anGainWorst", 100 * e24["gain_worst_and_median"]["andes_min_gain_rel"], "{:.1f}", S)
put("anGainMed", 100 * e24["gain_worst_and_median"]["andes_median_gain_rel"], "{:.1f}", S)
put("clGainWorst", 100 * e24["gain_worst_and_median"]["classical_min_gain_rel"], "{:.1f}", S)
put("anBetter", e24["wa_minus_droop"]["n_better"], "{:d}", S); put("anWorse", e24["wa_minus_droop"]["n_worse"], "{:d}", S)
put("anTol", e24["wa_minus_droop"]["n_within_tol"], "{:d}", S)
put("anSafe", e24["safety_at_wa_cert_cct"]["n_stable"], "{:d}", S); put("anSafeN", e24["safety_at_wa_cert_cct"]["n_runs"], "{:d}", S)
put("anOverCertMin", e24["andes_wa_over_cert_uncapped"]["min"], "{:.2f}", S); put("anOverCertMax", e24["andes_wa_over_cert_uncapped"]["max"], "{:.2f}", S)
put("anOverCertMed", e24["andes_wa_over_cert_uncapped"]["median"], "{:.2f}", S)
put("anCapDr", e24["n_capped"]["andes_droop"], "{:d}", S); put("anCapWa", e24["n_capped"]["andes_wa"], "{:d}", S)
put("anRatioWaMed", e24["full_over_classical_wa_ratio_both_uncapped"]["median"], "{:.2f}", S)
put("anRatioDrMed", e24["full_over_classical_droop_ratio_both_uncapped"]["median"], "{:.2f}", S)
put("anKeMax", e24["wa_diag_at_cert"]["max_abs_Ke_pu"]["max"], "{:.1f}", S)
put("anKzeroN", e24["k0_reproduces_e20"]["n"], "{:d}", S); put("anKzeroDiff", ms(e24["k0_reproduces_e20"]["max_abs_diff_s"]), "{:.1f}", S)
rc = e24["classical_replica_check"]; short = [100 * (1 - r["andes_classical_wa_cct_s"] / r["e22_classical_wa_cct_s"]) for r in rc]
put("anRepN", len(rc), "{:d}", S); put("anRepLo", min(short), "{:.1f}", S); put("anRepHi", max(short), "{:.1f}", S)
dt = [json.loads(l) for l in open(os.path.join(R, "e24", "classical_dt_check.jsonl"))]
fast = [r for r in dt if r["dt"] < 0.005]
put("anFastStable", ms(max(r["tcl"] for r in fast if r["stable"])), "{:.0f}", "results/e24/classical_dt_check.jsonl")
put("anFastUnstable", ms(min(r["tcl"] for r in fast if not r["stable"])), "{:.0f}", "results/e24/classical_dt_check.jsonl")
put("anRepEight", ms([r for r in rc if r["bus"] == 38][0]["andes_classical_wa_cct_s"]), "{:.1f}", S)

# ==== E24b: full-order latency of the norm-bounded design, step refinement, shipped-data resolution
S = "results/e24b/summary.json"; e24b = J("e24b", "summary.json")
put("knDrWorst", ms(e24b["_droop_e24"]["worst_cct_s"]), "{:.0f}", S)
for tag, key in (("Zero", "kn24_tau0"), ("Fifty", "kn24_tau50"), ("Hundred", "kn24_tau100"), ("OneFifty", "kn24_tau150")):
    d = e24b[key]
    put("kn" + tag, ms(d["worst_cct_s"]), "{:.0f}", S); put("knMed" + tag, ms(d["median_cct_s"]), "{:.0f}", S)
    put("knBetter" + tag, d["n_better_than_droop"], "{:d}", S); put("knWorse" + tag, d["n_worse_than_droop"], "{:d}", S)
    put("knSafe" + tag, d["safety_at_cert_n_stable"], "{:d}", S); put("knSafeN" + tag, d["safety_at_cert_n"], "{:d}", S)
d = e24b["_dt_check_e24_headline"]
put("dtBusesN", len(d["buses"]), "{:d}", S)
put("dtDropMax", d["droop_max_abs_change_ms"], "{:.1f}", S)
put("dtKSixtyMin", d["k60_change_ms_min"], "{:.1f}", S); put("dtKSixtyMax", d["k60_change_ms_max"], "{:.1f}", S)
b38 = d["worst_bus_38"]
put("dtDropFine", ms(b38["droop"]["480"]), "{:.1f}", S); put("dtKSixtyFine", ms(b38["k60"]["480"]), "{:.1f}", S)
put("dtKSixtyCoarse", ms(b38["k60"]["120"]), "{:.1f}", S)
S2 = "results/e24b/xd2.json"; xd = J("e24b", "xd2.json")
nc = xd["numerical_checks"]
for b, tag in ((30, "Thirty"), (33, "ThirtyThree"), (34, "ThirtyFour"), (38, "ThirtyEight")):
    put("xdBase" + tag, ms(nc[str(b)]["base"]["cct_s"]), "{:.0f}", S2)
    put("xdFin" + tag, ms(nc[str(b)]["dt480"]["cct_s"]), "{:.0f}", S2)
put("xdResN", sum(1 for b in nc if nc[b]["dt480"]["stable_at_cert_b0p1"] and not nc[b]["base"]["stable_at_cert_b0p1"]), "{:d}", S2)
t38 = xd["table"]["38"]
put("xdMin", ms(t38["xd2_0.5"]["andes_cct_s"]), "{:.1f}", S2)
put("xdMax", ms(t38["xd2_0.9"]["andes_cct_s"]), "{:.1f}", S2)
put("xdFine", ms(t38["dt960"]["andes_cct_s"]), "{:.1f}", S2)
put("xdProof", ms(t38["base"]["cert_sector_adaptive_b0.1"]["tcl"]), "{:.0f}", S2)

# ==== E20 ANDES droop
S = "results/e20/summary.json"; e20 = J("e20", "summary.json")
fx, fs, fsix, fdr, fcl = e20["full_xd2"], e20["full"], e20["full_xd2_06"], e20["droop"], e20["classical"]
put("fxN", fx["n_buses"], "{:d}", S)
put("fxSafeB", fx["clear_at_cert_sector_adaptive_b0.1"]["n_stable"], "{:d}", S); put("fxSafeA", fx["clear_at_cert_sector_adaptive_b1"]["n_stable"], "{:d}", S)
put("fxSim", fx["clear_at_classical_sim_cct"]["n_stable"], "{:d}", S)
put("fxRatioMin", fx["ratio_full_over_classical_both_uncapped"]["min"], "{:.2f}", S); put("fxRatioMax", fx["ratio_full_over_classical_both_uncapped"]["max"], "{:.2f}", S)
put("fxRatioMed", fx["ratio_full_over_classical_both_uncapped"]["median"], "{:.2f}", S)
put("fsSafeB", fs["clear_at_cert_sector_adaptive_b0.1"]["n_stable"], "{:d}", S); put("fsSafeA", fs["clear_at_cert_sector_adaptive_b1"]["n_stable"], "{:d}", S)
put("fsFailB", ", ".join(map(str, fs["clear_at_cert_sector_adaptive_b0.1"]["unstable_buses"])), source=S)
put("fsFailA", ", ".join(map(str, fs["clear_at_cert_sector_adaptive_b1"]["unstable_buses"])), source=S)
put("fsSpurB", ", ".join(map(str, fs["clear_at_cert_sector_adaptive_b0.1"]["spurious_clear_buses"])), source=S)
put("fsSpurA", ", ".join(map(str, fs["clear_at_cert_sector_adaptive_b1"]["spurious_clear_buses"])), source=S)
put("fsSim", fs["clear_at_classical_sim_cct"]["n_stable"], "{:d}", S)
put("fsixN", fsix["n_buses"], "{:d}", S); put("fsixSafe", fsix["clear_at_cert_sector_adaptive_b0.1"]["n_stable"], "{:d}", S)
put("fdrN", fdr["n_buses"], "{:d}", S); put("fdrSafe", fdr["clear_at_cert_sector_adaptive_b0.1"]["n_stable"], "{:d}", S)
put("fdrSim", fdr["clear_at_classical_sim_cct"]["n_stable"], "{:d}", S)
put("fdrRatioMin", fdr["ratio_full_over_classical_both_uncapped"]["min"], "{:.2f}", S); put("fdrRatioMax", fdr["ratio_full_over_classical_both_uncapped"]["max"], "{:.2f}", S)
ov = [r["andes_over_proved_b0p1"] for r in fdr["cct_table"]]
put("fdrOverMin", min(ov), "{:.1f}", S); put("fdrOverMax", max(ov), "{:.1f}", S)
put("fclN", fcl["n_buses"], "{:d}", S)
within = sum(abs(r["ratio"] - 1) <= 0.01 for r in fcl["cct_table"]); put("fclWithin", within, "{:d}", S)
S = "results/e20/andes_models.json"; gen = J("e20", "andes_models.json")["full_dynamic_sheets"]["GENROU"]
put("xdLow", sum(g["xd2"] < g["xl"] for g in gen), "{:d}", S); put("nGen", len(gen), "{:d}", S)
S = "results/e20/terminal_fault_check.json"; tf = J("e20", "terminal_fault_check.json")
put("tfShipDec", sum(x["decelerates"] for x in tf if x["kind"] == "full"), "{:d}", S)
put("tfFixDec", sum(x["decelerates"] for x in tf if x["kind"] == "full_xd2"), "{:d}", S)
put("tfN", sum(x["kind"] == "full" for x in tf), "{:d}", S)
tr = e20["classical_trajectory_check"]
put("trajErrMax", max(x["max_relangle_err_deg"] for x in tr), "{:.1f}", "results/e20/summary.json")

# ==== E25: latency
S = "results/e25/delay_margin_wa_k20_d0.5_w4.json"; dm = J("e25", "delay_margin_wa_k20_d0.5_w4.json")
put("coneMs", dm["certified_staleness_ms"], "{:.2f}", S); put("coneDmax", dm["Dmax"], "{:.0f}", S)
# SMALLSIG: results/e25/delay_smallsig_hz50.json was overwritten by the E25c run (norm-bounded K files only). The E25b
# margins of the unbounded and scaled gains are read from that file as committed in ba7c498; current entries win.
smallsig = {}
try:
    old = json.loads(subprocess.run(["git", "-C", ROOT, "show", "ba7c498:results/e25/delay_smallsig_hz50.json"], capture_output=True,
                                    text=True, check=True).stdout)
    for r in old: smallsig[(r["K"], r["alpha"])] = dict(r, src="results/e25/delay_smallsig_hz50.json at commit ba7c498")
except Exception:
    pass
for r in J("e25", "delay_smallsig_hz50.json"):
    smallsig[(r["K"], r["alpha"])] = dict(r, src="results/e25/delay_smallsig_hz50.json")


json.dump(sorted(smallsig.values(), key=lambda r: (r["K"], -r["alpha"])), open(os.path.join(HERE, "smallsig_merged.json"), "w"), indent=1)


def ss(tag, K, a):
    r = smallsig.get((K, a))
    if r is None: put(tag, PEND, source="missing: %s alpha %g" % (K, a)); return None
    v = r["max_stable_latency_ms"]
    put(tag, ("$\\geq$%d" % v) if r["first_unstable_latency_ms"] is None else "%d" % v, source=r["src"])
    if r["first_unstable_latency_ms"] is not None: put(tag + "Bad", r["first_unstable_latency_ms"], "{:d}", r["src"])
    return r
ss("ssWa", "wa_k60_d0.5_w4_K.npy", 1.0); ss("ssWaT", "wa_k20_d0.5_w4_K.npy", 1.0); ss("ssWaW", "wa_k60_d0.7_w4_K.npy", 1.0)
ss("ssWrFive", "wa_k60_d0.7_w4_K.npy", 0.5); ss("ssWrThree", "wa_k60_d0.7_w4_K.npy", 0.3); ss("ssWrTwo", "wa_k60_d0.7_w4_K.npy", 0.2)
ss("ssKnMain", "kn24_q0.02_K.npy", 1.0)
put("ssDt", 1, "{:d}", "experiments/e25/delay_smallsig.py DT (method constant)")
kn = sorted([r for r in smallsig.values() if r["K"].startswith("kn") and r["alpha"] == 1.0], key=lambda r: r["K_norm2"])
knlog = {r["K"]: -np.linalg.slogdet(np.load(os.path.join(R, "e25", r["K"].replace("_K", "_P"))))[1] for r in kn}
put("knMainLogdet", knlog["kn24_q0.02_K.npy"], "{:.1f}", "results/e25/kn24_q0.02_P.npy (-log det P)")
put("knMainNorm", [r for r in kn if r["K"] == "kn24_q0.02_K.npy"][0]["K_norm2"], "{:.1f}", "results/e25/delay_smallsig_hz50.json")
put("knN", len(kn), "{:d}", "results/e25/delay_smallsig_hz50.json")
put("knGridMax", max(r["max_stable_latency_ms"] for r in kn), "{:d}", "results/e25/delay_smallsig_hz50.json")
put("ssGridMax", max(r["max_stable_latency_ms"] for r in smallsig.values() if not r["K"].startswith("kn")), "{:d}", "results/e25/delay_smallsig_hz50.json at commit ba7c498")
with open(os.path.join(HERE, "kn_table.tex"), "w") as f:
    f.write("\\begin{tabular}{lccccc}\\toprule\ndesign & norm bound $k$ & $q$ & $\\|K\\|_2$ & $\\log\\det P^{-1}$ & largest stable latency (ms)\\\\\\midrule\n")
    for r in kn:
        k, q = re.match(r"kn(\d+)_q([\d.]+)_K", r["K"]).groups()
        lat = ("$\\geq$%d" % r["max_stable_latency_ms"]) if r["first_unstable_latency_ms"] is None else "%d" % r["max_stable_latency_ms"]
        f.write("\\texttt{kn%s\\_q%s} & %s & %s & %.1f & %.1f & %s \\\\\n" % (k, q, k, q, r["K_norm2"], knlog[r["K"]], lat))
    f.write("\\bottomrule\\end{tabular}\n")

# delay simulations (classical model, PMU at 50 Hz)
def dsum(f): return J("e22", f + ".json")["summary"]
for t in (0, 50, 100, 200, 300):
    put("dWa" + ["Zero", "Fifty", "Hundred", "TwoHundred", "ThreeHundred"][[0, 50, 100, 200, 300].index(t)],
        ms(dsum("cctdelay_k60_tau%d_pmu50" % t)["min_sim_s"]), "{:.0f}", "results/e22/cctdelay_k60_tau%d_pmu50.json" % t)
for a, t in (("0.2", "Two"), ("0.3", "Three"), ("0.5", "Five")):
    for tau, tt in ((0, "Zero"), (100, "Hundred"), (150, "OneFifty")):
        put("dWr" + t + tt, ms(dsum("cctdelay_wr_k60d07_a%s_tau%d" % (a, tau))["min_sim_s"]), "{:.0f}", "results/e22/cctdelay_wr_k60d07_a%s_tau%d.json" % (a, tau))
vs_droop("cctdelay_wr_k60d07_a0.2_tau150", "wrTwoD")
vs_droop("cctdelay_wr_k60d07_a0.3_tau150", "wrThreeD")
vs_droop("cctdelay_wr_k60d07_a0.5_tau100", "wrFiveD")
put("pmuHz", dsum("cctdelay_k60_tau50_pmu50")["pmu_hz"], "{:.0f}", "results/e22/cctdelay_k60_tau50_pmu50.json")

# ==== pending: norm-bounded designs re-synthesized on Kaggle
wn = sorted(glob.glob(os.path.join(R, "e22", "wn_kn*_q*.json")))
wn = [f for f in wn if re.fullmatch(r"wn_kn\d+_q[\d.]+\.json", os.path.basename(f))]
stems = [os.path.basename(f)[:-5] for f in wn]
main = "wn_kn24_q0.02" if "wn_kn24_q0.02" in stems else (stems[0] if stems else None)
m["haveWN"] = "1" if main else "0"; src["haveWN"] = "results/e22/wn_kn*_q*.json present?"
keys = ["wnName", "wnLogdet", "wnPivots", "wnCertMin", "wnSimMin", "wnSimMed", "wnDZero", "wnDHundred", "wnDOneFifty", "wnDTwoFifty",
        "wnDBetter", "wnDWorse"]
for k in keys: put(k, PEND, source="pending: results/e22/wn_kn*_q*.json and companions")
wn_rows = []
if main:
    d = J("e22", main + ".json"); S = "results/e22/%s.json" % main
    put("wnName", "\\texttt{%s}" % main.replace("_", "\\_"), source=S)
    if "logdet_Pinv" in d: put("wnLogdet", d["logdet_Pinv"], "{:.1f}", S)
    if "verified" in d: put("wnPivots", d["verified"].get("lmi_pivots_ok", 0), "{:d}", S)
    if ex("e22", "cct_" + main + ".json"):
        c = J("e22", "cct_" + main + ".json")["summary"]; S = "results/e22/cct_%s.json" % main
        put("wnCertMin", ms(c["min_cert_s"]), "{:.0f}", S); put("wnSimMin", ms(c["min_sim_s"]), "{:.0f}", S); put("wnSimMed", ms(c["median_sim_s"]), "{:.0f}", S)
    for tau, tt in ((0, "Zero"), (100, "Hundred"), (150, "OneFifty"), (250, "TwoFifty")):
        f = "cctdelay_%s_tau%d" % (main, tau)
        if ex("e22", f + ".json"): put("wnD" + tt, ms(dsum(f)["min_sim_s"]), "{:.0f}", "results/e22/%s.json" % f)
    if ex("e22", "cctdelay_%s_tau150.json" % main):
        b, w_ = vs_droop("cctdelay_%s_tau150" % main, "wnD")
for st in stems:
    d = J("e22", st + ".json"); row = [st, d.get("logdet_Pinv")]
    c = J("e22", "cct_" + st + ".json")["summary"] if ex("e22", "cct_" + st + ".json") else None
    row += [c["min_cert_s"] if c else None, c["min_sim_s"] if c else None]
    row += [dsum("cctdelay_%s_tau%d" % (st, t))["min_sim_s"] if ex("e22", "cctdelay_%s_tau%d.json" % (st, t)) else None for t in (0, 100, 150, 250)]
    wn_rows.append(row)
with open(os.path.join(HERE, "wn_table.tex"), "w") as f:
    f.write("\\begin{tabular}{lccccccc}\\toprule\ndesign & $\\log\\det P^{-1}$ & proved worst & sim.\\ worst & 0 ms & 100 ms & 150 ms & 250 ms\\\\\\midrule\n")
    cell = lambda v, fm: PEND if v is None else fm % v
    if not wn_rows:
        f.write("\\multicolumn{8}{l}{%s: interval proofs and latency simulations of the norm-bounded designs are running.}\\\\\n" % PEND)
    for st, ld, cm, sm, *ds in wn_rows:
        f.write("\\texttt{%s} & %s & %s & %s & %s \\\\\n" % (st.replace("_", "\\_"), cell(ld, "%.1f"), cell(None if cm is None else ms(cm), "%.0f"),
                cell(None if sm is None else ms(sm), "%.0f"), " & ".join(cell(None if v is None else ms(v), "%.0f") for v in ds)))
    f.write("\\bottomrule\\end{tabular}\n")

# ==== load step (droop)
S = "results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json"
if ex("e16", "load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json"):
    ls = J("e16", "load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json")
    put("lsN", len(ls["rows"]), "{:d}", S)
    put("lsProved", min(r["max_proved_step_mw"] for r in ls["rows"]), "{:.0f}", S)
    put("lsProvedAll", sum(r["max_proved_step_mw"] >= min(r["max_proved_step_mw"] for r in ls["rows"]) for r in ls["rows"]), "{:d}", S)
    nxt = [l for r in ls["rows"] for l in r["ladder"] if not l.get("proved")]
    put("lsNext", min(l["step_mw"] for l in nxt), "{:.0f}", S)
    put("lsNextSurvive", sum(l["sim_survives"] for l in nxt), "{:d}", S)
    put("lsVpreMax", max(l["V_pre"] for r in ls["rows"] for l in r["ladder"] if l.get("proved")), "{:.2f}", S)
    put("lsFreq", max(abs(l["post_om0_hz"]) for r in ls["rows"] for l in r["ladder"] if l.get("proved")) * 1000, "{:.0f}", S)
else:
    for nm in ("lsN", "lsProved", "lsProvedAll", "lsNext", "lsNextSurvive", "lsVpreMax", "lsFreq"):
        put(nm, PEND, "{:.2f}", "missing: " + S)

# ==== E27: line trips, load steps and low inertia stress tests
S = "results/e27/summary.json"; e27 = J("e27", "summary.json")
n1 = e27["n1"]; n1rows = list(n1["per_contingency"].values()); n1agg = n1["aggregate"]
lat_key = next(k for k in n1rows[0]["wa_wo"] if k.startswith("sim_") and k.endswith("ms_latency_ms"))
put("StressNOneTotal", len(n1rows), "{:d}", S)
put("StressNOneLatency", int(re.search(r"sim_(\d+)ms", lat_key).group(1)), "{:d}", S)
for ctrl, tag in (("droop", "Droop"), ("wa_wo", "Wash"), ("wa_ref", "Ref")):
    cert = [r[ctrl]["cert_ms"] for r in n1rows if r[ctrl].get("cert_ms") is not None and r[ctrl]["cert_ms"] >= 0]
    put("StressNOne" + tag + "Sim", n1agg[ctrl]["worst_sim_ms"], "{:.0f}", S)
    put("StressNOne" + tag + "Lat", n1agg[ctrl].get("worst_sim_100ms_ms") if n1agg[ctrl].get("worst_sim_100ms_ms") is not None else "n/a", "{:.0f}", S)
    put("StressNOne" + tag + "CertMin", min(cert), "{:.0f}", S)
    put("StressNOne" + tag + "CertMax", max(cert), "{:.0f}", S)
    put("StressNOne" + tag + "Proved", len(cert), "{:d}", S)

wash_size = next(r["wa_wo"]["cert_info"][0]["size"] for r in n1rows if r["wa_wo"]["cert_info"])
ref_size = next(r["wa_ref"]["cert_info"][0]["size"] for r in n1rows if r["wa_ref"]["cert_info"])
put("StressWashBeta", n1rows[0]["wa_wo"]["cert_info"][0]["beta"], "{:.2f}", S)
put("StressWashStates", nst + wash_size - ref_size, "{:d}", S + " and results/e16/lure_q.json")

load = e27["load_steps"]; loadagg = load["aggregate"]
load_steps = sorted(int(k) for k in loadagg["droop"] if k.isdigit())
put("StressLoadN", loadagg["droop"][str(load_steps[0])]["n"], "{:d}", S)
for letter, step in zip("ABCDEF", load_steps):
    put("StressStep" + letter, step, "{:d}", S)
    for ctrl, tag in (("droop", "Droop"), ("wa_wo", "Wash"), ("wa_ref", "Ref"), ("k60_wo", "KsixtyWash")):
        row = loadagg[ctrl][str(step)]
        put("StressLoad" + letter + tag + "Proved", row["proved"], "{:d}", S)
        put("StressLoad" + letter + tag + "Sim", row["survives_d0"], "{:d}", S)

low = e27["kappa0.7"]["aggregate"]
put("StressKappa", float(re.search(r"kappa([0-9.]+)", "kappa0.7").group(1)), "{:.1f}", S)
for ctrl, tag in (("droop", "Droop"), ("wa_wo", "Wash"), ("wa_ref", "Ref"), ("k60_wo", "KsixtyWash"), ("k60_ref", "KsixtyRef")):
    row = low[ctrl]
    put("StressLow" + tag + "Worst", row["worst_sim_ms"], "{:.0f}", S)
    put("StressLow" + tag + "Median", row["median_sim_ms"], "{:.0f}", S)
    put("StressLow" + tag + "Better", row.get("sim_better", "n/a"), "{:d}", S)
    put("StressLow" + tag + "Worse", row.get("sim_worse", "n/a"), "{:d}", S)
    put("StressLow" + tag + "LatBetter", row.get("sim100_better", "n/a"), "{:d}", S)
    put("StressLow" + tag + "LatWorse", row.get("sim100_worse", "n/a"), "{:d}", S)

# ==== computational cost fields stored by the classical pipeline
S = "results/e22/wa_k60_d0.5_w4.json"; e22cost = J("e22", "wa_k60_d0.5_w4.json")
put("CostLmiSolve", e22cost["solve"]["seconds"], "{:.1f}", S)
put("CostLmiPivots", e22cost["verified"]["lmi_pivots_ok"], "{:d}", S)
put("CostIntervalTime", "not stored", S + " has pivots but no interval timing field")
S = "results/e16/adapt_b0.1_d0.7_w0.6_aw.json"; adapt = J("e16", "adapt_b0.1_d0.7_w0.6_aw.json")
alog = adapt["log"]; atimes = [x["seconds"] for x in alog if "seconds" in x]
put("CostAdaptiveAttempts", len(alog), "{:d}", S)
put("CostAdaptiveAccepted", sum(bool(x.get("accepted")) for x in alog), "{:d}", S)
put("CostAdaptiveTime", sum(atimes), "{:.1f}", S)
put("CostAdaptivePivots", adapt["verified"]["lmi_pivots_ok"], "{:d}", S)
S = "results/e19/bus/*.json"; e19bus = [json.load(open(fn)) for fn in sorted(glob.glob(os.path.join(R, "e19", "bus", "*.json")))]
bestsec = [x["best"]["sec"] for x in e19bus]
storedsec = [x["seconds"] for x in e19bus if x.get("seconds") is not None]
put("CostEBestN", len(bestsec), "{:d}", S)
put("CostEBestMin", min(bestsec), "{:.1f}", S); put("CostEBestMed", med(bestsec), "{:.1f}", S); put("CostEBestMax", max(bestsec), "{:.1f}", S)
put("CostEStoredN", len(storedsec), "{:d}", S)
put("CostEStoredMin", min(storedsec), "{:.1f}", S); put("CostEStoredMed", med(storedsec), "{:.1f}", S); put("CostEStoredMax", max(storedsec), "{:.1f}", S)

# ==== E31: K60 load-step simulation and full-order follow-up checks
S = "results/e31/load_step_wa_k60.json"; lswa = J("e31", "load_step_wa_k60.json")
put("lsWaN", len(lswa["rows"]), "{:d}", S)
put("lsWaSteps", ", ".join(str(int(x)) if float(x).is_integer() else str(x) for x in lswa["steps_mw"]), source=S)
for step, tag in ((300, "Three"), (600, "Six"), (1000, "OneThousand"), (1500, "OneThousandFiveHundred"),
                  (2000, "TwoThousand"), (3000, "ThreeThousand")):
    put("lsWaSim" + tag, lswa["simulated_survival_by_step"][str(float(step))], "{:d}", S)
    put("lsWaProved" + tag, lswa["proved_count_by_step"][str(float(step))], "{:d}", S)
put("lsWaProvedMax", max((float(step) for step, count in lswa["proved_count_by_step"].items() if count == len(lswa["rows"])), default=0), "{:.0f}", S)

S = "results/e31/xd2_wa_k60.json"; xdwa = J("e31", "xd2_wa_k60.json")
put("xdWaN", len(xdwa["buses"]), "{:d}", S)
put("actTauMs", 1000 * xdwa["rows"][0]["governor_tau_s"], "{:.0f}", S)
put("xdWaStableFirst", sum(r["stable_at_fixed_cct"] for r in xdwa["rows"] if abs(r["dt_s"] - 1 / 240) < 1e-9), "{:d}", S)
put("xdWaStableSecond", sum(r["stable_at_fixed_cct"] for r in xdwa["rows"] if abs(r["dt_s"] - 1 / 480) < 1e-9), "{:d}", S)
put("xdWaDtN", len(set(r["dt_s"] for r in xdwa["rows"])), "{:d}", S)

S = "results/e31/gov_tau.json"; gov = J("e31", "gov_tau.json")
put("govN", len(gov["buses"]), "{:d}", S)
taus = sorted(set(r["governor_tau_s"] for r in gov["rows"]))
put("govTauList", ", ".join("%.1f" % x for x in taus), source=S)
for tau, tag in ((0.1, "One"), (0.2, "Two")):
    for controller, ctag in (("droop", "Droop"), ("K60", "Wa")):
        put("govStable" + tag + ctag, sum(r["stable_at_fixed_cct"] for r in gov["rows"]
                                           if abs(r["governor_tau_s"] - tau) < 1e-9 and r["controller"] == controller), "{:d}", S)

# ==== E17
S = "results/e17/e17_kaggle_summary.json"; e17 = J("e17", "e17_kaggle_summary.json")["summary_lines"]
lvl = [l for l in e17 if "c_excl" in l][0]
put("eSeventeenLevel", float(lvl.split("c_excl=")[1].split(",")[0]), "{:.3f}", S)
put("eSeventeenAlpha", 100 * float(lvl.split("alpha_excl=")[1].split()[0]), "{:.1f}", S)
put("eSeventeenCells", int([l for l in e17 if l.startswith("[main]")][0].split("cells=")[1].split(",")[0]), "{:,d}", S)

# ==== per-bus appendix table
an = {r["bus"]: r for r in e24["cct_table"]}; W60 = rows(J("e22", "cct_wa_k60_d0.5_w4.json"))
with open(os.path.join(HERE, "bus_table.tex"), "w") as f:
    f.write("\\begin{tabular}{r|cccc|cc|cc}\\toprule\n & \\multicolumn{4}{c|}{droop, classical} & \\multicolumn{2}{c|}{wide-area $K_{60}$, classical} & \\multicolumn{2}{c}{ANDES full order}\\\\\n"
            "bus & simulated & region $\\beta{=}1$ & region $\\beta{=}0.1$ & validated & simulated & proved & droop & wide-area\\\\\\midrule\n")
    cap = lambda v, c: ("$\\geq$%.0f" % ms(v)) if c else "%.0f" % ms(v)
    for r in brows:
        b = r["bus"]; hz = cb["fault_horizon_s"]
        f.write("%d & %s & %.0f & %s & %s & %s & %.0f & %s & %s \\\\\n" % (
            b, cap(r["sim_cct_s"], r["sim_capped"]), ms(r["cert_sector_adaptive_b1"]),
            cap(min(r["cert_sector_adaptive_b0.1"], hz), r["cert_sector_adaptive_b0.1"] >= hz),
            cap(r19[b]["proved_cct_s"], r19[b]["proved_cct_s"] >= 1), cap(W60[b]["sim_cct_s"], W60[b]["sim_capped"]), ms(W60[b]["cert_cct_s"]),
            ("$\\geq$%.0f" % ms(an[b]["andes_droop_cct_s"])) if an[b]["andes_droop_capped"] else "%.1f" % ms(an[b]["andes_droop_cct_s"]),
            ("$\\geq$%.0f" % ms(an[b]["andes_wa_cct_s"])) if an[b]["andes_wa_capped"] else "%.1f" % ms(an[b]["andes_wa_cct_s"])))
    f.write("\\bottomrule\\end{tabular}\n")

# ---- E25d: small-signal decay time constant under latency (results/e25/decay_latency.json)
_dl = {(r["K"], r["latency_ms"]): r["decay_tc_s"] for r in J("e25", "decay_latency.json")}
for nm, key in [("dcKnZero", ("kn24_q0.02", 0)), ("dcKnOneFifty", ("kn24_q0.02", 150)), ("dcKnTwoFifty", ("kn24_q0.02", 250)),
                ("dcWrOneFifty", ("wr_k60d07_a0.2", 150)), ("dcWrZero", ("wr_k60d07_a0.2", 0))]:
    put(nm, _dl[key], "{:.2f}", "results/e25/decay_latency.json")

with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    f.write("% generated by make_numbers.py from results/; do not edit\n")
    for k, v in m.items(): f.write("\\newcommand{\\N%s}{%s}\n" % (k, v))
with open(os.path.join(HERE, "numbers_sources.txt"), "w") as f:
    for k in m: f.write("\\N%s = %s    <- %s\n" % (k, m[k], src.get(k, "")))
print(len(m), "macros;", sum(v == PEND for v in m.values()), "pending")

