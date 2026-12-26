"""Writes numbers.tex (LaTeX macros), the tables and the figures from the result JSONs, so the paper holds no hand-typed
number. Optional results (N-1 line trips, inertia-scaled bus faults) are included when their JSON files exist."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(HERE), "results")
J = lambda *p: json.load(open(os.path.join(R, *p)))
ex = lambda *p: os.path.exists(os.path.join(R, *p))
m = {}
def put(k, v, fmt="{:.3g}"): m[k] = v if isinstance(v, str) else fmt.format(v)
def sci(x): e = int(np.floor(np.log10(x))); return "%.2f\\times10^{%d}" % (x / 10 ** e, e)

# ---- certificates: size and checks
q13 = J("e13", "quad_cert_full.json")["final"]; roa = J("e15", "true_roa_full.json")
uni = J("e16", "check.json")
a1 = J("e16", "adapt_b1_d0.5_w0.1_aw.json"); a01 = J("e16", "adapt_b0.1_d0.7_w0.6_aw.json")
c1 = J("e16", "check_adapt_P_b1_d0.5_w0.1_aw.json"); c01 = J("e16", "check_adapt_P_b0.1_d0.7_w0.6_aw.json")
pop = J("e16", "popov_summary.json"); eq = J("e16", "lure_q.json")
put("eqres", eq["equilibrium_residual"], "{:.1e}"); put("rhoE", sci(q13["rho"]))
put("covE", 100 * roa["coverage_ratio_median"], "{:.2f}"); put("covU", 100 * uni["coverage_e16_median"], "{:.1f}")
put("covA", 100 * c1["coverage_e16_median"], "{:.1f}"); put("covB", 100 * c01["coverage_e16_median"], "{:.1f}")
put("gainA", c1["gain_median"], "{:.0f}"); put("gainB", c01["gain_median"], "{:.0f}")
put("chkA", c1["sample_check_max"], "{:.2f}"); put("chkB", c01["sample_check_max"], "{:.2f}")
put("covLPB", 100 * pop["beta_0.1"]["eval"]["coverage_median"], "{:.1f}"); put("covLPA", 100 * pop["beta_1"]["eval"]["coverage_median"], "{:.1f}")
for tag, a in (("A", a1), ("B", a01)):
    ang, fr = a["rel_angle_extent_rad"], a["freq_extent_hz"]
    put("angMin" + tag, min(ang), "{:.2f}"); put("angMax" + tag, max(ang), "{:.2f}")
    put("frMin" + tag, min(fr), "{:.2f}"); put("frMax" + tag, max(fr), "{:.2f}"); put("frOne" + tag, fr[0], "{:.2f}")
head1 = 0.0144
put("satx", a1["freq_extent_hz"][0] / head1, "{:.0f}")

# ---- 39 bus faults (rebuilt network)
cb = J("e16", "cct_bus.json"); rows = cb["rows"]; unc = [r for r in rows if not r["sim_capped"]]
put("nbusCapped", sum(r["sim_capped"] for r in rows), "{:d}"); put("nbusUnc", len(unc), "{:d}")
put("busSimMin", 1000 * min(r["sim_cct_s"] for r in unc), "{:.0f}"); put("busSimMax", 1000 * max(r["sim_cct_s"] for r in unc), "{:.0f}")
for key, tag in (("sector_adaptive_b1", "A"), ("sector_adaptive_b0.1", "B"), ("lurepostnikov_b0.1", "LP"), ("sector_uniform_b1", "U")):
    put("busMin" + tag, 1000 * min(r["cert_" + key] for r in rows), "{:.0f}")
    put("busMax" + tag, 1000 * max(r["cert_" + key] for r in rows), "{:.0f}")
    put("busRatio" + tag, 100 * np.median([r["cert_" + key] / r["sim_cct_s"] for r in unc]), "{:.0f}")
put("busTaylorMax", 1000 * max(r["cert_taylor_quad"] for r in rows), "{:.0f}")
put("busCyclesB", 60 * min(r["cert_sector_adaptive_b0.1"] for r in rows), "{:.1f}")
with open(os.path.join(HERE, "bus_table.tex"), "w") as f:
    f.write("\\begin{tabular}{rcccccc}\\toprule\nbus & simulated & Taylor & uniform $\\beta{=}1$ & adaptive $\\beta{=}1$ & adaptive $\\beta{=}0.1$ & L-P $\\beta{=}0.1$\\\\\\midrule\n")
    for r in rows:
        sim = ("$\\geq$%.1f" % r["sim_cct_s"]) if r["sim_capped"] else "%.3f" % r["sim_cct_s"]
        cell = lambda v: ("$\\geq$%.1f" % v) if v >= cb["fault_horizon_s"] else "%.3f" % v
        f.write("%d & %s & %.3f & %.3f & %.3f & %s & %s \\\\\n" % (r["bus"], sim, r["cert_taylor_quad"], r["cert_sector_uniform_b1"],
                r["cert_sector_adaptive_b1"], cell(r["cert_sector_adaptive_b0.1"]), cell(r["cert_lurepostnikov_b0.1"])))
    f.write("\\bottomrule\\end{tabular}\n")

# ---- N-1 line trips (optional)
lines = []
for fn in sorted(glob.glob(os.path.join(R, "e16", "cct_lines_b*.json"))):
    d = json.load(open(fn))
    for r in d["rows"]: r["beta"] = d["beta"]; lines.append(r)
m["haveLines"] = "1" if lines else "0"
if lines:
    by = {}
    for r in lines: by.setdefault(r["index"], {})[r["beta"]] = r
    ok01 = [r for r in lines if r["beta"] == 0.1 and r.get("cert_cct_s", -1) >= 0]; ok1 = [r for r in lines if r["beta"] == 1.0 and r.get("cert_cct_s", -1) >= 0]
    put("nLinesB", len(ok01), "{:d}"); put("nLinesA", len(ok1), "{:d}")
    if ok01:
        put("lineMinB", 1000 * min(r["cert_cct_s"] for r in ok01), "{:.0f}"); put("lineMaxB", 1000 * max(r["cert_cct_s"] for r in ok01), "{:.0f}")
        put("lineRatioB", 100 * np.median([r["ratio"] for r in ok01]), "{:.0f}")
    if ok1:
        put("lineMinA", 1000 * min(r["cert_cct_s"] for r in ok1), "{:.0f}"); put("lineRatioA", 100 * np.median([r["ratio"] for r in ok1]), "{:.0f}")
    with open(os.path.join(HERE, "lines_table.tex"), "w") as f:
        f.write("\\begin{tabular}{rlccc}\\toprule\n\\# & contingency & simulated & proved $\\beta{=}1$ & proved $\\beta{=}0.1$\\\\\\midrule\n")
        for i in sorted(by):
            b = by[i]; any_ = next(iter(b.values()))
            g = lambda bb: (("%.3f" % b[bb]["cert_cct_s"]) if b[bb]["cert_cct_s"] >= 0 else "none") if bb in b and "cert_cct_s" in b[bb] else "n/p"
            f.write("%d & %s & %.3f & %s & %s \\\\\n" % (i + 1, any_["label"].replace("-", "--"), any_["sim_cct_s"], g(1.0), g(0.1)))
        f.write("\\bottomrule\\end{tabular}\n")

# ---- inertia robustness
rob = {}
for nm in ("robustM_b0.1_k0.7-1.3", "robustM_b0.1_k0.85-1.15"):
    d = J("e16", nm + ".json"); rob[nm] = d
    t = "W" if "0.7" in nm else "N"
    put("robAngMin" + t, min(d["rel_angle_extent_rad"]), "{:.2f}"); put("robAngMax" + t, max(d["rel_angle_extent_rad"]), "{:.2f}")
    put("robFrMin" + t, min(d["freq_extent_hz"]), "{:.2f}"); put("robFrMax" + t, max(d["freq_extent_hz"]), "{:.2f}")
    put("robChk" + t, d["sample_check_max"], "{:.2f}")
kb = sorted(glob.glob(os.path.join(R, "e16", "cct_bus_k*.json")))
m["haveKappa"] = "1" if kb else "0"
krows = []
for fn in kb:
    d = json.load(open(fn)); kap = d["kappa"]
    for key in [k for k in d["rows"][0] if k.startswith("cert_robustM")]:
        mn = min(r[key] for r in d["rows"]); krows.append((kap, key.replace("cert_", "").replace("_P", ""), mn))
if krows:
    with open(os.path.join(HERE, "kappa_table.tex"), "w") as f:
        f.write("\\begin{tabular}{ccc}\\toprule\ninertia scale $\\kappa$ & certificate & min proved CCT over 39 bus faults (s)\\\\\\midrule\n")
        for kap, nm, mn in sorted(krows):
            f.write("%.2f & %s & %.3f \\\\\n" % (kap, "$\\pm$30\\%" if "0.7-1.3" in nm else "$\\pm$15\\%", mn))
        f.write("\\bottomrule\\end{tabular}\n")
    w = [mn for kap, nm, mn in krows if "0.7-1.3" in nm]
    put("kapMinW", 1000 * min(w), "{:.0f}")

# ---- negative results
nn = J("e16", "nnctrl_analysis.json")["rnn_lyap_fixed_seed0.pt"]
put("nnZero", sum(1 for a, b in zip(nn["slope_left"], nn["slope_right"]) if min(a, b) < 1e-6), "{:d}")
put("nnEig", nn["max_real_eig_lower_sector"], "{:.1e}")
e17 = J("e17", "e17_kaggle_summary.json")["summary_lines"]
lvl = [l for l in e17 if "c_excl" in l][0]
put("eSeventeenLevel", float(lvl.split("c_excl=")[1].split(",")[0]), "{:.3f}")
put("eSeventeenAlpha", 100 * float(lvl.split("alpha_excl=")[1].split()[0]), "{:.1f}")
put("eSeventeenCells", int([l for l in e17 if l.startswith("[main]")][0].split("cells=")[1].split(",")[0]), "{:,d}")

with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    for k, v in m.items():
        f.write("\\newcommand{\\N%s}{%s}\n" % (k, v))

# ---- figures
cols = ["#2a6fdb", "#e07b39", "#3a9d5d", "#8a8f98"]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
b = np.array([r["bus"] for r in rows]); hz = cb["fault_horizon_s"]
ax.bar(b - 0.3, [r["sim_cct_s"] for r in rows], 0.3, color=cols[3], label="simulated CCT (bar at %.1f s: stable to horizon)" % hz)
ax.bar(b, [r["cert_sector_adaptive_b1"] for r in rows], 0.3, color=cols[1], label="proved, adaptive, $\\beta=1$")
ax.bar(b + 0.3, [min(r["cert_sector_adaptive_b0.1"], hz) for r in rows], 0.3, color=cols[2], label="proved, adaptive, $\\beta=0.1$")
ax.axhspan(0.05, 0.1, color="#f2e6c9", zorder=0, label="typical breaker clearing, 50 to 100 ms")
ax.set_xlabel("faulted bus"); ax.set_ylabel("clearing time (s)"); ax.set_xlim(0.3, 39.7); ax.set_ylim(0, 1.25)
ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_cct.pdf")); fig.savefig(os.path.join(HERE, "fig_cct.png"), dpi=160)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, key, lab in ((axs[0], "rel_angle_extent_rad", "relative angle extent (rad)"), (axs[1], "freq_extent_hz", "frequency extent (Hz)")):
    for c, (a, nm) in zip(cols[1:3], ((a1, "$\\beta=1$"), (a01, "$\\beta=0.1$"))):
        idx = np.arange(2, 11) if key.startswith("rel") else np.arange(1, 11)
        ax.plot(idx, a[key], "o-", color=c, ms=4, lw=2, label=nm)
    d = rob["robustM_b0.1_k0.7-1.3"]; idx = np.arange(2, 11) if key.startswith("rel") else np.arange(1, 11)
    ax.plot(idx, d[key], "s--", color=cols[0], ms=3, lw=1.5, label="$\\beta=0.1$, inertia ±30%")
    ax.set_xlabel("generator"); ax.set_ylabel(lab); ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eeeeee")
axs[1].axhline(head1, color="#555555", lw=1, ls="--"); axs[1].text(1.2, head1 + 0.03, "gen 1 droop saturates", fontsize=7)
axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_extent.pdf")); fig.savefig(os.path.join(HERE, "fig_extent.png"), dpi=160)
print(json.dumps(m, indent=0))
