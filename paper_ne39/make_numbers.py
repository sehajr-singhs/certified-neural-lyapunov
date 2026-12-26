"""Writes numbers.tex (LaTeX macros) and the figures from the result JSONs, so the paper holds no hand-typed number."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(HERE), "results")
J = lambda *p: json.load(open(os.path.join(R, *p)))

q13 = J("e13", "quad_cert_full.json")["final"]
roa = J("e15", "true_roa_full.json")
uni = J("e16", "check.json")                                 # uniform boxes, beta 1
a1 = J("e16", "adapt_b1_d0.5_w0.1_aw.json"); a01 = J("e16", "adapt_b0.1_d0.7_w0.6_aw.json")
c1 = J("e16", "check_adapt_P_b1_d0.5_w0.1_aw.json"); c01 = J("e16", "check_adapt_P_b0.1_d0.7_w0.6_aw.json")
cct1 = J("e16", "cct_adapt_P_b1_d0.5_w0.1_aw.json"); cct01 = J("e16", "cct_adapt_P_b0.1_d0.7_w0.6_aw.json")
cct_u = J("e16", "cct.json")
eq = J("e16", "lure_q.json")

m = {}
def put(k, v, fmt="{:.3g}"): m[k] = fmt.format(v) if not isinstance(v, str) else v
put("eqres", eq["equilibrium_residual"], "{:.1e}")
put("rhoE", "%.2f\\times10^{%d}" % (q13["rho"] / 10 ** np.floor(np.log10(q13["rho"])), np.floor(np.log10(q13["rho"]))))
put("covE", 100 * roa["coverage_ratio_median"], "{:.2f}")
put("strueMed", roa["s_true_median"], "{:.2f}")
put("covU", 100 * uni["coverage_e16_median"], "{:.1f}")
put("covA", 100 * c1["coverage_e16_median"], "{:.1f}")
put("covB", 100 * c01["coverage_e16_median"], "{:.1f}")
put("gainA", c1["gain_median"], "{:.0f}"); put("gainB", c01["gain_median"], "{:.0f}")
put("chkA", c1["sample_check_max"], "{:.2f}"); put("chkB", c01["sample_check_max"], "{:.2f}")
for tag, a in (("A", a1), ("B", a01)):
    ang, fr = a["rel_angle_extent_rad"], a["freq_extent_hz"]
    put("angMin" + tag, min(ang), "{:.2f}"); put("angMax" + tag, max(ang), "{:.2f}")
    put("frMin" + tag, min(fr), "{:.2f}"); put("frMax" + tag, max(fr), "{:.2f}")
    put("frOne" + tag, fr[0], "{:.2f}")
    put("ld" + tag, a["final_logdet"], "{:.1f}")
head1 = 0.0144
put("satx", a1["freq_extent_hz"][0] / head1, "{:.0f}")
r1 = [r for r in cct1["rows"]]; r01 = [r for r in cct01["rows"]]
mid = lambda rows: [r for r in rows if 2 <= r["fault_gen"] <= 9]
put("cctMinA", 1000 * min(r["cert_cct_e16_s"] for r in r1), "{:.0f}")
put("cctMinB", 1000 * min(r["cert_cct_e16_s"] for r in r01), "{:.0f}")
put("cctMaxMidB", 1000 * max(r["cert_cct_e16_s"] for r in mid(r01)), "{:.0f}")
put("simMin", 1000 * min(r["sim_cct_s"] for r in mid(r01)), "{:.0f}")
put("simMax", 1000 * max(r["sim_cct_s"] for r in mid(r01)), "{:.0f}")
put("ratioA", 100 * cct1["summary"]["median_ratio_e16"], "{:.0f}")
put("ratioB", 100 * cct01["summary"]["median_ratio_e16"], "{:.0f}")
put("cctUmin", 1000 * min(r["cert_cct_e16_s"] for r in cct_u["rows"]), "{:.0f}")
put("cctEmax", 1000 * max(r["cert_cct_e13_s"] for r in cct_u["rows"]), "{:.0f}")

with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    for k, v in m.items():
        f.write("\\newcommand{\\N%s}{%s}\n" % (k, v))

# CCT table rows
with open(os.path.join(HERE, "cct_table.tex"), "w") as f:
    f.write("\\begin{tabular}{rccccc}\\toprule\n")
    f.write("fault at & simulated & Taylor quad. & sector, uniform, $\\beta{=}1$ & sector, adaptive, $\\beta{=}1$ & sector, adaptive, $\\beta{=}0.1$\\\\\\midrule\n")
    for ru, ra, rb in zip(cct_u["rows"], r1, r01):
        sim = ("$>$%.1f" % ru["sim_cct_s"]) if ru["sim_capped_at_horizon"] else "%.3f" % ru["sim_cct_s"]
        cb = ("$\\geq$%.1f" % rb["cert_cct_e16_s"]) if rb["cert_cct_e16_s"] >= 1.0 else "%.3f" % rb["cert_cct_e16_s"]
        f.write("%d & %s & %.3f & %.3f & %.3f & %s \\\\\n" % (ru["fault_gen"], sim, ru["cert_cct_e13_s"], ru["cert_cct_e16_s"], ra["cert_cct_e16_s"], cb))
    f.write("\\bottomrule\\end{tabular}\n")

# Figure 1: certified vs simulated CCT per fault (one axis, seconds)
cols = ["#2a6fdb", "#e07b39", "#3a9d5d", "#8a8f98"]
g = np.arange(1, 11); w = 0.2
fig, ax = plt.subplots(figsize=(7.2, 3.0))
sim = [min(r["sim_cct_s"], 1.5) for r in cct_u["rows"]]
ax.bar(g - 1.5 * w, sim, w, color=cols[3], label="simulated CCT (1.5 = stable to horizon)")
ax.bar(g - 0.5 * w, [r["cert_cct_e16_s"] for r in cct_u["rows"]], w, color=cols[0], label="proved, uniform boxes, $\\beta=1$")
ax.bar(g + 0.5 * w, [r["cert_cct_e16_s"] for r in r1], w, color=cols[1], label="proved, adaptive boxes, $\\beta=1$")
ax.bar(g + 1.5 * w, [min(r["cert_cct_e16_s"], 1.5) for r in r01], w, color=cols[2], label="proved, adaptive boxes, $\\beta=0.1$")
ax.set_xticks(g); ax.set_xlabel("faulted generator"); ax.set_ylabel("clearing time (s)")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center")
ax.set_ylim(0, 1.75)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_cct.pdf")); fig.savefig(os.path.join(HERE, "fig_cct.png"), dpi=160)

# Figure 2: per-generator certified extents (angles relative to gen 1, frequencies)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, key, lab in ((axs[0], "rel_angle_extent_rad", "relative angle extent (rad)"), (axs[1], "freq_extent_hz", "frequency extent (Hz)")):
    for c, (a, nm) in zip(cols[1:3], ((a1, "$\\beta=1$"), (a01, "$\\beta=0.1$"))):
        v = a[key]; idx = np.arange(2, 11) if key.startswith("rel") else np.arange(1, 11)
        ax.plot(idx, v, "o-", color=c, ms=4, lw=2, label=nm)
    ax.set_xlabel("generator"); ax.set_ylabel(lab); ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eeeeee")
axs[1].axhline(head1, color="#555555", lw=1, ls="--"); axs[1].text(1.2, head1 + 0.03, "gen 1 droop saturates", fontsize=7)
axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_extent.pdf")); fig.savefig(os.path.join(HERE, "fig_extent.png"), dpi=160)
print(json.dumps(m, indent=0))
