"""Paper figures, read only from results/ (and smallsig_merged.json written by make_numbers.py from results/e25).
Grayscale only (#111111, #8a8a8a, #cfcfcf, white), TeX Gyre Heros, no top/right spines, TrueType (Type 42) fonts.
Extends status_dec27/make_figs.py. Run after make_numbers.py.
"""
import json, os, glob, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); R = os.path.join(ROOT, "results")
for f in ("regular", "bold", "italic"): fm.fontManager.addfont(os.path.join(H, f"texgyreheros-{f}.otf"))
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Heros",
                     "mathtext.it": "TeX Gyre Heros:italic", "mathtext.bf": "TeX Gyre Heros:bold", "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.fontsize": 7.5})
K0, K1, K2 = "#111111", "#8a8a8a", "#cfcfcf"
J = lambda *p: json.load(open(os.path.join(R, *p)))
ex = lambda *p: os.path.exists(os.path.join(R, *p))
rows = lambda d: {r["bus"]: r for r in d["rows"]}
ms = 1e3


def save(fig, name):
    fig.savefig(os.path.join(H, name + ".pdf")); fig.savefig(os.path.join(H, name + ".png"), dpi=130); plt.close(fig)


def label(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- 0. method pipeline (block diagram)
fig, ax = plt.subplots(figsize=(7.2, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")


def box(x, y, w, h, title, body, fill="white", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fill, ec=K0, lw=lw))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=K0)
    ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=6.6, color=K0, linespacing=1.25)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=K0, lw=0.8, ls=ls, mutation_scale=8))


box(0.5, 21, 17, 17, "Model", "NE39 rebuilt from\nMATPOWER case39,\nKron-reduced, lossy;\nsaturating droop;\nfault-on networks", fill=K2)
box(21, 21, 18, 17, "Sector bounds", "every line coupling and\nevery limiter bounded\nin a sector on a box;\nboxes adapted to\nthe proved set")
box(42.5, 21, 18, 17, "Convex synthesis", "Q-form LMI, linear in\n(Q, T, Y), Y = KQ;\nmax log det Q;\noptional gain-norm\nbound and cone")
box(64, 21, 16, 17, "Interval proof", "float certificate taken\nas exact data; interval\nCholesky of every\nLMI and box matrix")
box(83, 21, 16.5, 17, "Statements", "invariant region;\nproved CCT at each\nbus fault; N-1;\ninertia range;\nload steps")
box(21, 1.5, 18, 14.5, "Validated\nintegration", "Lohner/Taylor enclosure\nof the fault-on and\npost-fault flow until it\nenters the proved set")
box(42.5, 1.5, 18, 14.5, "Latency test", "exact lifted small-signal\nmap of PMU sampling,\nhold and latency;\nsimulated CCT")
box(64, 1.5, 35.5, 14.5, "Checks outside the proof", "full-order ANDES (GENROU, exciters,\nstabilizers): clear each fault at its proved\nCCT and test; sampling of the real\nsaturating dynamics; simulated region")
arrow(18.2, 29.5, 20.6, 29.5); arrow(39.6, 29.5, 42.1, 29.5); arrow(61.1, 29.5, 63.6, 29.5); arrow(80.6, 29.5, 82.6, 29.5)
arrow(70, 20.6, 70, 16.6); arrow(30, 16.5, 30, 20.6); arrow(51.5, 20.6, 51.5, 16.6)
ax.text(51.5, 39.4, "certificate in the loop: the controller gain K and its proof come out of one problem", ha="center", fontsize=6.8, color=K1, style="italic")
save(fig, "fig_pipeline")

# ---------------------------------------------------------------- 1. proved region: coverage and per-coordinate extent
roa = J("e15", "true_roa_full.json"); uni = J("e16", "check.json")
c1 = J("e16", "check_adapt_P_b1_d0.5_w0.1_aw.json"); c01 = J("e16", "check_adapt_P_b0.1_d0.7_w0.6_aw.json")
pop = J("e16", "popov_summary.json")["beta_0.1"]["eval"]; fam = J("e16", "fam_eval.json")["family_union"]
a1 = J("e16", "adapt_b1_d0.5_w0.1_aw.json"); a01 = J("e16", "adapt_b0.1_d0.7_w0.6_aw.json"); rb = J("e16", "robustM_b0.1_k0.7-1.3.json")
wa = J("e22", "wa_k60_d0.5_w4.json"); dr = J("e22", "wa_k0_d0.5_w4.json")
nn = J("e16", "nnctrl_analysis.json")["rnn_lyap_fixed_seed0.pt"]
txt = open(os.path.join(ROOT, "src", "data.py")).read()
umax = np.array([float(x) for x in re.search(r"MAX_ACTION = np.array\(\s*\[([^\]]*)\]", txt).group(1).replace("\n", " ").split(",")])
wsat = umax / np.array(nn["droop_gain"])
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axs[0]
items = [("Taylor", 100 * roa["coverage_ratio_median"], None, None),
         ("uniform", 100 * uni["coverage_e16_median"], 100 * uni["coverage_e16_min"], 100 * uni["coverage_e16_max"]),
         (r"$\beta=1$", 100 * c1["coverage_e16_median"], 100 * c1["coverage_e16_min"], 100 * c1["coverage_e16_max"]),
         (r"$\beta=0.1$", 100 * c01["coverage_e16_median"], 100 * c01["coverage_e16_min"], 100 * c01["coverage_e16_max"]),
         ("L-P", 100 * pop["coverage_median"], 100 * pop["coverage_min"], 100 * pop["coverage_max"]),
         ("family", 100 * fam["test_median"], None, 100 * fam["test_max"])]
x = np.arange(len(items))
ax.bar(x, [i[1] for i in items], 0.62, color=[K2, K2, K1, K0, K1, K1], edgecolor=K0, lw=0.5)
for xi, (_, mdn, lo, hi) in zip(x, items):
    if lo is not None or hi is not None:
        ax.plot([xi, xi], [lo if lo is not None else mdn, hi], color=K0, lw=0.8); ax.plot([xi - 0.12, xi + 0.12], [hi, hi], color=K0, lw=0.8)
        if lo is not None: ax.plot([xi - 0.12, xi + 0.12], [lo, lo], color=K0, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items], fontsize=6.6, rotation=35, ha="right"); ax.set_ylabel("coverage along a direction (%)")
ax.text(0, 100 * roa["coverage_ratio_median"] + 1.0, "%.2f" % (100 * roa["coverage_ratio_median"]), ha="center", fontsize=6.2)
label(ax, "a")
for ax, key, lab, idx in ((axs[1], "rel_angle_extent_rad", "relative angle extent (rad)", np.arange(2, 11)),
                          (axs[2], "freq_extent_hz", "frequency extent (Hz)", np.arange(1, 11))):
    ax.plot(idx, a1[key], "o-", color=K1, ms=3.2, lw=1.1, label=r"droop, $\beta=1$")
    ax.plot(idx, a01[key], "o-", color=K0, ms=3.2, lw=1.3, label=r"droop, $\beta=0.1$")
    ax.plot(idx, rb[key], "s--", color=K0, mfc="white", ms=3.0, lw=0.9, label=r"droop, $\beta=0.1$, inertia $\pm$30%")
    ax.plot(idx, wa[key], "^:", color=K1, mfc="white", ms=3.4, lw=1.0, label="wide-area $K_{60}$ (uniform boxes)")
    ax.set_xlabel("generator"); ax.set_ylabel(lab); ax.set_ylim(bottom=0); ax.set_xticks(idx)
axs[2].scatter(np.arange(1, 11), wsat, marker="_", s=60, color=K0, lw=1.2, zorder=5, label="droop saturation frequency")
hh, ll = axs[2].get_legend_handles_labels(); fig.legend(hh, ll, frameon=False, fontsize=6.8, ncol=3, loc="lower center", bbox_to_anchor=(0.62, -0.01))
label(axs[1], "b"); label(axs[2], "c")
fig.tight_layout(w_pad=1.0, rect=(0, 0.11, 1, 1)); save(fig, "fig_region")

# ---------------------------------------------------------------- 2. droop: per-bus simulated and proved CCT (39 faults)
cb = J("e16", "cct_bus.json"); e19 = rows(J("e19", "cct19.json")); hz = cb["fault_horizon_s"]
br = cb["rows"]; b = np.array([r["bus"] for r in br])
fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.axhspan(50, 100, color=K2, alpha=0.6, lw=0, zorder=0, label="typical primary clearing, 3 to 6 cycles")
ax.bar(b - 0.2, [ms * r["sim_cct_s"] for r in br], 0.4, color=K1, label="simulated CCT (1000: stable at the 1 s cap)")
ax.bar(b + 0.2, [ms * min(r["cert_sector_adaptive_b0.1"], hz) for r in br], 0.4, color="white", edgecolor=K0, lw=0.6, label=r"proved, region certificate ($\beta=0.1$)")
ax.scatter(b, [ms * e19[x]["proved_cct_s"] for x in b], marker="_", s=70, color=K0, lw=1.6, zorder=5, label="proved, validated integration")
ax.set_xlabel("faulted bus"); ax.set_ylabel("critical clearing time (ms)"); ax.set_xlim(0.3, 39.7); ax.set_ylim(0, 1330); ax.set_xticks(range(1, 40, 2))
ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.8)
fig.tight_layout(); save(fig, "fig_cct")

# ---------------------------------------------------------------- 3. validated integration vs simulation
e19r = J("e19", "cct19.json")["rows"]; unc = [r for r in e19r if not r["sim_capped"]]
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.scatter([ms * r["sim_cct_s"] for r in unc], [ms * r["proved_cct_s"] for r in unc], s=14, color=K0, label="validated integration", zorder=3)
ax.scatter([ms * r["sim_cct_s"] for r in unc], [ms * r["e16_cert_s"] for r in unc], s=14, facecolor="white", edgecolor=K0, label=r"region certificate, $\beta=0.1$", zorder=3)
mx = max(ms * r["sim_cct_s"] for r in unc); ax.plot([0, mx * 1.03], [0, mx * 1.03], "--", color=K1, lw=0.8)
ax.set_xlabel("simulated CCT (ms)"); ax.set_ylabel("proved CCT (ms)"); ax.legend(frameon=False, loc="upper left"); ax.set_xlim(0); ax.set_ylim(0)
fig.tight_layout(); save(fig, "fig_e19")

# ---------------------------------------------------------------- 4. classical model: droop vs wide-area per bus
drr = rows(J("e22", "cct_wa_k0_d0.5_w4.json")); war = rows(J("e22", "cct_wa_k60_d0.5_w4.json"))
bus = sorted([x for x in drr if not drr[x]["sim_capped"]], key=lambda x: drr[x]["sim_cct_s"])
x = np.arange(len(bus)); w = 0.2
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.bar(x - 1.5 * w, [ms * drr[q]["sim_cct_s"] for q in bus], w, color=K1, label="droop, simulated")
ax.bar(x - 0.5 * w, [ms * war[q]["sim_cct_s"] for q in bus], w, color=K0, label="wide-area, simulated")
ax.bar(x + 0.5 * w, [ms * drr[q]["cert_cct_s"] for q in bus], w, color=K2, edgecolor=K1, lw=0.5, label="droop, proved")
ax.bar(x + 1.5 * w, [ms * war[q]["cert_cct_s"] for q in bus], w, color="white", edgecolor=K0, lw=0.7, label="wide-area, proved")
ax.set_xticks(x); ax.set_xticklabels([str(q) for q in bus], fontsize=7); ax.set_xlabel("faulted bus (droop simulated CCT below the 1 s cap), sorted by droop CCT")
ax.set_ylabel("critical clearing time (ms)"); ax.set_ylim(0, 1180); ax.legend(frameon=False, ncol=4, loc="upper left")
fig.tight_layout(); save(fig, "fig_classical")

# ---------------------------------------------------------------- 5. ANDES full order
e24 = J("e24", "summary.json")["cct_table"]; e20 = J("e20", "summary.json")["full_xd2"]["cct_table"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
xs = [ms * r["andes_droop_cct_s"] for r in e24]; ys = [ms * r["andes_wa_cct_s"] for r in e24]
ax.scatter(xs, ys, s=14, color=K0, zorder=3); ax.plot([250, 1020], [250, 1020], "--", color=K1, lw=0.8)
ax.set_xlabel("droop CCT, ANDES full order (ms)"); ax.set_ylabel("wide-area CCT, ANDES full order (ms)")
ax.text(640, 330, "above the line:\nwide-area is longer", fontsize=7, color=K1); label(ax, "a")
ax = axs[1]
ax.scatter([ms * r["wa_cert_cct_s"] for r in e24], [ms * r["andes_wa_cct_s"] for r in e24], s=14, color=K0, label="wide-area $K_{60}$", zorder=3)
ax.scatter([ms * r["proved_b0p1_s"] for r in e20], [ms * r["andes_cct_s"] for r in e20], s=14, facecolor="white", edgecolor=K0, label=r"droop ($\beta=0.1$ certificate)", zorder=3)
ax.plot([0, 1020], [0, 1020], "--", color=K1, lw=0.8)
ax.set_xlabel("proved CCT, classical model (ms)"); ax.set_ylabel("CCT in ANDES full order (ms)"); ax.set_xlim(0, 1050); ax.set_ylim(0, 1050)
ax.legend(frameon=False, loc="lower right"); label(ax, "b")
fig.tight_layout(); save(fig, "fig_andes")

# ---------------------------------------------------------------- 6. latency: simulated worst-bus CCT and exact small-signal margin
def summ(f): return J("e22", f)["summary"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
drmin = ms * min(r["sim_cct_s"] for r in drr.values())
ax.axhline(drmin, color=K1, ls=":", lw=1); ax.text(255, drmin + 12, "droop (no communication)", fontsize=6.8, color=K1, ha="right")
series = [("$K_{60}$, full gain", "cctdelay_k60_tau{}_pmu50.json", [0, 50, 100, 200, 300], K0, "o-", "white"),
          ("$0.5\\,K_{60}'$", "cctdelay_wr_k60d07_a0.5_tau{}.json", [0, 100, 150], K1, "D-", K1),
          ("$0.3\\,K_{60}'$", "cctdelay_wr_k60d07_a0.3_tau{}.json", [0, 100, 150], K1, "v-", "white"),
          ("$0.2\\,K_{60}'$", "cctdelay_wr_k60d07_a0.2_tau{}.json", [0, 100, 150], K0, "s-", K0)]
wn = sorted(glob.glob(os.path.join(R, "e22", "cctdelay_wn_*_tau0.json")))
for t in wn:
    stem = os.path.basename(t)[len("cctdelay_"):-len("_tau0.json")]
    series.append(("norm-bounded " + stem.replace("wn_", "").replace("_", " "), "cctdelay_" + stem + "_tau{}.json", [0, 100, 150, 250], K0, "^--", "white"))
for lab, pat, taus, col, st, mfc in series:
    pts = [(t, ms * summ(pat.format(t))["min_sim_s"]) for t in taus if ex("e22", pat.format(t))]
    if pts: ax.plot(*zip(*pts), st, color=col, mfc=mfc, ms=4, lw=1, label=lab)
if not wn:
    ax.text(200, 480, "norm-bounded designs: PENDING\n(interval proofs and latency runs)", fontsize=6.8, color=K0, ha="center",
            bbox=dict(fc="white", ec=K1, lw=0.6, boxstyle="round,pad=0.3"))
ax.set_xlabel("PMU latency (ms), 50 Hz reporting"); ax.set_ylabel("worst-bus simulated CCT (ms)"); ax.set_ylim(-15, 560)
ax.legend(frameon=False, fontsize=6.8, loc="center right", bbox_to_anchor=(1.0, 0.42)); label(ax, "a")
ax = axs[1]
ss = json.load(open(os.path.join(H, "smallsig_merged.json")))
for kf, lab, st, mfc in (("wa_k60_d0.5_w4_K.npy", "$\\alpha K_{60}$", "o-", "white"), ("wa_k60_d0.7_w4_K.npy", "$\\alpha K_{60}'$", "s-", K0),
                          ("wa_k20_d0.5_w4_K.npy", "$\\alpha K_{20}$", "D:", K1)):
    pts = sorted([(r["K_norm2"], r["max_stable_latency_ms"], r["first_unstable_latency_ms"] is None) for r in ss if r["K"] == kf])
    if not pts: continue
    ax.plot([p[0] for p in pts], [p[1] for p in pts], st, color=K0 if mfc != K1 else K1, mfc=mfc, ms=3.6, lw=0.9, label=lab + ", $\\alpha$ = 0.1 to 1")
    for p in pts:
        if p[2]: ax.annotate("", xy=(p[0], p[1] + 22), xytext=(p[0], p[1] + 3), arrowprops=dict(arrowstyle="-|>", color=K1, lw=0.6, mutation_scale=6))
knp = [(r["K_norm2"], r["max_stable_latency_ms"], r["first_unstable_latency_ms"] is None) for r in ss if r["K"].startswith("kn")]
ax.scatter([p[0] for p in knp], [p[1] for p in knp], marker="^", s=26, color=K0, zorder=4, label="norm-bounded synthesis")
for p in knp:
    if p[2]: ax.annotate("", xy=(p[0], p[1] + 22), xytext=(p[0], p[1] + 3), arrowprops=dict(arrowstyle="-|>", color=K0, lw=0.6, mutation_scale=6))
ax.set_xlabel(r"gain norm $\|K\|_2$"); ax.set_ylabel("largest stable latency (ms)"); ax.set_ylim(0, 345)
ax.text(0.98, 0.98, "arrow: stable to the end of the latency grid", transform=ax.transAxes, fontsize=6.3, color=K1, ha="right", va="top")
ax.legend(frameon=False, fontsize=6.6, loc="lower left"); label(ax, "b")
fig.tight_layout(); save(fig, "fig_delay")
print("figures written")
