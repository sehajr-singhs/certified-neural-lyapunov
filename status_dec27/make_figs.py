"""Status-note figures, read only from results/*.json (grayscale, same style as the certify-or-defer page)."""
import json, os, glob
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(H), "results")
for f in ("regular", "bold"): fm.fontManager.addfont(os.path.join(H, f"texgyreheros-{f}.otf"))
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
K0, K1, K2 = "#111111", "#8a8a8a", "#cfcfcf"
J = lambda *p: json.load(open(os.path.join(R, *p)))
rows = lambda d: {r["bus"]: r for r in d["rows"]}
dr = rows(J("e22", "cct_wa_k0_d0.5_w4.json")); wa = rows(J("e22", "cct_wa_k60_d0.5_w4.json"))
nums = {}

# 1. classical model: per-bus simulated and proved CCT, droop vs wide-area (buses where droop is below the 1 s cap)
bus = sorted([b for b in dr if not dr[b]["sim_capped"]], key=lambda b: dr[b]["sim_cct_s"])
x = np.arange(len(bus)); w = 0.2
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.bar(x - 1.5 * w, [1e3 * dr[b]["sim_cct_s"] for b in bus], w, color=K1, label="droop, simulated")
ax.bar(x - 0.5 * w, [1e3 * wa[b]["sim_cct_s"] for b in bus], w, color=K0, label="wide-area, simulated")
ax.bar(x + 0.5 * w, [1e3 * dr[b]["cert_cct_s"] for b in bus], w, color=K2, edgecolor=K1, lw=0.5, label="droop, proved")
ax.bar(x + 1.5 * w, [1e3 * wa[b]["cert_cct_s"] for b in bus], w, color="white", edgecolor=K0, lw=0.8, label="wide-area, proved")
ax.set_xticks(x); ax.set_xticklabels([str(b) for b in bus], fontsize=8); ax.set_xlabel("faulted bus (droop CCT below the 1 s cap)")
ax.set_ylabel("critical clearing time (ms)"); ax.set_ylim(0, 1180); ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_classical.pdf")); fig.savefig(os.path.join(H, "fig_classical.png"), dpi=110); plt.close(fig)

# 2. ANDES full order: wide-area vs droop CCT per bus
e24 = J("e24", "summary.json")["cct_table"]
fig, ax = plt.subplots(figsize=(3.6, 3.4))
xs = [1e3 * r["andes_droop_cct_s"] for r in e24]; ys = [1e3 * r["andes_wa_cct_s"] for r in e24]
ax.scatter(xs, ys, s=14, color=K0); ax.plot([250, 1000], [250, 1000], "--", color=K1, lw=0.8)
ax.set_xlabel("droop CCT, ANDES full order (ms)"); ax.set_ylabel("wide-area CCT, ANDES (ms)")
ax.text(600, 330, "above the line:\nwide-area is longer", fontsize=8, color=K1)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_andes.pdf")); fig.savefig(os.path.join(H, "fig_andes.png"), dpi=110); plt.close(fig)

# 3. communication latency: worst-bus simulated CCT vs latency (PMU at 50 Hz)
def summ(f): return J("e22", f)["summary"]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.axhline(1e3 * min(r["sim_cct_s"] for r in dr.values()), color=K1, ls=":", lw=1); ax.text(160, 1e3 * min(r["sim_cct_s"] for r in dr.values()) - 22, "droop (no communication)", fontsize=8, color=K1)
series = [("full gain K60", "cctdelay_k60_tau{}_pmu50.json", [0, 50, 100, 200, 300], K0, "o-"),
          ("0.2 x K60 (d0.7)", "cctdelay_wr_k60d07_a0.2_tau{}.json", [0, 100, 150], K1, "s-")]
for t in sorted(glob.glob(os.path.join(R, "e22", "cctdelay_wn_*_tau0.json"))):
    stem = os.path.basename(t)[len("cctdelay_"):-len("_tau0.json")]
    series.append((stem.replace("wn_", "norm-bounded ").replace("_q", ", q "), "cctdelay_" + stem + "_tau{}.json", [0, 100, 150, 250], K0, "^--"))
for lab, pat, taus, col, st in series:
    pts = [(t, 1e3 * summ(pat.format(t))["min_sim_s"]) for t in taus if os.path.exists(os.path.join(R, "e22", pat.format(t)))]
    if pts: ax.plot(*zip(*pts), st, color=col, ms=4, lw=1, label=lab)
ax.set_xlabel("PMU latency (ms), 50 Hz reporting"); ax.set_ylabel("worst-bus simulated CCT (ms)")
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(H, "fig_delay.pdf")); fig.savefig(os.path.join(H, "fig_delay.png"), dpi=110); plt.close(fig)

# 4. validated integration: proved CCT over simulated CCT per bus
e19 = J("e19", "cct19.json")["rows"]
unc = [r for r in e19 if not r["sim_capped"]]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.scatter([1e3 * r["sim_cct_s"] for r in unc], [1e3 * r["proved_cct_s"] for r in unc], s=14, color=K0, label="validated integration (E19)")
ax.scatter([1e3 * r["sim_cct_s"] for r in unc], [1e3 * r["e16_cert_s"] for r in unc], s=14, facecolor="white", edgecolor=K0, label="region certificate (E16)")
m = max(1e3 * r["sim_cct_s"] for r in unc); ax.plot([0, m], [0, m], "--", color=K1, lw=0.8)
ax.set_xlabel("simulated CCT (ms)"); ax.set_ylabel("proved CCT (ms)"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_e19.pdf")); fig.savefig(os.path.join(H, "fig_e19.png"), dpi=110); plt.close(fig)
print("figures written")
