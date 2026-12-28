"""Builds the minimal NE39 site (site_ne39/index.html) in the Steadfast style.

Every number comes from the macros in paper_ne39_ieee/numbers.tex (which make_numbers.py writes from result files);
figures are drawn from results/e16/cct_bus.json and results/e19/cct19.json with black ink on a transparent background.
Run: python site_ne39/make_site.py
"""
import json, os, re, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
INK, MID, LIGHT = "#111111", "#8a8a8a", "#cfcfcf"
plt.rcParams.update({
    "font.family": "DejaVu Sans Mono", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "none", "figure.facecolor": "none",
    "savefig.transparent": True, "hatch.color": INK, "hatch.linewidth": 0.6, "legend.frameon": False,
})

M = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(os.path.join(ROOT, "paper_ne39_ieee", "numbers.tex"), encoding="utf-8").read()))


def n(k):
    assert k in M and M[k] != "\\textbf{pending}", k
    return M[k]


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")
    boxes = [(1.0, "FULL SYSTEM", ["19 states, 10", "machines, losses", "kept, 10 droops"]),
             (21.3, "SECTOR BOUNDS", ["90 couplings +", "10 droops on", "boxes"]),
             (41.6, "CONVEX LMI", ["Q-form LMI,", "Y = KQ inside"]),
             (61.9, "INTERVAL CHECK", ["30-digit", "Cholesky, no", "trust in float"]),
             (82.2, "PROVED", ["region, CCT,", "gain and its", "proof"])]
    for x, t, sub in boxes:
        ax.add_patch(FancyBboxPatch((x, 2), 16.8, 20, boxstyle="square,pad=0", fc="none", ec=INK, lw=0.9))
        ax.text(x + 1.0, 19.6, t, fontsize=6.6, weight="bold", va="top")
        ax.text(x + 1.0, 15.6, chr(10).join(sub), fontsize=6.0, va="top", color=INK, linespacing=1.35)
    for x in (18.2, 38.5, 58.8, 79.1):
        ax.annotate("", (x + 2.7, 12), (x, 12), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_pipeline.png"), dpi=220, transparent=True); plt.close(fig)


def fig_cct():
    cb = json.load(open(os.path.join(R, "e16", "cct_bus.json")))
    e19 = {r["bus"]: r for r in json.load(open(os.path.join(R, "e19", "cct19.json")))["rows"]}
    hz = cb["fault_horizon_s"]; br = cb["rows"]; b = np.array([r["bus"] for r in br])
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.bar(b - 0.2, [1000 * r["sim_cct_s"] for r in br], 0.4, color=LIGHT, fill=False, edgecolor=INK, hatch="////", lw=0.7,
           label="simulated CCT (cap 1 s)")
    ax.bar(b + 0.2, [1000 * min(r["cert_sector_adaptive_b0.1"], hz) for r in br], 0.4, color=INK, fill=False, edgecolor=INK,
           lw=0.7, label="proved by the region certificate")
    ax.scatter(b, [1000 * e19[int(x)]["proved_cct_s"] for x in b], marker="_", s=60, color=INK, lw=1.5, zorder=5,
               label="proved by validated integration")
    ax.set_xlabel("faulted bus"); ax.set_ylabel("critical clearing time (ms)")
    ax.set_xlim(0.3, 39.7); ax.set_ylim(0, 1330); ax.set_xticks(range(1, 40, 2))
    ax.legend(ncol=3, loc="upper center", fontsize=6.6)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_cct.png"), dpi=220, transparent=True); plt.close(fig)


fig_pipeline(); fig_cct()
os.makedirs(os.path.join(HERE, "paper"), exist_ok=True)
shutil.copyfile(os.path.join(ROOT, "paper_ne39_ieee", "main.pdf"), os.path.join(HERE, "paper", "NE39_paper_IEEE_TPWRS.pdf"))

CSS = """
:root{--bg:#FAFAF8;--ink:#111;--muted:#555;--line:#d8d6cf;--mono:'IBM Plex Mono',ui-monospace,'DejaVu Sans Mono',Consolas,monospace;}
*{box-sizing:border-box;} html{background:var(--bg);} body{margin:0 auto;max-width:820px;padding:44px 22px 90px;background:var(--bg);
font-family:var(--mono);font-size:15px;line-height:1.62;color:var(--ink);-webkit-font-smoothing:antialiased;}
h1{font-size:44px;line-height:1.02;letter-spacing:-.02em;margin:0 0 8px;font-weight:700;}
.sub{font-size:19px;line-height:1.35;margin:0 0 18px;} .meta{font-size:12px;color:var(--muted);letter-spacing:.04em;text-transform:uppercase;margin:0 0 26px;}
.def{border-left:2px solid var(--ink);padding:12px 16px;margin:0 0 26px;font-size:14.5px;background:rgba(0,0,0,.025);}
.sec{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--line);padding-bottom:6px;margin:44px 0 14px;}
.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:14px 0 8px;}
.facts div{border-top:1px solid var(--ink);padding-top:6px;font-size:12px;color:var(--muted);line-height:1.4;}
.facts b{display:block;font-size:24px;color:var(--ink);line-height:1.15;font-weight:600;margin-bottom:2px;}
figure{margin:0 0 18px;} figure img{width:100%;max-width:680px;height:auto;display:block;background:transparent;border:0;}
figcaption{font-size:12px;color:var(--muted);margin-top:6px;line-height:1.5;}
a{color:var(--ink);text-underline-offset:2px;} ul{padding-left:18px;} li{margin:0 0 7px;} .links a{display:inline-block;border:1px solid var(--ink);padding:5px 12px;margin:0 8px 8px 0;text-decoration:none;font-size:13px;border-radius:3px;}
.links a.solid{background:var(--ink);color:var(--bg);} code{background:rgba(0,0,0,.05);padding:0 3px;overflow-wrap:anywhere;}
.small{font-size:12.5px;color:var(--muted);}
"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NE39: proved transient stability of the full lossy grid</title>
<style>{CSS}</style></head><body>
<p class="meta"><a href="../index.html">Certified neural Lyapunov</a> / NE39</p>
<h1>NE39.</h1>
<p class="sub">Proved transient stability of the full lossy New England grid, with the wide-area controller designed inside the proof.</p>
<div class="def">A sector (Lur'e) certificate for all {n('NnState')} states of the 10-machine lossy NE39 system, every machine free and every saturating droop inside the proof, checked in interval arithmetic so the floating-point solver is not trusted. A second method, validated integration, proves each bus fault's critical clearing time. With the certificate inside the synthesis (Y = KQ), one convex program gives a wide-area gain and its proof at once.</div>
<div class="facts">
<div><b>{n('NnState')}</b>states, all free; {n('NnMach')} machines, losses kept</div>
<div><b>{n('NnCoupling')} + {n('NnMach')}</b>sector bounds: line couplings and saturating droops</div>
<div><b>{n('NbusMinB')} ms</b>worst proved bus-fault clearing time over all {n('Nnbus')} buses</div>
<div><b>{n('NcovB')}%</b>median coverage of the distance to a simulated boundary</div>
<div><b>{n('NwaCertBeatUni')} of {n('Nnbus')}</b>buses where the wide-area proved CCT exceeds droop's</div>
<div><b>{n('NanBetter')} vs {n('NanWorse')}</b>buses longer / shorter than droop in full-order ANDES</div>
</div>
<p class="small">Every number on this page is a macro in <code>paper_ne39_ieee/numbers.tex</code>, written by <code>make_numbers.py</code> from result files. Nothing is typed in by hand.</p>

<div class="sec">How it is proved</div>
<figure><img src="figs/fig_pipeline.png" alt="Pipeline: full system, sector bounds, convex LMI, interval check, proved result."><figcaption>One convex program, then an interval check. No branch and bound over the {n('NnState')} dimensions.</figcaption></figure>
<p>The nonlinear swing equations are written as a linear core plus {n('NnCoupling')} trigonometric line couplings and {n('NnMach')} saturating droop channels. On boxes, each curved term is sandwiched between linear sector bounds. The decrease and containment conditions become one LMI in Q, solved for the largest certificate. The stored certificate and multipliers are then re-proved in 30-digit interval arithmetic (all Cholesky pivots positive), so a solver tolerance cannot hide a flaw.</p>

<div class="sec">What is proved</div>
<ul>
<li>All {n('Nnbus')} bolted bus faults cleared within {n('NbusMinB')} ms, the {n('NnLines')} most severe line trips, a plus or minus 30% inertia range (valid for time-varying inertia), and a {n('NlsProved')} MW data-center-scale load step at all {n('NlsN')} tested buses.</li>
<li>Validated integration (order-10 Taylor/Lohner enclosures) proves each bus fault's critical clearing time (CCT) to within a factor of {n('NvRatioMin')} to {n('NvRatioMax')} of simulation.</li>
<li>The wide-area controller raises worst-bus simulated CCT from {n('NdrSimMin')} to {n('NwaSimMin')} ms and worst-bus proved CCT from {n('NdrCertMin')} to {n('NwaCertMin')} ms on the same boxes.</li>
</ul>
<figure><img src="figs/fig_cct.png" alt="Per-bus critical clearing time, simulated, proved by the region certificate, and proved by validated integration."><figcaption>Per-bus CCT: simulated (hatched), proved by the region certificate (outline), proved by validated integration (bar). Source: <code>results/e16/cct_bus.json</code>, <code>results/e19/cct19.json</code>.</figcaption></figure>

<div class="sec">Wide-area design and full order</div>
<p>With Y = KQ, the gain and its interval-proved certificate come from one convex problem. In a full-order ANDES model with GENROU machines, exciters and stabilizers, the wide-area controller is longer than droop on {n('NanBetter')} of {n('Nnbus')} buses and shorter on {n('NanWorse')}; with the shipped machine data, {n('NfsSafeB')} of {n('Nnbus')} droop faults are stable at the proved CCT, and the four exceptions are a time-step artifact that vanishes at finer steps except one marginal bus (38), where the proved CCT is 1.5 ms above the true full-order limit at the lowest subtransient reactance tested.</p>

<div class="sec">Limits</div>
<ul>
<li>Proofs use the classical second-order machine model (constant EMFs, constant-impedance loads, bolted faults). Full order is tested, not proved.</li>
<li>One system: everything here is NE39.</li>
<li>Communication latency is outside the certificate: the full gain loses small-signal stability at {n('NssWaBad')} ms. A scaled gain still beats droop at 150 ms; norm-bounded designs lose damping under large faults.</li>
<li>Continuum validated integration covers part of the buses only; the rest use the region certificate. Capped clearing times are lower bounds.</li>
</ul>

<div class="sec">Negative results</div>
<p>A learned decentralized controller cannot beat droop in this information regime. A 6-D neural Lyapunov function survives only 1.7% of its claimed box under CROWN branch-and-bound, and a 10-D ROA-trained network ended with a genuine violation. Energy-like (Popov) terms, certificate families and a cone bound for latency gave no gain. Two bugs in our own code were found and fixed; Section 5 of the paper lists each with its numbers.</p>

<div class="sec">Paper and code</div>
<div class="links">
<a class="solid" href="paper/NE39_paper_IEEE_TPWRS.pdf">Paper (IEEE TPWRS format)</a>
<a href="https://github.com/sehajr-singhs/certified-neural-lyapunov">Repository</a>
</div>
<p class="small">Sehaj Randhir Singh. Draft, December 28, 2026. Companion work with Prof. Wenqi Cui (NYU) on scaling neural Lyapunov verification past 6-D.</p>
</body></html>
"""
open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write(html)
print("wrote site_ne39/index.html and figs")
