"""E11 - where the 4-D Prop-2 violation actually lives, in physical coordinates.

All five seeds of the 4-D rung (active_buses=[5,9]) show the same result: (4a) is
structural and clean, but Prop-2 has a genuine violation somewhere in the operating
box, no tested hole up to 20% certifies, and dense evaluation over the full 4-D grid
finds min F in [-0.057, -0.047] across seeds (results/e11_seed{0..4}.json). This
script only READS the already-trained checkpoint (results/lyap_pd4d_seed0.pt) and
evaluates it -- no verifier runs, no property is re-certified, nothing here can change
any claim in the committed results.

Why a naive 2-D slice would be misleading. The 4-D box varies (delta_5, omega_5,
delta_9, omega_9) together. Pinning gen 9 at its equilibrium and only sweeping gen 5's
plane is the obvious plot, but the violation may live in states where BOTH generators
move together, in which case that naive slice would show nothing and understate the
result. So this script computes two panels:

  left:  the naive pinned slice (gen 9 held at x*), for direct visual comparison to
         the 2-D gen-5 plots (certified_region_2d.png, annulus_region_e10.png).
  right: a WORST-CASE PROJECTION -- at every (delta_5, omega_5), the minimum Prop-2 F
         achieved by also letting (delta_9, omega_9) range over its own box. This is
         dense evaluation, not verification, exactly like every other "dense" panel
         in this repo; it is a sound existence witness (a point where F is this
         negative was actually evaluated), not a certificate about the whole region.

Usage: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e11_4d_violation_region.py
"""
import os, sys, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
from data import load_system
from lyapunov import LyapunovPDOnState
from controller import LinearDroop
from graphs import LyapunovCondition

STATIC = os.path.join(ROOT, "static", "figures")
PAPER = os.path.join(ROOT, "paper", "figures")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(STATIC, exist_ok=True); os.makedirs(PAPER, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 140, "savefig.bbox": "tight"})

REP_SEED = 0
HALF = (0.3, 0.4, 0.3, 0.4)          # delta_5, omega_5, delta_9, omega_9
OUTER_N = 70                          # grid resolution over the gen-5 plane
INNER_N = 11                          # grid resolution over gen-9, for the projection


def load_V_and_cond(seed):
    s = load_system()
    xstar_np = np.load(os.path.join(RESULTS, f"equilibrium_seed{seed}.npy"))
    xstar = torch.tensor(xstar_np, dtype=torch.float32).reshape(1, -1)
    V = LyapunovPDOnState(s, xstar, c=0.5)
    V.load_state_dict(torch.load(os.path.join(RESULTS, f"lyap_pd4d_seed{seed}.pt"),
                                  map_location="cpu"))
    V.eval()
    ctrl = LinearDroop(s)
    cond = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=1.0)
    return s, xstar, cond


def compute_panels(s, xstar, cond):
    n = s["n"]
    gi5, oi5 = 4, 4 + n            # delta_5, omega_5 state indices (bus 5 -> gi=4)
    gi9, oi9 = 8, 8 + n            # delta_9, omega_9 state indices (bus 9 -> gi=8)
    d5_eq, w5_eq = float(xstar[0, gi5]), float(xstar[0, oi5])
    d9_eq, w9_eq = float(xstar[0, gi9]), float(xstar[0, oi9])

    d5 = np.linspace(d5_eq - HALF[0], d5_eq + HALF[0], OUTER_N)
    w5 = np.linspace(w5_eq - HALF[1], w5_eq + HALF[1], OUTER_N)
    D5, W5 = np.meshgrid(d5, w5, indexing="ij")

    # --- panel A: naive pinned slice, gen 9 fixed at equilibrium ---
    X = xstar.repeat(D5.size, 1).clone()
    X[:, gi5] = torch.tensor(D5.reshape(-1), dtype=torch.float32)
    X[:, oi5] = torch.tensor(W5.reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        F_pinned = cond(X).squeeze(-1).numpy().reshape(D5.shape)

    # --- panel B: worst-case projection over gen 9's box ---
    d9 = np.linspace(d9_eq - HALF[2], d9_eq + HALF[2], INNER_N)
    w9 = np.linspace(w9_eq - HALF[3], w9_eq + HALF[3], INNER_N)
    D9, W9 = np.meshgrid(d9, w9, indexing="ij")
    d9_flat = D9.reshape(-1); w9_flat = W9.reshape(-1)
    n_inner = d9_flat.size

    n_outer = D5.size
    D5f, W5f = D5.reshape(-1), W5.reshape(-1)
    F_proj_flat = np.full(n_outer, np.nan)
    argmin_d9_flat = np.full(n_outer, np.nan)
    argmin_w9_flat = np.full(n_outer, np.nan)
    chunk = 2000                      # outer points per batch, inner grid fully batched
    for s0 in range(0, n_outer, chunk):
        e0 = min(s0 + chunk, n_outer)
        m = e0 - s0
        Xb = xstar.repeat(m * n_inner, 1).clone()
        d5_rep = np.repeat(D5f[s0:e0], n_inner)
        w5_rep = np.repeat(W5f[s0:e0], n_inner)
        d9_rep = np.tile(d9_flat, m)
        w9_rep = np.tile(w9_flat, m)
        Xb[:, gi5] = torch.tensor(d5_rep, dtype=torch.float32)
        Xb[:, oi5] = torch.tensor(w5_rep, dtype=torch.float32)
        Xb[:, gi9] = torch.tensor(d9_rep, dtype=torch.float32)
        Xb[:, oi9] = torch.tensor(w9_rep, dtype=torch.float32)
        with torch.no_grad():
            Fb = cond(Xb).squeeze(-1).numpy().reshape(m, n_inner)
        idx = Fb.argmin(axis=1)
        rows = np.arange(m)
        F_proj_flat[s0:e0] = Fb[rows, idx]
        argmin_d9_flat[s0:e0] = d9_rep.reshape(m, n_inner)[rows, idx]
        argmin_w9_flat[s0:e0] = w9_rep.reshape(m, n_inner)[rows, idx]

    F_proj = F_proj_flat.reshape(D5.shape)
    argmin_d9 = argmin_d9_flat.reshape(D5.shape)
    argmin_w9 = argmin_w9_flat.reshape(D5.shape)

    return dict(d5=d5, w5=w5, D5=D5, W5=W5, F_pinned=F_pinned, F_proj=F_proj,
               d5_eq=d5_eq, w5_eq=w5_eq, d9_eq=d9_eq, w9_eq=w9_eq,
               argmin_d9=argmin_d9, argmin_w9=argmin_w9)


def fig_violation_region(panels):
    d5_eq, w5_eq = panels["d5_eq"], panels["w5_eq"]
    dlo, dhi = d5_eq - HALF[0] - 0.05, d5_eq + HALF[0] + 0.05
    wlo, whi = w5_eq - HALF[1] - 0.05, w5_eq + HALF[1] + 0.05

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)

    for ax, F, title in [
        (axes[0], panels["F_pinned"],
         "Naive slice: gen 9 pinned at equilibrium"),
        (axes[1], panels["F_proj"],
         "Worst-case projection: gen 9 free over its own box"),
    ]:
        ax.contourf(panels["D5"], panels["W5"], F, levels=[F.min() - 1, 0.0],
                    colors=["#f2c4c4"], alpha=0.75, zorder=2)
        ax.contour(panels["D5"], panels["W5"], F, levels=[0.0], colors="#c33",
                  linewidths=1.2, linestyles="--", zorder=3)
        cs = ax.contour(panels["D5"], panels["W5"], F, levels=6, colors="#9bb",
                        linewidths=0.6, alpha=0.8, zorder=1)
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")
        ax.add_patch(Rectangle((d5_eq - HALF[0], w5_eq - HALF[1]),
                               2 * HALF[0], 2 * HALF[1], fill=False,
                               edgecolor="k", linestyle=":", linewidth=1.6, zorder=4))
        ax.plot(d5_eq, w5_eq, marker="*", ms=15, color="k", zorder=6)
        ax.set_xlim(dlo, dhi); ax.set_ylim(wlo, whi)
        ax.set_xlabel(r"$\delta_5$  [rad]")
        ax.set_title(title, fontsize=10.5)
        fmin = float(np.nanmin(F))
        ax.annotate(f"min F = {fmin:.4f}", (dlo + 0.02, whi - 0.06),
                    fontsize=8.5, color="#a33")

    axes[0].set_ylabel(r"$\omega_5$  [Hz]")
    handles = [Patch(facecolor="#f2c4c4", edgecolor="#c33", linestyle="--", alpha=0.75,
                     label="genuinely violated: Prop-2 F < 0 (dense evaluation)"),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor="k", linestyle=":",
                        label="target box (not certified anywhere: no tested hole clears it)")]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=9,
              bbox_to_anchor=(0.5, -0.06), framealpha=0.95)
    fig.suptitle("4-D rung (gens 5, 9): where Prop-2 genuinely fails, seed 0\n"
                "structural (4a) is clean everywhere; this panel is what blocks certification",
                fontsize=11.5, y=1.02)

    fp = os.path.join(STATIC, "e11_4d_violation_region.png")
    fig.savefig(fp, bbox_inches="tight")
    shutil.copy(fp, os.path.join(PAPER, "e11_4d_violation_region.png"))
    plt.close(fig)
    return fp


def write_report(panels, seed_summaries):
    lines = []
    lines.append("# 4-D Prop-2 violation, where it lives (E11, all 5 seeds)\n")
    lines.append("Every number below is read from the committed results/e11_seed{0..4}.json "
                 "or computed by evaluating the already-trained, committed checkpoint "
                 "(results/lyap_pd4d_seed0.pt) at dense grid points; no verifier ran to "
                 "produce this report.\n")
    lines.append("## Five-seed summary\n")
    lines.append("| seed | dense min Prop-2 F | frac violated | (4a) violated | beta_max | Track B hole |")
    lines.append("|---|---|---|---|---|---|")
    for row in seed_summaries:
        lines.append(f"| {row['seed']} | {row['min_F']:.5f} | {row['frac']:.4f} | "
                     f"{row['a4']} | {row['beta']} | {row['hole']} |")
    lines.append("\nAll five seeds: (4a) is structural and clean (frac_4a_violated = 0.0, "
                 "full box including x* certifies at zero tolerance). Prop-2 is genuinely "
                 "violated on all five: no tested hole up to 20% of the box certifies, "
                 "beta_max = 0.0 on every seed (versus >=4.0 at 2-D), and the supplementary "
                 "method_recheck_4d (ran on seeds 1-4; seed 0's first attempt crashed before "
                 "reaching it, core result unaffected) confirms neither plain CROWN nor "
                 "CROWN-Optimized certifies within budget on any of those four.\n")
    lines.append("## Seed-0 dense violation map, two panels\n")
    lines.append(f"- Naive slice (gen 9 pinned at equilibrium): min F = "
                 f"{float(np.nanmin(panels['F_pinned'])):.5f}")
    lines.append(f"- Worst-case projection (gen 9 free over its box): min F = "
                 f"{float(np.nanmin(panels['F_proj'])):.5f}")
    argmin_idx = np.unravel_index(np.nanargmin(panels["F_proj"]), panels["F_proj"].shape)
    lines.append(f"- Projection's worst point: delta_5={panels['D5'][argmin_idx]:.4f} rad, "
                 f"omega_5={panels['W5'][argmin_idx]:.4f} Hz, at gen-9 "
                 f"delta_9={panels['argmin_d9'][argmin_idx]:.4f} rad, "
                 f"omega_9={panels['argmin_w9'][argmin_idx]:.4f} Hz -- i.e. the worst violation "
                 f"found here needs BOTH generators to move, not just gen 5.")
    lines.append("\nBoth panels are dense evaluation, not verification: a negative F found "
                 "here is a genuine violation at a real, explicitly-evaluated state (an "
                 "existence witness), not a claim about the whole shaded area, and a point "
                 "NOT shaded is not thereby certified.\n")
    out = "\n".join(lines) + "\n"
    fp = os.path.join(RESULTS, "e11_4d_violation_report.md")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(out)
    return fp, out


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    seed_summaries = []
    for k in range(5):
        with open(os.path.join(RESULTS, f"e11_seed{k}.json")) as f:
            d = json.load(f)
        dd = d["dense_diagnostic"]
        seed_summaries.append(dict(seed=k, min_F=dd["min_prop2_F"],
                                   frac=dd["frac_prop2_violated"],
                                   a4=dd["frac_4a_violated"],
                                   beta=d["prop2_beta_max"],
                                   hole=d["track_b"]["prop2"]["min_inner_frac"]))

    s, xstar, cond = load_V_and_cond(REP_SEED)
    panels = compute_panels(s, xstar, cond)
    fig_path = fig_violation_region(panels)
    report_path, report_text = write_report(panels, seed_summaries)
    print("figure:", fig_path)
    print("report:", report_path)
    print()
    print(report_text)
