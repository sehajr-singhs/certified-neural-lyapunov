"""E9 figure: the retrained certified region against the operating point, drawn on
the same axes as the E8 figure so the two regions can be compared directly.

Reads committed results only (results/e9_seed{k}.json and the E9 checkpoint), runs
no verifier, and cannot change any claim. Regenerates from saved state.

Two regions are drawn and they are NOT the same claim:
  Track B (solid) : F >= 0 certified exactly, on the operating box minus a hole at
                    the equilibrium. This is the region where decrease is genuinely
                    certified. The hole is drawn, not hidden.
  Track A (dashed): F >= -eps certified over the full box including x*. A bound on
                    the violation, not a decrease certificate. Drawn dashed and
                    labelled as a tolerance region.

Usage: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e9_figure.py
"""
import os, sys, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
from data import load_system
from lyapunov import LyapunovOnState
from controller import LinearDroop
from graphs import LyapunovCondition

STATIC = os.path.join(ROOT, "static", "figures")
PAPER = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 140, "savefig.bbox": "tight"})
SEED = 0


def main():
    s = load_system()
    with open(os.path.join(ROOT, "results", f"e9_seed{SEED}.json")) as f:
        e9 = json.load(f)
    xs = np.load(os.path.join(ROOT, "results", f"equilibrium_seed{SEED}.npy")).reshape(-1)
    xstar = torch.tensor(xs, dtype=torch.float32).reshape(1, -1)
    half = e9["target_region"]["half_widths"]
    beta = float(e9["condition"]["beta_train"])
    gi, n = 4, s["n"]

    V = LyapunovOnState(s)
    V.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_opreg_seed{SEED}.pt")))
    V.eval()
    cond = LyapunovCondition(s, V, LinearDroop(s), mode="prop2", x_star=xstar, beta=beta)

    pad = 1.35
    dg = np.linspace(xs[gi] - pad * half[0], xs[gi] + pad * half[0], 300)
    wg = np.linspace(xs[gi + n] - pad * half[1], xs[gi + n] + pad * half[1], 300)
    D, W = np.meshgrid(dg, wg, indexing="ij")
    X = xstar.repeat(D.size, 1).clone()
    X[:, gi] = torch.tensor(D.reshape(-1), dtype=torch.float32)
    X[:, gi + n] = torch.tensor(W.reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        F = cond(X).squeeze(-1).numpy().reshape(D.shape)

    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    # dense evaluation context: where Prop 2 fails
    ax.contourf(D, W, F, levels=[F.min() - 1.0, 0.0], colors=["#f2c4c4"], alpha=0.6)
    ax.contour(D, W, F, levels=[0.0], colors="#c33", linewidths=1.0, linestyles="--")

    # the operating box (the target)
    ax.add_patch(Rectangle((xs[gi] - half[0], xs[gi + n] - half[1]),
                           2 * half[0], 2 * half[1], fill=False, edgecolor="k",
                           linestyle=":", linewidth=1.8, zorder=5))

    # Prefer the deep-verifier numbers when they exist. Both verifiers are sound;
    # CROWN-Optimized with a real budget is simply tighter, so it is the better
    # measurement of the same property, not a weaker standard.
    deep_p = os.path.join(ROOT, "results", f"e9_deep_seed{SEED}.json")
    if os.path.exists(deep_p):
        with open(deep_p) as f:
            dp = json.load(f)
        hole_p2 = dp["track_b_prop2_deep_min_hole"]
        hole_4a = dp["track_b_4a_deep_min_hole"]
        sA_p2 = dp["track_a_prop2_deep_max_scale"]
        sA_4a = dp["track_a_4a_deep_max_scale"]
        src = "deep verifier (CROWN-Optimized, min_width 0.005, 600 s)"
    else:
        hole_p2 = e9["track_b"]["prop2"]["min_inner_frac"]
        hole_4a = e9["track_b"]["cond_4a"]["min_inner_frac"]
        sA_p2 = e9["track_a"]["prop2"]["max_scale"]
        sA_4a = e9["track_a"]["cond_4a"]["max_scale"]
        src = "E7-protocol verifier (CROWN, 15 s)"

    # The JOINT zero-tolerance region needs BOTH conditions, so it is limited by the
    # LARGER hole. Drawing only the Prop-2 hole would overstate what is certified.
    hole_joint = max([h for h in (hole_p2, hole_4a) if h] or [0])

    # Painted outward-in so all three zones stay visible:
    #   outside the joint hole      both conditions certified at eps = 0
    #   between the two holes       Prop 2 certified, (4a) NOT (genuine counterexamples)
    #   inside the Prop-2 hole      neither certified at eps = 0
    # That middle band is the finding: decrease is fine well inside the region where
    # positive definiteness already fails.
    if hole_joint:
        ax.add_patch(Rectangle((xs[gi] - half[0], xs[gi + n] - half[1]),
                               2 * half[0], 2 * half[1], facecolor="#2f8f5b", alpha=0.38,
                               edgecolor="#176b42", linewidth=2.4, zorder=3))
    if hole_p2 and hole_joint and hole_joint > hole_p2:
        ax.add_patch(Rectangle((xs[gi] - hole_joint * half[0], xs[gi + n] - hole_joint * half[1]),
                               2 * hole_joint * half[0], 2 * hole_joint * half[1],
                               facecolor="#f6d98a", alpha=0.95, edgecolor="#b8860b",
                               linewidth=1.8, zorder=4))
    if hole_p2:
        ax.add_patch(Rectangle((xs[gi] - hole_p2 * half[0], xs[gi + n] - hole_p2 * half[1]),
                               2 * hole_p2 * half[0], 2 * hole_p2 * half[1],
                               facecolor="white", edgecolor="#c33", linewidth=1.8,
                               zorder=5))

    ax.plot(xs[gi], xs[gi + n], marker="*", ms=17, color="k", zorder=9)

    ax.set_xlabel(r"$\delta_5$  [rad]"); ax.set_ylabel(r"$\omega_5$  [Hz]")
    secx = ax.secondary_xaxis("top", functions=(np.degrees, np.radians))
    secx.set_xlabel(r"$\delta_5$  [deg]")
    ax.set_title("E9 seed %d: zero-tolerance certified region on the operating box\n"
                 "Prop 2 at beta = %.2f, %s" % (SEED, beta, src), fontsize=10.5)

    handles = [
        Line2D([0], [0], color="k", ls=":", lw=1.8,
               label="operating box, x* +/- (%.2f rad, %.2f Hz)" % (half[0], half[1])),
        Line2D([0], [0], marker="*", color="k", ls="", ms=13,
               label="equilibrium (operating point), NOT certified"),
    ]
    if hole_joint:
        handles.append(Patch(facecolor="#2f8f5b", alpha=0.38, edgecolor="#176b42",
                             label="both conditions certified, F >= 0 exactly"))
    if hole_p2 and hole_joint and hole_joint > hole_p2:
        handles.append(Patch(facecolor="#f6d98a", edgecolor="#b8860b",
                             label="Prop 2 certified, (4a) NOT: genuine V < V* counterexamples"))
    if hole_p2:
        handles.append(Patch(facecolor="white", edgecolor="#c33",
                             label="neither certified at eps = 0 (+/- %.3f rad, %.3f Hz)"
                                   % (hole_p2 * half[0], hole_p2 * half[1])))
    handles.append(Line2D([0], [0], color="none",
                          label="(4a) has GENUINE counterexamples out to the joint hole,"))
    handles.append(Line2D([0], [0], color="none",
                          label="  so positive definiteness, not decrease, sets the hole size"))
    handles.append(Line2D([0], [0], color="none",
                          label="Track A (eps=1e-3) covers the FULL box for both conditions,"))
    handles.append(Line2D([0], [0], color="none",
                          label="  but its own audit finds V-V* = -9.2e-4, so it bounds"))
    handles.append(Line2D([0], [0], color="none",
                          label="  the violation rather than excluding it"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              fontsize=8.2, framealpha=0.95)

    os.makedirs(STATIC, exist_ok=True); os.makedirs(PAPER, exist_ok=True)
    fp = os.path.join(STATIC, "operating_region_e9.png")
    fig.savefig(fp); shutil.copy(fp, os.path.join(PAPER, "operating_region_e9.png"))
    plt.close(fig)
    print("wrote static/figures/operating_region_e9.png")


if __name__ == "__main__":
    main()
