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

    sa = e9["track_a"]["prop2"]["max_scale"]
    s4 = e9["track_a"]["cond_4a"]["max_scale"]
    sj = e9["certified_scale_joint"]
    if sj > 0:
        ax.add_patch(Rectangle((xs[gi] - sj * half[0], xs[gi + n] - sj * half[1]),
                               2 * sj * half[0], 2 * sj * half[1], fill=False,
                               edgecolor="#b8860b", linestyle="--", linewidth=2.2, zorder=6))

    frac = e9["track_b"]["prop2"]["min_inner_frac"]
    if frac:
        ax.add_patch(Rectangle((xs[gi] - half[0], xs[gi + n] - half[1]),
                               2 * half[0], 2 * half[1], facecolor="#2f8f5b", alpha=0.30,
                               edgecolor="#176b42", linewidth=2.4, zorder=4))
        ax.add_patch(Rectangle((xs[gi] - frac * half[0], xs[gi + n] - frac * half[1]),
                               2 * frac * half[0], 2 * frac * half[1], facecolor="white",
                               edgecolor="#176b42", linewidth=1.6, zorder=7))

    ax.plot(xs[gi], xs[gi + n], marker="*", ms=17, color="k", zorder=9)

    ax.set_xlabel(r"$\delta_5$  [rad]"); ax.set_ylabel(r"$\omega_5$  [Hz]")
    secx = ax.secondary_xaxis("top", functions=(np.degrees, np.radians))
    secx.set_xlabel(r"$\delta_5$  [deg]")
    ax.set_title("Retrained on the operating neighbourhood (E9): certified region vs the\n"
                 "operating point, Proposition 2 at beta = %.2f" % beta, fontsize=11.5)

    handles = [
        Line2D([0], [0], color="k", ls=":", lw=1.8,
               label="operating box, x* +/- (%.2f rad, %.2f Hz)" % (half[0], half[1])),
        Line2D([0], [0], marker="*", color="k", ls="", ms=13, label="equilibrium (operating point)"),
    ]
    if frac:
        handles.append(Patch(facecolor="#2f8f5b", alpha=0.30, edgecolor="#176b42",
                             label="Track B: F >= 0 certified exactly (hole at x* shown white)"))
    if sj > 0:
        handles.append(Line2D([0], [0], color="#b8860b", ls="--", lw=2.2,
                              label="Track A: F >= -eps only (scale %.2f), not a decrease certificate" % sj))
    handles.append(Patch(facecolor="#f2c4c4", alpha=0.6, edgecolor="#c33", ls="--",
                         label="dense evaluation: Prop 2 fails (certifies nothing)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              fontsize=8.2, framealpha=0.95)

    os.makedirs(STATIC, exist_ok=True); os.makedirs(PAPER, exist_ok=True)
    fp = os.path.join(STATIC, "operating_region_e9.png")
    fig.savefig(fp); shutil.copy(fp, os.path.join(PAPER, "operating_region_e9.png"))
    plt.close(fig)
    print("wrote static/figures/operating_region_e9.png")


if __name__ == "__main__":
    main()
