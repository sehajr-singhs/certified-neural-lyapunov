"""Create the Paper 2 figures directly from the stored result JSON files."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(HERE, "figs")
INK = "#111111"
RED, BLUE, ORANGE, GREEN, PURPLE = "#c0392b", "#2563a6", "#d9822b", "#2e8b57", "#7a5195"
PALE_RED, PALE_BLUE, PALE_ORANGE, PALE_GREEN = "#f6d9d4", "#dce9f7", "#fbe8cf", "#d9efe3"

plt.rcParams.update({
    "font.family": "DejaVu Sans Mono",
    "font.size": 8,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save(fig, stem):
    fig.savefig(os.path.join(FIGS, stem + ".pdf"), transparent=True, facecolor="none", edgecolor="none")
    fig.savefig(os.path.join(FIGS, stem + ".png"), dpi=180, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)


def block(ax, x, y, w, h, label, fill=PALE_BLUE, edge=INK, hatch=None, rounded=True):
    style = "round,pad=0.08,rounding_size=0.08" if rounded else "square,pad=0.08"
    patch = FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fill, edgecolor=edge,
                          linewidth=1.0, hatch=hatch)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8, color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.8, "mutation_scale": 9})


def make_block_diagram():
    fig, ax = plt.subplots(figsize=(8.6, 2.55))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 3.25)
    ax.axis("off")

    cone = FancyBboxPatch((0.42, 0.28), 8.25, 2.62, boxstyle="round,pad=0.08,rounding_size=0.12",
                          facecolor="#fdf2ef", edgecolor=RED, linewidth=0.9, linestyle=(0, (4, 2)))
    ax.add_patch(cone)
    ax.text(4.55, 3.03, r"certified sector cone: $\|\phi(e)\| \leq \gamma\|e\|$",
            ha="center", va="bottom", fontsize=8, color=RED)

    ax.text(0.05, 1.72, r"$e$", ha="left", va="center", fontsize=9)
        
    block(ax, 0.75, 1.35, 1.28, 0.72, r"$K e$", fill=PALE_BLUE, edge=BLUE)
    block(ax, 0.75, 0.48, 1.28, 0.58, r"$c\omega$", fill=PALE_ORANGE, edge=ORANGE)
    block(ax, 2.62, 2.18, 1.48, 0.62, r"$\phi(e)$", fill=PALE_RED, edge=RED)
    ax.add_patch(Circle((4.47, 1.58), 0.22, facecolor="white", edgecolor=INK, linewidth=0.9))
    ax.text(4.47, 1.58, "+", ha="center", va="center", fontsize=10)
    block(ax, 5.02, 1.2, 1.28, 0.76, r"$\mathrm{sat}$", fill=PALE_GREEN, edge=GREEN)
    ax.text(6.75, 1.58, r"$u$", ha="left", va="center", fontsize=9)

    arrow(ax, 0.38, 1.72, 0.72, 1.72)
    arrow(ax, 2.08, 1.72, 4.22, 1.72)
    arrow(ax, 2.08, 0.77, 4.22, 1.44)
    arrow(ax, 2.18, 1.72, 2.55, 2.42)
    arrow(ax, 4.10, 2.42, 4.33, 1.78)
    arrow(ax, 4.70, 1.58, 4.98, 1.58)
    arrow(ax, 6.35, 1.58, 6.70, 1.58)

    ax.text(10.25, 1.72, "fixed certificate\nlearned residual\ninside the cone", ha="center", va="center",
            fontsize=7.5, linespacing=1.35, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    save(fig, "block_diagram")



def make_residual_gain():
    with open(os.path.join(RESULTS, "e22", "cct_wa_k20_d0.5_w4.json"), encoding="utf-8") as f:
        baseline = {row["bus"]: row for row in json.load(f)["rows"]}
    with open(os.path.join(RESULTS, "e22", "cct_wa_k20_resid_g0.5.json"), encoding="utf-8") as f:
        residual = {row["bus"]: row for row in json.load(f)["rows"]}

    buses = sorted(set(baseline) & set(residual))
    gains = [1000.0 * (residual[b]["sim_cct_s"] - baseline[b]["sim_cct_s"]) for b in buses]
    fig, ax = plt.subplots(figsize=(6.8, 2.65))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    cols = [RED if value >= 0 else BLUE for value in gains]
    bars = ax.bar(range(len(buses)), gains, color=cols, edgecolor=INK, linewidth=0.5)
    ax.axhline(0.0, color=INK, linewidth=0.8)
    ax.set_xlabel("faulted bus")
    ax.set_ylabel("residual CCT minus baseline CCT (ms)")
    ax.set_xticks(range(len(buses)))
    ax.set_xticklabels([str(bus) for bus in buses], fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    fig.tight_layout(pad=0.4)
    save(fig, "residual_gain")


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    make_block_diagram()
    make_residual_gain()
    print("figures written")
