"""Draw the two Paper 3 figures in the Certified Interconnection style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figs"
INK = "#111111"
RED, BLUE, ORANGE, GREEN, PURPLE = "#c0392b", "#2563a6", "#d9822b", "#2e8b57", "#7a5195"
PALE_RED, PALE_BLUE, PALE_ORANGE, PALE_GREEN, PALE_PURPLE = ("#f6d9d4", "#dce9f7", "#fbe8cf", "#d9efe3", "#ece3f5")
STAGE = [(PALE_BLUE, BLUE), (PALE_ORANGE, ORANGE), (PALE_GREEN, GREEN), (PALE_RED, RED), (PALE_PURPLE, PURPLE)]

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans Mono",
        "font.size": 8.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load(relative: str):
    with (ROOT / relative).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.pdf", transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def method_flow() -> None:
    fig, ax = plt.subplots(figsize=(7.25, 2.35))
    ax.set_xlim(0, 7.25)
    ax.set_ylim(0, 2.35)
    ax.axis("off")

    boxes = [
        (0.12, 0.78, 1.18, 0.74, "control-affine\nsystem"),
        (1.62, 0.78, 1.18, 0.74, "sector\ndecomposition"),
        (3.12, 0.78, 1.48, 0.74, "convex synthesis\nQ, T, Y = KQ"),
        (4.93, 0.78, 1.24, 0.74, "interval\nCholesky"),
        (6.42, 0.78, 0.70, 0.74, "guard\nand\nreport"),
    ]
    for i, (x, y, w, h, label) in enumerate(boxes):
        fill, edge = STAGE[i % len(STAGE)]
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, linewidth=1.1, edgecolor=edge))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", linespacing=1.0, color=INK)

    for left, right in zip(boxes[:-1], boxes[1:]):
        x0 = left[0] + left[2]
        x1 = right[0]
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.05, 1.15),
                (x1 - 0.05, 1.15),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.8,
                color=INK,
            )
        )

    ax.text(0.70, 1.90, r"$\dot{x}=f(x)+g(x)u$", ha="center", va="center")
    ax.text(2.21, 1.90, r"$\alpha_i\leq\sigma_i(z_i)/z_i\leq\beta_i$", ha="center", va="center")
    ax.text(3.86, 1.90, r"$\max\log\det Q$", ha="center", va="center")
    ax.text(5.55, 1.90, r"$-\mathcal{L}\succ0$", ha="center", va="center")
    ax.text(6.77, 1.90, r"$V,\ \mathrm{CCT}$", ha="center", va="center")
    ax.text(3.63, 0.34, "one program, one proof check, no input-space tiling", ha="center", va="center")
    save(fig, "method_flow")


def case_study() -> None:
    check = load("results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
    gamma = load("results/e22/wa_k20_d0.5_w4_gamma.json")
    residual = load("results/e22/cct_wa_k20_resid_g0.5.json")["rows"]
    baseline = load("results/e22/cct_wa_k20_d0.5_w4.json")["rows"]
    deltas = [1000.0 * (a["sim_cct_s"] - b["sim_cct_s"]) for a, b in zip(residual, baseline)]
    positive = [d for d in deltas if d > 0]

    fig, (cone, chart) = plt.subplots(1, 2, figsize=(7.25, 2.85), gridspec_kw={"width_ratios": [1.1, 1]})
    cone.set_title("proved residual cone", loc="left", pad=7)
    cone.set_xlim(0, 1.0)
    cone.set_ylim(-1.0, 1.0)
    cone.set_xlabel(r"$\|x\|$")
    cone.set_ylabel(r"$\|\phi(x)\|$", labelpad=9)
    cone.tick_params(axis="y", pad=3)
    cone.plot([0, 1], [0, gamma["gamma_proved"]], color=RED, linewidth=1.2)
    cone.plot([0, 1], [0, -gamma["gamma_proved"]], color=RED, linewidth=1.2)
    cone.add_patch(
        Polygon(
            [(0, 0), (1, gamma["gamma_proved"]), (1, -gamma["gamma_proved"])],
            closed=True,
            facecolor="#f6d9d4",
            edgecolor=RED,
            linewidth=0.5,
            alpha=0.75,
        )
    )
    cone.text(0.53, 0.60, rf"$\gamma={gamma['gamma_proved']:.3f}$", ha="center", va="center", color=RED)
    cone.text(0.52, -0.80, "interval checked", ha="center", va="center")

    chart.set_title("case-study checks", loc="left", pad=7)
    labels = ["coverage\nmedian", "residual\nCCT gain"]
    values = [100 * check["coverage_e16_median"], max(positive)]
    bottoms = [0, 0]
    bars = chart.bar(labels, values, width=0.55, bottom=bottoms, color=[BLUE, RED], edgecolor=INK, linewidth=0.6)
    chart.set_ylabel("percent or milliseconds")
    chart.set_ylim(0, max(values) * 1.25)
    chart.grid(axis="y", color=INK, linewidth=0.35, alpha=0.22)
    chart.set_axisbelow(True)
    chart.text(0, values[0] + max(values) * 0.04, f"{values[0]:.1f}%", ha="center", va="bottom")
    chart.text(1, values[1] + max(values) * 0.04, f"{values[1]:.0f} ms", ha="center", va="bottom")

    fig.subplots_adjust(wspace=0.38, left=0.14, right=0.98, bottom=0.19, top=0.84)
    save(fig, "case_study")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    method_flow()
    case_study()
