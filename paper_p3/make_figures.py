import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import json
import os, sys

INK     = "#111111"
RED     = "#c0392b"
BLUE    = "#2563a6"
ORANGE  = "#d9822b"
GREEN   = "#2e8b57"
PURPLE  = "#7a5195"
GREY    = "#8a8a8a"
PALE_RED    = "#f6d9d4"
PALE_ORANGE = "#fbe8cf"
PALE_GREEN  = "#d9efe3"
PALE_BLUE   = "#dce9f7"
PALE_PURPLE = "#ece3f5"

FIGDIR = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(FIGDIR, exist_ok=True)

def save(fig, name):
    path = os.path.join(FIGDIR, name + ".pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)

def block(ax, x, y, w, h, title, body=None,
          fill=PALE_BLUE, edge=INK, hatch=None, lw=1.0,
          fs=9.0, title_fs=9.0, text_bbox=True):
    fh = f"round,pad=0.02,rounding_size=0.10"
    patch = FancyBboxPatch((x, y), w, h, boxstyle=fh,
                           facecolor=fill, edgecolor=edge,
                           linewidth=lw, hatch=hatch,
                           zorder=2)
    ax.add_patch(patch)
    label = title if body is None else title + "\n" + body
    ax.text(x + w/2, y + h/2, label,
            ha="center", va="center",
            fontsize=fs, color=INK,
            zorder=3,
            bbox=dict(facecolor="white" if text_bbox else "none",
                      edgecolor="none", pad=1.0) if text_bbox else None)
    return patch

def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))

def make_method_flow():
    fig, ax = plt.subplots(figsize=(11.3, 4.0))
    ax.set_xlim(0, 11.3)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    block(ax, 0.10, 0.95, 2.30, 0.62, "Wide-area\ncostate map",
          fill=PALE_BLUE, edge=BLUE, fs=8.5, title_fs=8.5)
    block(ax, 3.10, 0.95, 2.35, 0.62, "Primal low-rank",
          body="factor LMI +\nlog det\nmaximisation",
          fill=PALE_ORANGE, edge=ORANGE, fs=8.5, title_fs=8.5)
    block(ax, 5.85, 0.95, 2.30, 0.62, "Interval solves",
          body="Cholesky of\nevery\nmatrix and box",
          fill=PALE_GREEN, edge=GREEN, fs=8.5, title_fs=8.5)

    arrow(ax, 2.50, 1.26, 3.10, 1.26)
    arrow(ax, 5.45, 1.26, 5.85, 1.26)

    block(ax, 0.10, 0.20, 2.30, 0.55, "Sector cone\ncertificate",
          fill=PALE_RED, edge=RED, fs=8.5, title_fs=8.5)
    block(ax, 3.10, 0.20, 2.35, 0.55, "Overlapping\nstability",
          fill=PALE_PURPLE, edge=PURPLE, fs=8.5, title_fs=8.5)

    arrow(ax, 1.25, 0.95, 1.25, 0.75)
    arrow(ax, 4.275, 0.95, 4.275, 0.75)

    arrow(ax, 0.10, 0.47, 1.12, 0.47)

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    save(fig, "method_flow")

def make_case_study():
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    block(ax, 0.20, 0.95, 2.00, 0.70, "9-bus\ninstance",
          fill=PALE_BLUE, edge=BLUE, fs=8.5, title_fs=8.5)
    block(ax, 2.70, 0.95, 2.00, 0.70, "Sector cone\ntest",
          fill=PALE_ORANGE, edge=ORANGE, fs=8.5, title_fs=8.5)
    block(ax, 5.20, 0.95, 1.60, 0.70, "Certified\nstability",
          fill=PALE_RED, edge=RED, fs=8.5, title_fs=8.5)

    arrow(ax, 2.20, 1.30, 2.70, 1.30)
    arrow(ax, 4.70, 1.30, 5.20, 1.30)

    block(ax, 1.00, 0.20, 5.00, 1.00, "Region results",
          body="wide-area red, droop blue;\nseveral groups per bar",
          fill=PALE_GREEN, edge=GREEN, fs=8.5, title_fs=8.5)

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    save(fig, "case_study")

if __name__ == "__main__":
    make_method_flow()
    make_case_study()
