"""Paper 1 (NE39 TPWRS) figures.
Reads results/ only (and smallsig_merged.json written by make_numbers.py from results/e25).
Colour palette: black ink, red accent, blue/orange/green/purple per series (TCCML 240 style).
TeX Gyre Heros, no top/right spines, TrueType (Type 42) fonts.
Run after make_numbers.py.
"""
import json, os, glob, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")

for f in ("regular", "bold", "italic"):
    font = os.path.join(HERE, f"texgyreheros-{f}.otf")
    if not os.path.exists(font):
        font = os.path.join(ROOT, "paper_ne39", f"texgyreheros-{f}.otf")
    fm.fontManager.addfont(font)

plt.rcParams.update({
    "font.family": "TeX Gyre Heros",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Heros",
    "mathtext.it": "TeX Gyre Heros:italic",
    "mathtext.bf": "TeX Gyre Heros:bold",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 7.5,
})

K0 = "#111111"          # ink black
K1 = "#c0392b"          # red accent
K2 = "#dce9f7"          # pale blue
BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a6", "#d9822b", "#2e8b57", "#7a5195", "#8a8a8a"
PALE_RED, PALE_ORANGE, PALE_GREEN, PALE_PURPLE = "#f6d9d4", "#fbe8cf", "#d9efe3", "#ece3f5"

ss = json.load(open(os.path.join(HERE, "smallsig_merged.json")))

K_TO_BEST = {}
for row in ss:
    K_TO_BEST.setdefault(row["K"], []).append(row)
for K, rows in K_TO_BEST.items():
    K_TO_BEST[K] = min(rows, key=lambda r: r.get("max_stable_latency_ms", float("inf")))


def first_unstable_latency_ms(K):
    row = K_TO_BEST.get(K)
    if row is None:
        return float("inf")
    v = row.get("first_unstable_latency_ms")
    return v if v is not None else float("inf")


def J(*p):
    return json.load(open(os.path.join(R, *p)))


def ex(*p):
    return os.path.exists(os.path.join(R, *p))


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"))
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=130)
    plt.close(fig)


def label(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom")
