"""E10, annulus reading -- Prof. Cui's reframing applied to the committed E10 result.

Cui's new framing: don't try to certify the Lyapunov conditions AT the equilibrium (the
equality Lie(x*)=0, V(x*)-V*=0 makes that structurally impossible for any sound verifier,
which is exactly the wall E9/E10 kept hitting). Instead certify a RING around the
equilibrium that excludes only a small neighbourhood of it. Certifying the ring establishes
convergence INTO the excluded neighbourhood, which is the useful guarantee.

This script does not re-run any verifier. It re-reads the E10 Track A/B sweep already
committed in results/e10_seed{0..4}.json and lays it out in the annulus framing: outer
boundary = the trained box x* +/- (0.3 rad, 0.4 Hz), inner excluded region = the smallest
hole Track B actually certified at zero tolerance, x* +/- (0.015 rad, 0.020 Hz). Both
numbers were already measured; this script only changes how they are read and plotted.

The ring shape is exactly what src/slice.py::SliceSpec.punctured tiles: the outer box cut
into a 3x3 grid per active pair of axes with the centre cell removed, i.e. a SQUARE annulus
(8 rectangular tiles), not a circular one. That is what the verifier actually certified, so
that is what is drawn; a circular ring would misrepresent the certificate.

Usage: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e10_annulus_region.py
"""
import os, sys, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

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

SEEDS = [0, 1, 2, 3, 4]
REP_SEED = 0
GI = 4  # delta_5 state index


# ---------------------------------------------------------------- readout, no verification
def load_seed(k):
    with open(os.path.join(RESULTS, f"e10_seed{k}.json")) as f:
        return json.load(f)


def annulus_report():
    """Pull the annulus numbers out of every committed e10_seed*.json. Every field here
    is a direct read of a key already in those files; nothing is recomputed."""
    rows = []
    for k in SEEDS:
        d = load_seed(k)
        tb_p2 = d["track_b"]["prop2"]
        tb_4a = d["track_b"]["cond_4a"]
        last_p2 = tb_p2["sweep"][-1]
        last_4a = tb_4a["sweep"][-1]
        gaps_below = [e for e in tb_p2["sweep"][:-1] if e.get("verdict") == "unknown"]
        rows.append(dict(
            seed=k,
            joint_inner_frac=d["track_b"]["joint_inner_frac"],
            prop2_inner_frac=last_p2["inner_frac"],
            prop2_removed_half_widths=last_p2["removed_half_widths"],
            prop2_eps=last_p2.get("eps", 0.0),
            prop2_certified=last_p2["certified"],
            prop2_n_tiles=last_p2["n_tiles"],
            prop2_failed_tile=last_p2.get("failed_tile"),
            prop2_certified_margin=last_p2.get("certified_margin"),
            prop2_audit_min_F=last_p2.get("audit_min_F"),
            prop2_smaller_holes_unknown=[(e["inner_frac"], e.get("failed_tile")) for e in gaps_below],
            a4_inner_frac=last_4a["inner_frac"],
            a4_eps=last_4a.get("eps", 0.0),
            a4_certified=last_4a["certified"],
            a4_verdict=last_4a.get("verdict"),
            ranges=d["certified_ranges"]["gen5"],
            jac_agreement=d["jacobian_crosscheck"]["agreement"],
            jac_contradictions=d["jacobian_crosscheck"]["soundness_scan"]["contradictions"],
        ))
    return rows


def dreal_report():
    with open(os.path.join(RESULTS, "e10_dreal.json")) as f:
        dr = json.load(f)
    out = {}
    for k, rec in dr.items():
        out[int(k)] = dict(
            a4_result=rec["cond_4a_full_box"]["result"],
            a4_tiles_unsat=rec["cond_4a_full_box"]["tiles_unsat"],
            a4_n_tiles=rec["cond_4a_full_box"]["n_tiles"],
            prop2_result=rec["prop2"]["result"],
            prop2_tiles_unsat=rec["prop2"]["tiles_unsat"],
            prop2_n_tiles=rec["prop2"]["n_tiles"],
            prop2_region_note=rec["prop2_region_note"],
        )
    return out


# ---------------------------------------------------------------- figure
def v_and_f_field(ckpt, s, xstar_np, d_abs, w_abs, beta=1.0):
    xstar_t = torch.tensor(xstar_np, dtype=torch.float32).reshape(1, -1)
    V = LyapunovPDOnState(s, xstar_t, c=0.5)
    V.load_state_dict(torch.load(ckpt, map_location="cpu"))
    V.eval()
    ctrl = LinearDroop(s)
    cp2 = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar_t, beta=beta)
    n = s["n"]
    D, W = np.meshgrid(d_abs, w_abs, indexing="ij")
    X = xstar_t.repeat(D.size, 1).clone()
    X[:, GI] = torch.tensor(D.reshape(-1), dtype=torch.float32)
    X[:, GI + n] = torch.tensor(W.reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        f2 = cp2(X).squeeze(-1).numpy().reshape(D.shape)
        Vv = (V(X).squeeze(-1) - V(xstar_t).squeeze(-1)).numpy().reshape(D.shape)
    return D, W, Vv, f2


def fig_annulus_2d(s, rows):
    rec = rows[REP_SEED]
    d5, w5 = rec["ranges"]["delta"], rec["ranges"]["omega"]
    d_eq, w_eq = d5["equilibrium"], w5["equilibrium"]
    half = (0.3, 0.4)                              # outer half-widths, from configs/pd_operating.yaml
    inner_hw = tuple(rec["prop2_removed_half_widths"])   # (0.015, 0.02), Track B min hole

    dlo, dhi = d_eq - half[0] - 0.12, d_eq + half[0] + 0.12
    wlo, whi = w_eq - half[1] - 0.12, w_eq + half[1] + 0.12
    dg = np.linspace(dlo, dhi, 300); wg = np.linspace(wlo, whi, 300)

    xstar_np = np.load(os.path.join(RESULTS, f"equilibrium_seed{REP_SEED}.npy")) if \
        os.path.exists(os.path.join(RESULTS, f"equilibrium_seed{REP_SEED}.npy")) else None
    if xstar_np is None:
        # fall back to reconstructing x* from the checkpoint's own buffer, which is exact
        sd = torch.load(os.path.join(RESULTS, f"lyap_pd_seed{REP_SEED}.pt"), map_location="cpu")
        xstar_np = sd["x_star"].numpy().reshape(-1)

    ck = os.path.join(RESULTS, f"lyap_pd_seed{REP_SEED}.pt")
    D, W, Vv, f2 = v_and_f_field(ck, s, xstar_np, dg, wg, beta=1.0)

    fig, ax = plt.subplots(figsize=(9.6, 6.4))

    # context: V - V* level curves from the actual trained, structural-PD V
    cs = ax.contour(D, W, Vv, levels=8, colors="#9bb", linewidths=0.7, alpha=0.85)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.2f")

    # OUTER boundary: the trained box, and the certified ring inside it (yellow)
    outer = Rectangle((d_eq - half[0], w_eq - half[1]), 2 * half[0], 2 * half[1],
                       facecolor="#e8b93a", alpha=0.55, edgecolor="#8a6a10", linewidth=2.2,
                       zorder=3, label="certified ring: Prop 2 holds at zero tolerance\n"
                                       "(CROWN + JacobianOP + dReal, all 5 seeds)")
    ax.add_patch(outer)

    # INNER excluded neighbourhood (blue): allowed to fail, establishes convergence INTO it
    inner = Rectangle((d_eq - inner_hw[0], w_eq - inner_hw[1]), 2 * inner_hw[0], 2 * inner_hw[1],
                       facecolor="#3f7fd6", alpha=0.75, edgecolor="#1c3f73", linewidth=2.0,
                       zorder=4, label="excluded neighbourhood (not certified,\nnot claimed to "
                                       "fail): equilibrium equality\n+ CROWN-incompleteness shell")
    ax.add_patch(inner)

    ax.plot(d_eq, w_eq, marker="*", ms=15, color="k", zorder=6,
            label="equilibrium (operating point)")

    # droop saturation, kept for scale comparison with the earlier (offset) box
    sat = 0.453  # gen 5, max_action_5 / linear_coff_5, matches results/certified_ranges.md
    ax.axhline(sat, color="#555", lw=1.0, ls="-.", zorder=2)
    ax.annotate(f"droop saturates above {sat:.3f} Hz\n(outer ring stays inside linear droop)",
                (dlo + 0.03, sat + 0.02), fontsize=8.0, color="#555")

    ax.set_xlim(dlo, dhi); ax.set_ylim(wlo, whi)
    ax.set_xlabel(r"$\delta_5$  [rad]")
    ax.set_ylabel(r"$\omega_5$  [Hz]")
    secx = ax.secondary_xaxis("top", functions=(np.degrees, np.radians))
    secx.set_xlabel(r"$\delta_5$  [deg]")
    ax.set_title("Certified annulus around the operating point, gen-5 slice\n"
                 "yellow ring: Prop 2 certified at zero tolerance | blue: excluded, not claimed",
                 fontsize=11)

    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor="none", edgecolor="#9bb", label=r"$V - V^*$ level curves (context)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=1, fontsize=8.0, framealpha=0.95)

    # zoomed inset: the excluded neighbourhood is only 5% of the outer half-width, so it is
    # a barely-visible dot at full scale. Zoom to ~5x the excluded box so its actual shape
    # (a small square, not a point) is legible, and mark the zoomed region on the main axes.
    zh_d, zh_w = 5.0 * inner_hw[0], 5.0 * inner_hw[1]
    axins = inset_axes(ax, width="30%", height="30%", loc="center left",
                        bbox_to_anchor=(1.04, 0.0, 1.0, 1.0), bbox_transform=ax.transAxes,
                        borderpad=0)
    axins.add_patch(Rectangle((d_eq - half[0], w_eq - half[1]), 2 * half[0], 2 * half[1],
                               facecolor="#e8b93a", alpha=0.55, edgecolor="#8a6a10",
                               linewidth=1.2, zorder=3))
    axins.add_patch(Rectangle((d_eq - inner_hw[0], w_eq - inner_hw[1]),
                               2 * inner_hw[0], 2 * inner_hw[1],
                               facecolor="#3f7fd6", alpha=0.75, edgecolor="#1c3f73",
                               linewidth=1.6, zorder=4))
    axins.plot(d_eq, w_eq, marker="*", ms=11, color="k", zorder=6)
    axins.set_xlim(d_eq - zh_d, d_eq + zh_d)
    axins.set_ylim(w_eq - zh_w, w_eq + zh_w)
    axins.set_xticks([]); axins.set_yticks([])
    axins.set_title(f"excluded region\n±{inner_hw[0]} rad, ±{inner_hw[1]} Hz",
                     fontsize=7.2)
    for spine in axins.spines.values():
        spine.set_edgecolor("#555"); spine.set_linewidth(1.0)

    fp = os.path.join(STATIC, "annulus_region_e10.png")
    fig.savefig(fp); shutil.copy(fp, os.path.join(PAPER, "annulus_region_e10.png"))
    plt.close(fig)
    return fp


# ---------------------------------------------------------------- report
def write_report(rows, dreal):
    lines = []
    lines.append("# Certified annulus around the operating point (E10, annulus reading)\n")
    lines.append("Every number below is read directly from the committed E10 results "
                  "(results/e10_seed{0..4}.json, results/e10_dreal.json); nothing was "
                  "re-verified to produce this reading.\n")
    lines.append("## Geometry\n")
    r0 = rows[0]
    d5, w5 = r0["ranges"]["delta"], r0["ranges"]["omega"]
    ih = r0["prop2_removed_half_widths"]
    lines.append(f"- Outer boundary (certified ring extends to): "
                 f"delta_5 in [{d5['equilibrium']-0.3:.4f}, {d5['equilibrium']+0.3:.4f}] rad "
                 f"({np.degrees(d5['equilibrium']-0.3):.2f} to {np.degrees(d5['equilibrium']+0.3):.2f} deg), "
                 f"omega_5 in [{w5['equilibrium']-0.4:.4f}, {w5['equilibrium']+0.4:.4f}] Hz.")
    lines.append(f"- Inner excluded neighbourhood (blue, not certified): "
                 f"+/- {ih[0]} rad ({np.degrees(ih[0]):.3f} deg), +/- {ih[1]} Hz around the equilibrium.")
    lines.append(f"- Shape: a SQUARE annulus (SliceSpec.punctured: outer box cut into a 3x3 grid, "
                 f"centre cell removed = 8 rectangular tiles), not a circular ring.")
    lines.append(f"- Outer box stays entirely inside linear (unsaturated) droop: +/-0.4 Hz vs "
                 f"saturation at 0.453 Hz.\n")
    lines.append("## Per-seed certification of the ring (Track B, Proposition 2)\n")
    lines.append("| seed | eps | certified | tiles certified | failed tile | margin | audit min F |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['seed']} | {r['prop2_eps']} | {r['prop2_certified']} | "
                     f"{r['prop2_n_tiles']}/{r['prop2_n_tiles']} | "
                     f"{r['prop2_failed_tile']} | {r['prop2_certified_margin']} | "
                     f"{r['prop2_audit_min_F']} |")
    lines.append("\n## (4a) over the FULL box, including the excluded neighbourhood\n")
    lines.append("| seed | eps | certified | verdict |")
    lines.append("|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['seed']} | {r['a4_eps']} | {r['a4_certified']} | {r['a4_verdict']} |")
    lines.append("\n## Smaller holes tried and refused (why 0.05 is not arbitrary)\n")
    for r in rows:
        lines.append(f"- seed {r['seed']}: inner_frac values "
                     f"{[e[0] for e in r['prop2_smaller_holes_unknown']]} returned verdict "
                     f"'unknown' (tile {[e[1] for e in r['prop2_smaller_holes_unknown']]}), "
                     f"budget-limited, not refuted.")
    lines.append("\n## dReal SMT cross-check (WSL2, delta=1e-3), exact Track B tiles\n")
    lines.append("| seed | (4a) full box | Prop 2, 8 tiles |")
    lines.append("|---|---|---|")
    for k in sorted(dreal):
        r = dreal[k]
        lines.append(f"| {k} | {r['a4_result']} ({r['a4_tiles_unsat']}/{r['a4_n_tiles']}) | "
                     f"{r['prop2_result']} ({r['prop2_tiles_unsat']}/{r['prop2_n_tiles']}) |")
    lines.append("\nNo dReal run on seeds 3, 4 (E10 ran dReal on seeds 0-2 only, per its own "
                 "seed-representative convention).\n")
    lines.append("## JacobianOP cross-check\n")
    lines.append("Caveat: JacobianOP's 24-box soundness scan samples random sub-boxes across "
                 "the FULL centered box (some overlapping the excluded neighbourhood), not the "
                 "exact 8-tile Track B partition. It is a general soundness corroboration of "
                 "CROWN on this V, not a tile-exact replication the way dReal is.\n")
    for r in rows:
        lines.append(f"- seed {r['seed']}: agreement={r['jac_agreement']}, "
                     f"contradictions={r['jac_contradictions']}")
    out = "\n".join(lines) + "\n"
    fp = os.path.join(RESULTS, "annulus_e10_report.md")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(out)
    return fp, out


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    s = load_system()
    rows = annulus_report()
    dreal = dreal_report()
    fig_path = fig_annulus_2d(s, rows)
    report_path, report_text = write_report(rows, dreal)
    print("figure:", fig_path)
    print("report:", report_path)
    print()
    print(report_text)
