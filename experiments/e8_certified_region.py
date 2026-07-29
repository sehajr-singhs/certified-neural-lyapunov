"""E8 - where the certified region actually sits, in physical coordinates.

Answers Prof. Cui's two requests. Everything here is a READ-OUT of results already
produced and committed; no property is re-certified and no verifier is re-run, so
this script cannot change any claim. It reads results/e7{_4d}_seed{k}.json for the
certified rho, results/equilibrium_seed{k}.npy for the operating point, and the
committed lyap_certtrain{_4d}_seed{k}.pt for the trained V used in the context
contours.

  Task 1: static/figures/certified_region_2d.png, the certified region for the 2-D
          gen-5 slice drawn in absolute (delta_5, omega_5), with the equilibrium and
          the repo's operating references on the same axes.
  Task 2: results/certified_ranges_slice2.json, results/certified_ranges_slice4.json,
          and results/certified_ranges.md, the certified min/max of every varying
          delta_i and omega_i.

SOUNDNESS, the point that must not be blurred. The certified region of this pipeline
is an axis-aligned BOX, not a V-sublevel set. src/slice.py::SliceSpec.box builds
    B(rho) = { x : x*_d + INNER <= x_d <= x*_d + INNER + rho  for every active dim d,
                   x_d = x*_d                                  for every pinned dim d }
and src/verify.py::certify_box certifies condition (4b) over exactly that box by
CROWN plus input-space branch-and-bound. So rho is a box SIDE LENGTH, and the
per-variable certified ranges below are that box's per-axis bounds. They are EXACT
AND SOUND, read off the certified region itself, not sampled inner estimates. The
V contours in the figure are dense evaluation for context and are labelled as such;
nothing in the certificate rests on them.

Usage: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e8_certified_region.py
"""
import os, sys, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
from data import load_system
from lyapunov import LyapunovOnState
from controller import LinearDroop
from graphs import LyapunovCondition
from slice import SliceSpec

STATIC = os.path.join(ROOT, "static", "figures")
PAPER = os.path.join(ROOT, "paper", "figures")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(STATIC, exist_ok=True); os.makedirs(PAPER, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 140, "savefig.bbox": "tight"})

SEEDS = [0, 1, 2, 3, 4]
REP_SEED = 0                      # representative seed for the figure and the V field


# ---------------------------------------------------------------- result loading
def e7_tag(slice_dim):
    return "" if slice_dim == 2 else f"_{slice_dim}d"


def load_e7(slice_dim, seed):
    p = os.path.join(RESULTS, f"e7{e7_tag(slice_dim)}_seed{seed}.json")
    with open(p) as f:
        return json.load(f), os.path.relpath(p, ROOT)


def load_all_seeds(slice_dim):
    """Every seed's certified rho, so the reported region is the one every seed
    reaches, not the best seed's."""
    rhos, betas, srcs = [], [], []
    for k in SEEDS:
        d, p = load_e7(slice_dim, k)
        rhos.append(float(d["certified_rho"])); betas.append(float(d["prop2_beta_max"]))
        srcs.append(p)
    return rhos, betas, srcs


def xstar_of(seed):
    return np.load(os.path.join(RESULTS, f"equilibrium_seed{seed}.npy")).reshape(-1)


# ---------------------------------------------------------------- operating refs
def operating_reference(s):
    """Reference bands for "where the grid actually runs", every one of them read
    from the repo or derived from the shipped grid model. No external standard is
    quoted, because none is in the repo.

      equilibrium      : results/equilibrium_seed{k}.npy, the operating point itself
      droop_saturation : |omega_i| <= max_action_i / linear_coff_i, the frequency
                         beyond which the certified controller is hard-saturated,
                         from upstream Sol_lossy_std_0221.mat and MAX_ACTION
      disturbance_env  : experiments/e6_algorithm2.py::disturbances(ang=0.3, freq=0.4),
                         the transient-stability excursion the repo simulates
      train_small_std  : experiments/e0_reproduce.py DELTA_STD_SMALL / OMEGA_STD_SMALL,
                         her "smaller region" sampling std (0.2 rad, 0.5 Hz)
    """
    sat = np.asarray(s["max_action"]) / np.asarray(s["linear_coff"])
    return dict(
        droop_saturation_hz=sat.tolist(),
        disturbance_env=dict(delta_rad=0.3, omega_hz=0.4,
                             source="experiments/e6_algorithm2.py::disturbances"),
        train_small_std=dict(delta_rad=0.2, omega_hz=0.5,
                             source="experiments/e0_reproduce.py DELTA_STD_SMALL/OMEGA_STD_SMALL"),
        note=("These are the repo's own references for normal operation. The equilibrium "
              "is the operating point; the other three are excursion scales the repo "
              "trains or simulates over. No external grid standard is quoted because "
              "none is shipped here."))


# ------------------------------------------------- what happens AT the operating point
def operating_point_diagnostic(s, slice_dim, active_buses, beta, inner=0.05):
    """Dense evaluation of (4b) and Prop-2 on the operating envelope around x*, the
    region the certified box does NOT cover. This is EVALUATION, not verification: a
    grid of points, no bound propagation, no branch-and-bound. It cannot certify
    anything. It is reported because a positive Lie found by evaluation is a genuine
    violation (an actual state with an actual sign), which tells us whether shifting
    the certified box toward x* could ever work for the V we have.

    Envelope: x* +/- (0.3 rad, 0.4 Hz) on the active coordinates, the disturbance scale
    experiments/e6_algorithm2.py simulates."""
    xs = xstar_of(REP_SEED)
    xstar_t = torch.tensor(xs, dtype=torch.float32).reshape(1, -1)
    ck = os.path.join(RESULTS, f"lyap_certtrain{e7_tag(slice_dim)}_seed{REP_SEED}.pt")
    V = LyapunovOnState(s); V.load_state_dict(torch.load(ck)); V.eval()
    c4b = LyapunovCondition(s, V, LinearDroop(s), mode="4b", x_star=xstar_t)
    cp2 = LyapunovCondition(s, V, LinearDroop(s), mode="prop2", x_star=xstar_t, beta=beta)
    sp = SliceSpec(s, active_buses)
    n = s["n"]
    ang, frq = 0.3, 0.4

    m = 41 if slice_dim == 2 else 13          # keep the N-D grid affordable
    axes = []
    for d in sp.active_dims:
        half = ang if d < n else frq
        axes.append(np.linspace(xs[d] - half, xs[d] + half, m))
    mesh = np.meshgrid(*axes, indexing="ij")
    npts = mesh[0].size
    X = xstar_t.repeat(npts, 1).clone()
    for j, d in enumerate(sp.active_dims):
        X[:, d] = torch.tensor(mesh[j].reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        lie = c4b.lie(X).squeeze(-1).numpy()
        f2 = cp2(X).squeeze(-1).numpy()       # F = -(Lie + beta (V - V*)), want F > 0
    return dict(
        method="DENSE EVALUATION, not verification",
        method_note=("A grid of points evaluated exactly, with no bound propagation and no "
                     "branch-and-bound. It certifies nothing. A positive Lie here IS a genuine "
                     "violation of (4b) at a real state; the absence of one would prove nothing."),
        envelope=dict(delta_half_width_rad=ang, omega_half_width_hz=frq,
                      centre="x* (the operating point)", grid_points_per_axis=m,
                      total_points=int(npts),
                      source="experiments/e6_algorithm2.py::disturbances(ang=0.3, freq=0.4)"),
        cond_4b=dict(frac_points_lie_ge_0=float((lie >= 0).mean()),
                     max_lie=float(lie.max()),
                     note="Lie >= 0 violates (4b). Lie is exactly 0 at x* by construction."),
        prop2=dict(beta=beta, frac_points_F_le_0=float((f2 <= 0).mean()),
                   min_F=float(f2.min()),
                   note=("F = -(Lie + beta (V - V*)); F <= 0 violates Prop 2. Prop 2 admits "
                         "equality at x*, so unlike (4b) it is not structurally blocked there.")))


# ---------------------------------------------------------------- Task 2: ranges
def certified_ranges(s, slice_dim, active_buses, inner=0.05):
    """EXACT certified per-variable ranges: the certified box's per-axis bounds.

    The verifier certifies (4b) over the closed box B(rho) on the active coordinates
    with every other coordinate pinned at x*, so min/max of each varying variable over
    the certified region are the box edges by construction. Nothing is sampled."""
    rhos, betas, srcs = load_all_seeds(slice_dim)
    rho = float(min(rhos))                 # the region EVERY seed certifies
    sp = SliceSpec(s, active_buses)
    n = s["n"]
    xs = xstar_of(REP_SEED)
    # equilibrium is seed-invariant here; assert it rather than assume it
    for k in SEEDS:
        assert np.allclose(xs, xstar_of(k), atol=1e-6), f"equilibrium differs at seed {k}"

    per_gen = {}
    for b in active_buses:
        di, oi = b - 1, b - 1 + n
        per_gen[f"gen{b}"] = dict(
            delta=dict(unit="rad", equilibrium=float(xs[di]),
                       min=float(xs[di] + inner), max=float(xs[di] + inner + rho),
                       min_deg=float(np.degrees(xs[di] + inner)),
                       max_deg=float(np.degrees(xs[di] + inner + rho)),
                       state_index=di),
            omega=dict(unit="Hz", equilibrium=float(xs[oi]),
                       min=float(xs[oi] + inner), max=float(xs[oi] + inner + rho),
                       state_index=oi))
    pinned = [i for i in range(2 * n) if i not in sp.active_dims]
    return dict(
        experiment="e8_certified_region",
        slice_dim=slice_dim, active_buses=active_buses, active_dims=sp.active_dims,
        certified_rho=rho, certified_rho_per_seed=dict(zip(map(str, SEEDS), rhos)),
        prop2_beta_max=float(min(betas)), prop2_beta_per_seed=dict(zip(map(str, SEEDS), betas)),
        prop2_beta_region=dict(
            rho=1.0, note=("the exponential rate Lie <= -beta (V - V*) is certified on the "
                           "SMALLER rho=1.0 box [x*+0.05, x*+1.05], a subset of the (4b) region")),
        inner_offset=inner,
        property_certified="(4b) Lie(x) = grad V . f(x, u_droop(x)) < 0",
        region_form="axis-aligned box [x* + inner, x* + inner + rho] on active dims, pinned at x* elsewhere",
        bound_type="EXACT",
        bound_note=("These are the per-axis bounds of the certified box itself, not a sampled "
                    "estimate of a sublevel set. The certified region is the box; rho is a side "
                    "length, not a V-sublevel radius. Every reported min/max is therefore a sound "
                    "and tight description of the certified region's extent in that variable."),
        equilibrium_in_region=False,
        equilibrium_note=("The box is offset off the equilibrium by inner=0.05 in every active "
                          "coordinate, so x* is NOT inside the certified region. The offset is "
                          "deliberate: in the reduced coordinates z = [delta_i - delta_1, "
                          "omega_i - omega_1] the Lie derivative is structurally 0 at x*, so (4b) "
                          "with strict negativity cannot hold on any region containing x*. "
                          "See NOTES.md, 'two-bus reduced-coordinate equilibrium trap'."),
        pinned_dims=pinned,
        pinned_note=(f"The certified set is a {slice_dim}-D box embedded in the 20-D state. The other "
                     f"{len(pinned)} coordinates are pinned exactly at x* (zero width), so nothing is "
                     "certified for states where they move."),
        ranges=per_gen,
        operating_reference=operating_reference(s),
        operating_point_diagnostic=operating_point_diagnostic(
            s, slice_dim, active_buses, float(min(betas)), inner),
        sources=srcs,
        verifier="src/verify.py::certify_box, CROWN + input-space BaB, eps=0, PGD-audited")


def ranges_markdown(recs):
    """One readable table per slice, in the repo's plain register. Paste-ready."""
    L = []
    L.append("# Certified region: where it sits, per variable")
    L.append("")
    L.append("Every number below is the per-axis bound of the certified box itself, so the")
    L.append("ranges are EXACT, not sampled inner estimates. The certified region of this")
    L.append("pipeline is an axis-aligned box, not a V-sublevel set: rho is a box side length.")
    L.append("The certified property is (4b), Lie = grad V . f(x, u_droop(x)) < 0, over the")
    L.append("whole box, verified by CROWN plus input-space branch-and-bound and audited by")
    L.append("an independent PGD attack.")
    L.append("")
    for r in recs:
        sd = r["slice_dim"]
        L.append(f"## {sd}-D slice, generators {', '.join(str(b) for b in r['active_buses'])}")
        L.append("")
        L.append(f"Certified rho = {r['certified_rho']} on all of seeds "
                 f"{', '.join(map(str, SEEDS))}. Prop-2 rate beta = {r['prop2_beta_max']} on the "
                 f"rho = 1.0 sub-box. Box offset off the equilibrium: inner = {r['inner_offset']}.")
        L.append("")
        L.append("| variable | unit | equilibrium | certified min | certified max | width |")
        L.append("|---|---|---|---|---|---|")
        for g, v in r["ranges"].items():
            d, o = v["delta"], v["omega"]
            gi = g.replace("gen", "")
            L.append(f"| delta_{gi} | rad | {d['equilibrium']:.4f} | {d['min']:.4f} | {d['max']:.4f} | "
                     f"{d['max'] - d['min']:.4f} |")
            L.append(f"| delta_{gi} | deg | {np.degrees(d['equilibrium']):.2f} | {d['min_deg']:.2f} | "
                     f"{d['max_deg']:.2f} | {d['max_deg'] - d['min_deg']:.2f} |")
            L.append(f"| omega_{gi} | Hz | {o['equilibrium']:.4f} | {o['min']:.4f} | {o['max']:.4f} | "
                     f"{o['max'] - o['min']:.4f} |")
        L.append("")
        L.append(f"All other {len(r['pinned_dims'])} of the 20 state coordinates are pinned exactly at "
                 "x*, zero width. Nothing is certified for states in which they move.")
        L.append("")
    r0 = recs[0]
    ref = r0["operating_reference"]
    L.append("## The same ranges next to where the grid actually runs")
    L.append("")
    L.append("Reference bands, all read from this repo or derived from the shipped grid model:")
    L.append("")
    L.append("| reference | delta scale (rad) | omega scale (Hz) | source |")
    L.append("|---|---|---|---|")
    L.append(f"| operating point (equilibrium) | delta_5* = {r0['ranges']['gen5']['delta']['equilibrium']:.4f} | "
             f"omega* = 0 | results/equilibrium_seed0.npy |")
    L.append(f"| droop saturation, gen 5 | n/a | {ref['droop_saturation_hz'][4]:.4f} | "
             "max_action_5 / linear_coff_5 |")
    L.append(f"| droop saturation, gen 9 | n/a | {ref['droop_saturation_hz'][8]:.4f} | "
             "max_action_9 / linear_coff_9 |")
    L.append(f"| simulated disturbance envelope | {ref['disturbance_env']['delta_rad']} | "
             f"{ref['disturbance_env']['omega_hz']} | {ref['disturbance_env']['source']} |")
    L.append(f"| her 'smaller region' training std | {ref['train_small_std']['delta_rad']} | "
             f"{ref['train_small_std']['omega_hz']} | {ref['train_small_std']['source']} |")
    L.append("")
    L.append("Reading it plainly. The certified region is large but it is not where the grid")
    L.append("runs. It is offset off the equilibrium by 0.05 in every varying coordinate and")
    L.append("extends 2.5 further out, so it covers frequency deviations from 0.05 Hz to")
    L.append("2.55 Hz and angles from about 26 deg to 170 deg at generator 5, while normal")
    L.append("operation sits at omega = 0 and delta_5 = 23.4 deg. The equilibrium is outside")
    L.append("the certified region, not merely near its edge, and so is the whole")
    L.append("small-signal neighbourhood the grid normally occupies. Nearly the entire")
    L.append("certified frequency range is past droop saturation "
             f"({ref['droop_saturation_hz'][4]:.3f} Hz at generator 5), so what is certified is")
    L.append("large-excursion behaviour under a hard-saturated controller.")
    L.append("")
    L.append("## What happens at the operating point itself")
    L.append("")
    L.append("The gap above is not only a gap in what was verified. Evaluating the trained V")
    L.append("directly on a grid over the operating envelope, x* +/- 0.3 rad and +/- 0.4 Hz,")
    L.append("gives the following. This is dense evaluation, NOT verification: it certifies")
    L.append("nothing, but a positive Lie it finds is a genuine violation at a real state.")
    L.append("")
    L.append("| slice | points | fraction with Lie >= 0, violating (4b) | max Lie | fraction violating Prop 2 at beta | min Prop-2 F |")
    L.append("|---|---|---|---|---|---|")
    for r in recs:
        d = r["operating_point_diagnostic"]
        L.append(f"| {r['slice_dim']}-D | {d['envelope']['total_points']} | "
                 f"{100 * d['cond_4b']['frac_points_lie_ge_0']:.1f}% | {d['cond_4b']['max_lie']:.3f} | "
                 f"{100 * d['prop2']['frac_points_F_le_0']:.1f}% | {d['prop2']['min_F']:.3f} |")
    L.append("")
    L.append("So (4b) does not merely go unverified near the operating point, it genuinely")
    L.append("fails there for this V, on about half the envelope, with Lie as large as")
    L.append(f"+{recs[0]['operating_point_diagnostic']['cond_4b']['max_lie']:.1f}. Moving the")
    L.append("certified box onto x* would not succeed with the network as trained. The box is")
    L.append("offset because the property is false nearby, not because the verifier was weak.")
    L.append("")
    L.append("Part of that is structural and unavoidable. V is a function of the reduced")
    L.append("coordinates z = [delta_i - delta_1, omega_i - omega_1], in which the Lie")
    L.append("derivative is exactly 0 at the equilibrium, so strict (4b) negativity cannot hold")
    L.append("on any region containing x*. That argument alone would suggest Proposition 2 is")
    L.append("the fix, since Lie <= -beta (V - V*) admits equality at x* with both sides 0.")
    L.append("The measurement says otherwise: at the certified beta the Prop-2 condition is")
    L.append(f"also violated on {100 * recs[0]['operating_point_diagnostic']['prop2']['frac_points_F_le_0']:.0f}% "
             f"of the same envelope, min F = {recs[0]['operating_point_diagnostic']['prop2']['min_F']:.1f}.")
    L.append("So the failure near x* is not only the structural zero, the trained V is simply")
    L.append("not a valid Lyapunov function on the operating neighbourhood. That is consistent")
    L.append("with what E2 already found on the as-trained net, that V is not positive definite")
    L.append("at x* (34% of directions in a 0.02 ball have V < V*, NOTES.md).")
    L.append("")
    L.append("The reason is visible in the protocol rather than mysterious: certified training")
    L.append("optimizes the CROWN bound over the offset box and nowhere else, so V's behaviour")
    L.append("on the operating neighbourhood is unconstrained by the loss and unmeasured by the")
    L.append("headline rho. Shifting the certified region onto the operating conditions is")
    L.append("therefore a retraining question, not a re-verification question: the target box")
    L.append("has to include the operating neighbourhood, under Prop 2 rather than strict (4b)")
    L.append("so the equilibrium is admissible, and (4a) positive definiteness has to be")
    L.append("enforced at x* at the same time. None of that has been run, and nothing here")
    L.append("claims it would succeed.")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- Task 1: figure
def v_and_lie_field(ckpt, xstar_t, s, d_abs, w_abs, gi):
    """V - V* and Lie over the absolute (delta_5, omega_5) plane, from the committed
    trained network. Dense evaluation for context only; the certificate is the box."""
    V = LyapunovOnState(s); V.load_state_dict(torch.load(ckpt)); V.eval()
    cond = LyapunovCondition(s, V, LinearDroop(s), mode="4b", x_star=xstar_t)
    n = s["n"]
    D, W = np.meshgrid(d_abs, w_abs, indexing="ij")
    X = xstar_t.repeat(D.size, 1).clone()
    X[:, gi] = torch.tensor(D.reshape(-1), dtype=torch.float32)
    X[:, gi + n] = torch.tensor(W.reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        lie = cond.lie(X).squeeze(-1).numpy().reshape(D.shape)
        Vv = (cond.V(X).squeeze(-1) - cond.V_star).numpy().reshape(D.shape)
    return D, W, Vv, lie


def fig_certified_region_2d(s, rec2):
    """The 2-D gen-5 certified region in absolute physical coordinates."""
    gi = 4                                     # delta_5 state index
    xs = xstar_of(REP_SEED)
    xstar_t = torch.tensor(xs, dtype=torch.float32).reshape(1, -1)
    d5, w5 = rec2["ranges"]["gen5"]["delta"], rec2["ranges"]["gen5"]["omega"]
    rho, inner = rec2["certified_rho"], rec2["inner_offset"]

    # plot window: the certified box plus enough room to show the equilibrium and
    # the operating references sitting outside it
    dlo, dhi = d5["equilibrium"] - 0.55, d5["max"] + 0.35
    wlo, whi = w5["equilibrium"] - 0.55, w5["max"] + 0.35
    dg = np.linspace(dlo, dhi, 300); wg = np.linspace(wlo, whi, 300)
    ck = os.path.join(RESULTS, f"lyap_certtrain_seed{REP_SEED}.pt")
    D, W, Vv, lie = v_and_lie_field(ck, xstar_t, s, dg, wg, gi)

    fig, ax = plt.subplots(figsize=(7.6, 6.4))

    # context: V - V* level curves from the real trained V (dense evaluation)
    cs = ax.contour(D, W, Vv, levels=8, colors="#9bb", linewidths=0.7, alpha=0.85)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f")
    # context: where dense evaluation finds Lie >= 0
    ax.contourf(D, W, lie, levels=[0.0, lie.max() + 1.0], colors=["#f2c4c4"], alpha=0.55)
    ax.contour(D, W, lie, levels=[0.0], colors="#c33", linewidths=1.0, linestyles="--")

    # THE CERTIFIED REGION: the exact box certify_box verified
    ax.add_patch(Rectangle((d5["min"], w5["min"]), rho, rho, facecolor="#2f8f5b",
                           alpha=0.30, edgecolor="#176b42", linewidth=2.4, zorder=4,
                           label=f"certified region (4b), exact box, rho = {rho}"))

    # the operating point
    ax.plot(d5["equilibrium"], w5["equilibrium"], marker="*", ms=17, color="k",
            zorder=6, label="equilibrium (operating point)")

    # operating references, all from the repo
    ref = rec2["operating_reference"]
    env = ref["disturbance_env"]
    ax.add_patch(Rectangle((d5["equilibrium"] - env["delta_rad"], w5["equilibrium"] - env["omega_hz"]),
                           2 * env["delta_rad"], 2 * env["omega_hz"], fill=False,
                           edgecolor="k", linestyle=":", linewidth=1.6, zorder=5,
                           label="simulated disturbance envelope\n(+/- 0.3 rad, +/- 0.4 Hz)"))
    sat = ref["droop_saturation_hz"][4]
    ax.axhline(sat, color="#555", lw=1.0, ls="-.", zorder=3)
    ax.annotate(f"droop saturates above {sat:.3f} Hz", (dlo + 0.05, sat + 0.05),
                fontsize=8.5, color="#555")

    ax.set_xlim(dlo, dhi); ax.set_ylim(wlo, whi)
    ax.set_xlabel(r"$\delta_5$  [rad]")
    ax.set_ylabel(r"$\omega_5$  [Hz]")
    secx = ax.secondary_xaxis("top", functions=(np.degrees, np.radians))
    secx.set_xlabel(r"$\delta_5$  [deg]")
    ax.set_title("Certified region for the gen-5 slice, in physical coordinates\n"
                 "certified region is the exact verified box; the equilibrium is outside it",
                 fontsize=11.5)

    # legend entry for the dense-evaluation shading, drawn as a proxy so the label
    # can say plainly that it is not part of the certificate
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor="#f2c4c4", alpha=0.55, edgecolor="#c33", linestyle="--",
                      label="dense evaluation: Lie >= 0 (not certified either way)"),
                Line2D([0], [0], color="#9bb", lw=0.9,
                       label=r"$V - V^*$ level curves (dense evaluation)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=8.4, framealpha=0.95)

    fp = os.path.join(STATIC, "certified_region_2d.png")
    fig.savefig(fp); shutil.copy(fp, os.path.join(PAPER, "certified_region_2d.png"))
    plt.close(fig)
    print("wrote static/figures/certified_region_2d.png")


# ---------------------------------------------------------------- driver
def main():
    s = load_system()
    rec2 = certified_ranges(s, 2, [5])
    rec4 = certified_ranges(s, 4, [5, 9])
    for r in (rec2, rec4):
        p = os.path.join(RESULTS, f"certified_ranges_slice{r['slice_dim']}.json")
        with open(p, "w") as f:
            json.dump(r, f, indent=2)
        print("wrote", os.path.relpath(p, ROOT))
    md = ranges_markdown([rec2, rec4])
    p = os.path.join(RESULTS, "certified_ranges.md")
    with open(p, "w") as f:
        f.write(md)
    print("wrote", os.path.relpath(p, ROOT))
    fig_certified_region_2d(s, rec2)
    print()
    print(md)


if __name__ == "__main__":
    main()
