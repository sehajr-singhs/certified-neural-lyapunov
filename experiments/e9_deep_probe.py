"""E9 deep probe: is the Prop-2 failure verifier incompleteness, or just budget?

The E9 measure stage follows the E7 protocol exactly: method="CROWN", min_width=0.02,
and a short per-call time budget. Under that protocol every Prop-2 failure came back
`unknown` (timeout or unresolved_leaves) with no counterexample, and dense evaluation
found no violation anywhere in the operating box. That is consistent with two very
different explanations, and reporting the wrong one would be a false claim:

  (a) the property is true and the verifier cannot close it at this budget/tightness,
  (b) the property is true and the verifier cannot close it at ANY budget/tightness.

This script separates them by re-verifying the SAME property on the SAME network with
strictly more verifier effort, in three ways at once:

  method  CROWN -> CROWN-Optimized. Both are sound; CROWN-Optimized is tighter. NOTES.md
          records the gap mattering before: on the E7 certified annulus the ladder was
          IBP -132.0, CROWN -32.5, CROWN-Optimized +2.0, and only CROWN-Optimized
          cleared zero. Using the tighter sound bound is a strictly better verifier,
          not a weaker standard.
  budget  15s -> 600s per call.
  min_width 0.02 -> 0.005, so branch-and-bound may refine four times further.

Nothing here relaxes soundness: eps is unchanged, every certificate is still PGD
audited, and a `violation` verdict would still be a genuine violation. Only the effort
changes. If the property certifies here, the honest statement is that the E9 headline
was budget-limited and the deep numbers are the real ones. If it still returns
`unknown`, the incompleteness claim is earned.

Usage: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e9_deep_probe.py --seed 0
"""
import os, sys, json, time, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import numpy as np, torch
from data import load_system
from lyapunov import LyapunovOnState
from controller import LinearDroop
from graphs import LyapunovCondition
from verify import certify_box, audit_verified
from slice import SliceSpec
import e9_operating_region as e9

DEEP = dict(method="CROWN-Optimized", min_width=0.005, budget=600)


def deep_certify_scaled(cond, sp, xstar, half, scale, eps, seed):
    hs = [scale * h for h in half]
    xL, xU = sp.box(xstar, [-h for h in hs], hs)
    t0 = time.time()
    r = certify_box(cond, xL, xU, eps=eps, method=DEEP["method"],
                    min_width=DEEP["min_width"], time_budget=DEEP["budget"], seed=seed)
    rec = dict(scale=scale, eps=eps, verdict=r["verdict"], certified=bool(r["certified"]),
               subdomains=r.get("subdomains"), seconds=round(time.time() - t0, 1),
               certified_lower_bound_F=r.get("certified_lower_bound_F"),
               worst_lower_bound=r.get("worst_lower_bound", r.get("worst_intermediate_lb")),
               reason=r.get("reason"), F_at_ce=r.get("F_at_ce"))
    if r["certified"]:
        a = float(audit_verified(cond, xL, xU, eps=eps, seed=seed + 7))
        rec["audit_min_F"] = round(a, 6)
        if a < -(eps + 1e-3):
            rec["certified"] = False; rec["audit_rejected"] = True
    return rec


def deep_certify_punctured(cond, sp, xstar, half, scale, frac, seed):
    hs = [scale * h for h in half]
    boxes = sp.punctured(xstar, hs, frac)
    subs, secs, margin, worst_audit = 0, 0.0, float("inf"), float("inf")
    for i, (xL, xU) in enumerate(boxes):
        t0 = time.time()
        r = certify_box(cond, xL, xU, eps=0.0, method=DEEP["method"],
                        min_width=DEEP["min_width"], time_budget=DEEP["budget"], seed=seed + i)
        subs += r.get("subdomains", 0) or 0; secs += time.time() - t0
        if not r["certified"]:
            return dict(scale=scale, inner_frac=frac, certified=False, failed_tile=i,
                        n_tiles=len(boxes), verdict=r["verdict"], reason=r.get("reason"),
                        worst_lower_bound=r.get("worst_lower_bound",
                                                r.get("worst_intermediate_lb")),
                        F_at_ce=r.get("F_at_ce"), subdomains=subs, seconds=round(secs, 1))
        margin = min(margin, r.get("certified_lower_bound_F", 0.0))
        a = float(audit_verified(cond, xL, xU, eps=0.0, seed=seed + 7 + i))
        worst_audit = min(worst_audit, a)
        if a < -1e-3:
            return dict(scale=scale, inner_frac=frac, certified=False, audit_rejected=True,
                        failed_tile=i, audit_min_F=round(a, 6), n_tiles=len(boxes),
                        subdomains=subs, seconds=round(secs, 1))
    return dict(scale=scale, inner_frac=frac, certified=True, n_tiles=len(boxes),
                certified_margin=round(float(margin), 6),
                audit_min_F=round(float(worst_audit), 6),
                subdomains=subs, seconds=round(secs, 1),
                removed_half_widths=[round(frac * scale * h, 5) for h in half])


def main(seed):
    s = load_system()
    with open(os.path.join(ROOT, "results", f"e9_seed{seed}.json")) as f:
        base = json.load(f)
    half = base["target_region"]["half_widths"]
    beta = float(base["condition"]["beta_train"])
    buses = base["active_buses"]
    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                         dtype=torch.float32).reshape(1, -1)
    V = LyapunovOnState(s)
    V.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_opreg_seed{seed}.pt")))
    V.eval()
    sp = SliceSpec(s, buses); ctrl = LinearDroop(s)
    p2 = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    c4a = LyapunovCondition(s, V, ctrl, mode="4a", x_star=xstar)

    out = dict(experiment="e9_deep_probe", seed=seed, beta=beta, half_widths=half,
               deep_settings=DEEP,
               baseline_settings=dict(method="CROWN", min_width=0.02, budget=15,
                                      note="the E7-protocol settings the E9 headline used"),
               purpose=("separate verifier incompleteness from budget/tightness limits; "
                        "soundness is unchanged, only effort increases"))

    print("== TRACK A, prop2, deep ==", flush=True)
    a_p2 = []
    for sc in e9.SCALE_GRID:
        rec = deep_certify_scaled(p2, sp, xstar, half, sc, e9.EPS_TOL, seed)
        a_p2.append(rec); print(" ", rec, flush=True)
        if not rec["certified"]:
            break
    out["track_a_prop2_deep"] = a_p2
    out["track_a_prop2_deep_max_scale"] = max([r["scale"] for r in a_p2 if r["certified"]] or [0.0])

    print("== TRACK A, 4a, deep ==", flush=True)
    a_4a = []
    for sc in e9.SCALE_GRID:
        rec = deep_certify_scaled(c4a, sp, xstar, half, sc, e9.EPS_TOL, seed)
        a_4a.append(rec); print(" ", rec, flush=True)
        if not rec["certified"]:
            break
    out["track_a_4a_deep"] = a_4a
    out["track_a_4a_deep_max_scale"] = max([r["scale"] for r in a_4a if r["certified"]] or [0.0])

    print("== TRACK B, prop2, deep (zero tolerance) ==", flush=True)
    b_p2 = []
    hole = None
    for f in e9.INNER_FRAC_GRID:
        rec = deep_certify_punctured(p2, sp, xstar, half, 1.0, f, seed)
        b_p2.append(rec); print(" ", rec, flush=True)
        if rec["certified"]:
            hole = f; break
    out["track_b_prop2_deep"] = b_p2
    out["track_b_prop2_deep_min_hole"] = hole

    print("== TRACK B, 4a, deep (zero tolerance) ==", flush=True)
    b_4a = []
    hole4 = None
    for f in e9.INNER_FRAC_GRID:
        rec = deep_certify_punctured(c4a, sp, xstar, half, 1.0, f, seed)
        b_4a.append(rec); print(" ", rec, flush=True)
        if rec["certified"]:
            hole4 = f; break
    out["track_b_4a_deep"] = b_4a
    out["track_b_4a_deep_min_hole"] = hole4

    out["comparison_to_headline"] = dict(
        headline_track_a_prop2_max_scale=base["track_a"]["prop2"]["max_scale"],
        deep_track_a_prop2_max_scale=out["track_a_prop2_deep_max_scale"],
        headline_track_a_4a_max_scale=base["track_a"]["cond_4a"]["max_scale"],
        deep_track_a_4a_max_scale=out["track_a_4a_deep_max_scale"],
        headline_track_b_prop2_min_hole=base["track_b"]["prop2"]["min_inner_frac"],
        deep_track_b_prop2_min_hole=hole,
        headline_track_b_4a_min_hole=base["track_b"]["cond_4a"]["min_inner_frac"],
        deep_track_b_4a_min_hole=hole4)
    p = os.path.join(ROOT, "results", f"e9_deep_seed{seed}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote", os.path.relpath(p, ROOT))
    print(json.dumps(out["comparison_to_headline"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.seed)
