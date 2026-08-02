"""E10 dReal leg, run in WSL. Third verifier on the positive-definite-by-construction V.

Runs on MORE THAN ONE SEED by default, because E9's soundness claim rested on seed 0
alone while the headline rested on all five, and the opposite-failure finding there
showed single-seed evidence is not enough for this system.

Two properties are checked, and they need different regions for a reason that is not
cosmetic:

  Prop 2 over the PUNCTURED region. The residual Lie + beta(V - V*) is exactly 0 at x*,
     so over any region containing the equilibrium the negation is SATISFIED at x*
     itself and dReal returns delta-sat with the equilibrium as its model. That is the
     structural equality, not a counterexample, so the hole is required for the query
     to mean anything. Mirrors what CROWN Track B certifies.

  (4a) over the FULL box, no hole. With V a sum of squares, V - V* >= c||z - z*||^2, so
     the negation V < 0 is unsatisfiable everywhere including at x*, where V is exactly
     0 and the strict inequality fails. No puncture needed. This is the property E9
     could not certify without cutting a hole, so having dReal confirm it on the full
     box is the point of running it here.

Run:
  wsl -d Ubuntu -- bash -lc 'LD_LIBRARY_PATH=$HOME/drealpkg/runlibs \
      ~/dv311/bin/python3 /mnt/c/Users/sehaj/cnl-work/experiments/e10_dreal_wsl.py --seeds 0,1,2'
"""
import os, sys, json, time, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import numpy as np, torch
from data import load_system
from lyapunov import LyapunovPDOnState
from slice import SliceSpec
from dreal_baseline import build_symbolic_pd, HAVE_DREAL

if not HAVE_DREAL:
    raise SystemExit("dReal not importable. Run in the WSL dv311 venv with "
                     "LD_LIBRARY_PATH=$HOME/drealpkg/runlibs.")
from dreal import logical_and, CheckSatisfiability, Config


def check(s, V, xstar, sp, boxes, free, make_formula, delta, label):
    cfg = Config(); cfg.precision = delta
    t0 = time.time(); tiles = []
    for i, (xL, xU) in enumerate(boxes):
        lo = [float(xL[0, d]) for d in free]
        hi = [float(xU[0, d]) for d in free]
        cons, lie, Vex = build_symbolic_pd(s, V, xstar, free, lo, hi)
        res = CheckSatisfiability(make_formula(cons, lie, Vex), delta)
        tiles.append(dict(tile=i, result=("delta-sat" if res is not None else "delta-unsat")))
        print(f"  [{label}] tile {i+1}/{len(boxes)}: {tiles[-1]['result']}", flush=True)
        if res is not None:
            return dict(result="counterexample", note="delta-sat", failed_tile=i,
                        model=str(res), n_tiles=len(boxes), per_tile=tiles,
                        seconds=round(time.time() - t0, 2))
    return dict(result="certified", note="delta-unsat on every tile", n_tiles=len(boxes),
                tiles_unsat=len(boxes), per_tile=tiles, seconds=round(time.time() - t0, 2))


def main(seeds, delta):
    s = load_system()
    out_all = {}
    for seed in seeds:
        p = os.path.join(ROOT, "results", f"e10_seed{seed}.json")
        if not os.path.exists(p):
            print(f"seed {seed}: no e10 result yet, skipping", flush=True)
            continue
        with open(p) as f:
            e10 = json.load(f)
        buses = e10["active_buses"]
        half = e10["target_region"]["half_widths"]
        beta = float(e10["condition"]["beta_train"])
        c = float(e10["pd_c"])
        frac = e10["track_b"]["prop2"]["min_inner_frac"]
        xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                             dtype=torch.float32).reshape(1, -1)
        V = LyapunovPDOnState(s, xstar, c=c)
        V.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_pd_seed{seed}.pt")))
        V.eval()
        sp = SliceSpec(s, buses)
        free = list(sp.active_dims)

        rec = dict(seed=seed, delta=delta, beta=beta, pd_c=c, half_widths=half,
                   checkpoint=f"results/lyap_pd_seed{seed}.pt",
                   host="WSL2 Ubuntu, dv311 venv")

        # (4a) on the FULL box, no hole: negation is V < 0
        full = [sp.box(xstar, [-h for h in half], half)]
        rec["cond_4a_full_box"] = check(
            s, V, xstar, sp, full, free,
            lambda cons, lie, Vex: logical_and(*cons, Vex < 0.0), delta, f"s{seed} 4a")

        # Prop 2 on the punctured region, mirroring CROWN Track B
        if frac is None:
            rec["prop2"] = dict(result="skipped",
                                note="CROWN Track B never certified Prop 2 at eps=0 on this "
                                     "seed, so there is no region for dReal to confirm")
        else:
            # frac == 0.0 would mean CROWN certified Prop 2 on the full box with no
            # hole. dReal cannot confirm that form, because the negation is satisfied
            # at x* itself by the structural equality, so we check the smallest
            # punctured region instead and say so rather than reporting a false miss.
            f = frac if frac > 0 else 0.05
            rec["prop2_inner_frac"] = f
            rec["prop2_region_note"] = (
                "full box (inner_frac 0) checked on the smallest hole 0.05 instead: over a "
                "region containing x* the Prop-2 negation is satisfied at x* by the "
                "structural equality, so a delta-sat there would not be a counterexample"
                if frac == 0.0 else "mirrors the CROWN Track B region for this seed")
            rec["prop2"] = check(
                s, V, xstar, sp, sp.punctured(xstar, half, f), free,
                lambda cons, lie, Vex: logical_and(*cons, (lie + beta * Vex) >= 0.0),
                delta, f"s{seed} prop2")
        out_all[str(seed)] = rec
        print(json.dumps({k: (v.get("result") if isinstance(v, dict) else v)
                          for k, v in rec.items() if k in ("cond_4a_full_box", "prop2")},
                         indent=2), flush=True)

    p = os.path.join(ROOT, "results", "e10_dreal.json")
    with open(p, "w") as f:
        json.dump(out_all, f, indent=2)
    print("wrote results/e10_dreal.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--delta", type=float, default=1e-3)
    a = ap.parse_args()
    main([int(x) for x in a.seeds.split(",")], a.delta)
