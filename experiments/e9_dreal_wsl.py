"""E9 dReal leg, run in WSL where the dReal runtime exists.

The Windows host has no dReal wheel (NOTES.md), and the WSL venv has dReal but not
auto_LiRPA, so the SMT cross-check cannot live inside e9_operating_region.py's
measure stage. This script is the WSL half: it imports only data/lyapunov/slice and
the dReal encoding, never auto_LiRPA, and writes its own result JSON that the E9
result references. The encoding is built from the analytic V and grad V in
src/graphs.py via dreal_baseline.build_symbolic, so dReal and CROWN certify the
identical function.

It checks Proposition 2 over the PUNCTURED region, matching what E9 Track B
certifies with CROWN. The puncture is not optional. Over a region containing x* the
negation of Prop 2, `Lie + beta (V - V*) >= 0`, is SATISFIED at x* itself, since
both terms are exactly 0 there. dReal would return delta-sat with the equilibrium as
its model, which is the structural equality and not a counterexample to anything.
Removing a small box around x* is what makes the query meaningful. Every tile must
come back delta-unsat for the region to be certified.

Run:
  wsl -d Ubuntu -- bash -lc 'LD_LIBRARY_PATH=$HOME/drealpkg/runlibs \
      ~/dv311/bin/python3 /mnt/c/Users/sehaj/cnl-work/experiments/e9_dreal_wsl.py --seed 0'
"""
import os, sys, json, time, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import numpy as np, torch
from data import load_system
from lyapunov import LyapunovOnState
from slice import SliceSpec
from dreal_baseline import build_symbolic, HAVE_DREAL

if not HAVE_DREAL:
    raise SystemExit("dReal not importable here. This script is the WSL half; run it "
                     "with LD_LIBRARY_PATH=$HOME/drealpkg/runlibs on the dv311 venv.")
from dreal import logical_and, CheckSatisfiability, Config


def main(seed, delta, scale, inner_frac_override):
    s = load_system()
    e9p = os.path.join(ROOT, "results", f"e9_seed{seed}.json")
    with open(e9p) as f:
        e9 = json.load(f)
    buses = e9["active_buses"]
    half = e9["target_region"]["half_widths"]
    beta = float(e9["condition"]["beta_train"])
    frac = inner_frac_override if inner_frac_override else e9["track_b"]["prop2"]["min_inner_frac"]
    if not frac:
        # Track B never certified at zero tolerance, so there is no hole size to
        # mirror. Fall back to the smallest hole that was tried, and say so.
        frac = e9["track_b"]["prop2"]["sweep"][0]["inner_frac"]
        fallback = True
    else:
        fallback = False

    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                         dtype=torch.float32).reshape(1, -1)
    V = LyapunovOnState(s)
    V.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_opreg_seed{seed}.pt")))
    V.eval()
    sp = SliceSpec(s, buses)

    hs = [scale * h for h in half]
    boxes = sp.punctured(xstar, hs, frac)
    free = list(sp.active_dims)
    cfg = Config(); cfg.precision = delta

    out = dict(experiment="e9_dreal_wsl", seed=seed, condition="prop2", solver="dReal",
               delta=delta, beta=beta, scale=scale, inner_frac=frac,
               inner_frac_is_fallback=fallback, n_tiles=len(boxes), free_idx=free,
               region=(f"centered box x* +/- {scale}*{half}, minus the inner box at "
                       f"inner_frac={frac}, tiled exactly into {len(boxes)} boxes"),
               checkpoint=f"results/lyap_opreg_seed{seed}.pt",
               host="WSL2 Ubuntu, dv311 venv, LD_LIBRARY_PATH=~/drealpkg/runlibs")
    t0 = time.time(); per_tile = []
    for i, (xL, xU) in enumerate(boxes):
        lo = [float(xL[0, d]) for d in free]
        hi = [float(xU[0, d]) for d in free]
        cons, lie, dV = build_symbolic(s, V, xstar, free, lo, hi, with_V=True)
        formula = logical_and(*cons, (lie + beta * dV) >= 0.0)   # negation of Prop 2
        ti = time.time()
        res = CheckSatisfiability(formula, delta)
        per_tile.append(dict(tile=i, seconds=round(time.time() - ti, 3),
                             result=("delta-sat" if res is not None else "delta-unsat")))
        print(f"tile {i+1}/{len(boxes)}: {per_tile[-1]['result']} in {per_tile[-1]['seconds']}s",
              flush=True)
        if res is not None:
            out.update(result="counterexample", note="delta-sat", failed_tile=i,
                       model=str(res), per_tile=per_tile,
                       seconds=round(time.time() - t0, 2))
            break
    else:
        out.update(result="certified", note="delta-unsat on every tile",
                   tiles_unsat=len(boxes), per_tile=per_tile,
                   seconds=round(time.time() - t0, 2))
    p = os.path.join(ROOT, "results", f"e9_dreal_seed{seed}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("result", "n_tiles", "inner_frac", "seconds")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--inner-frac", type=float, default=None, dest="inner_frac")
    a = ap.parse_args()
    main(a.seed, a.delta, a.scale, a.inner_frac)
