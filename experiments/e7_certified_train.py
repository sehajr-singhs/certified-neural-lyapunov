"""E7 - certified training (CT-BaB) on a projected slice, measured head-to-head
against the CEGIS result on the identical starting network.

This is the certified-training analogue of E4 (CEGIS): same slice geometry, same
fixed LinearDroop controller, same five seeds, same equilibria, and the headline
numbers come out of the exact same audited verifier. The only variable that produced
V is the method:

  E4  : take the as-trained lyap_seed{k}.pt, repair it against the finite
        counterexamples the verifier returns (CEGIS), save lyap_cegis_seed{k}.pt.
  E7  : take the SAME as-trained lyap_seed{k}.pt and REFINE it by differentiating
        through the CROWN bound (certified training), save lyap_certtrain_seed{k}.pt.

Prof. Cui's constraint, enforced: certified training warm-starts from the exact
lyap_seed{k}.pt weights and never spins up a fresh net, so E7 vs E4 is a controlled
comparison on one starting network with method as the only difference. See
src/certified_train.py::_warmstart_V; the warm-start fingerprint is copied into the
result JSON.

Dimension-agnostic by construction. Every certification box is built through
src/slice.py::SliceSpec, so the SAME driver measures the 2-D gen-5 slice
(active_buses=[5]) and the 4-D two-generator slice (active_buses=[5,9]) with no code
change; only the config knob (or --buses) changes. The headline rho and beta are read
out of the IDENTICAL src/verify.py::certify_box the CEGIS result used, at the same
eps, min_width, time budget, and audit, never the coarser training-time BaB. The
per-rho subdomain count and wall-clock are recorded so the branch-and-bound cost, the
thing that eventually walls out as the dimension rises, is visible rather than hidden.

The 2-D gate is enforced by --max-dim (default 2); climbing requires passing it
explicitly, so no dimension runs by accident. Every certified region is cross-checked
against the JacobianOP verifier (an independent gradient path); dReal (the SMT
baseline) is encoded here and run in WSL. Writes results/e7_seed{k}.json with
slice_dim as a field.

Run 2-D:   python experiments/e7_certified_train.py --all
Run 4-D:   python experiments/e7_certified_train.py --all --buses 5,9 --max-dim 4
"""
import os, sys, json, time, argparse
import numpy as np, torch, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from data import load_system
from lyapunov import LyapunovOnState
from controller import LinearDroop
from graphs import LyapunovCondition
from graphs_jacobian import LieJacobianCondition
from verify import certify_box, audit_verified
from certified_train import train
from slice import SliceSpec

INNER = 0.05                              # box offset off the equilibrium, both methods
# Dimension-agnostic lb/ub over a box, reused from the cross-check driver.
from verifier_crosscheck import bound_interval
# dReal (4b) encoding; HAVE_DREAL is False on the Windows host, True in the WSL venv.
from dreal_baseline import build_symbolic, HAVE_DREAL
if HAVE_DREAL:
    from dreal import logical_and, CheckSatisfiability, Config


# rho grid: the CEGIS points (0.5..2.5) plus a finer low end so a smaller certified
# region at higher dimension, and exactly where it walls, is resolved rather than
# rounded to zero.
RHO_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
CFG_PATH = os.path.join(ROOT, "configs", "certified_train.yaml")


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def _box(sp, xstar, rho):
    """Isotropic N-D certification box [x*+INNER, x*+INNER+rho] on every active
    coordinate, pinned elsewhere. certify_box splits the active dims and leaves the
    zero-width pinned dims alone, so this certifies an N-D box with no code change."""
    return sp.box(xstar, INNER, INNER + rho)


def certified_rho_sweep(cond, sp, xstar, seed, rho_grid=RHO_GRID):
    """Largest rho whose N-D box certifies (4b) AND passes the independent PGD audit,
    measured with the IDENTICAL certify_box call E4 used (CROWN, eps=0, min_width=0.03,
    time_budget=30, audit reject < -1e-3). Returns (rho_max, sweep) where sweep records
    per rho the verdict, subdomain count, wall-clock, bound, and reason, so the cost
    growth and the wall are on the record. Monotone: stops at the first rho that fails."""
    rho_max, sweep = 0.0, []
    for rho in rho_grid:
        xL, xU = _box(sp, xstar, rho)
        r = certify_box(cond, xL, xU, eps=0.0, method="CROWN",
                        min_width=0.03, time_budget=30, seed=seed)
        rec = dict(rho=rho, verdict=r["verdict"], certified=bool(r["certified"]),
                   subdomains=r.get("subdomains"), seconds=r.get("seconds"),
                   certified_lower_bound_F=r.get("certified_lower_bound_F"),
                   worst_lower_bound=r.get("worst_lower_bound", r.get("worst_intermediate_lb")),
                   reason=r.get("reason"))
        if r["certified"]:
            audit = audit_verified(cond, xL, xU, eps=0.0, seed=seed + 7)
            rec["audit_min_F"] = round(float(audit), 4)
            if audit >= -1e-3:
                rho_max = rho
            else:
                rec["audit_rejected"] = True
                sweep.append(rec)
                break
        sweep.append(rec)
        if not r["certified"]:
            break
    return rho_max, sweep


def audited_prop2_beta(s, sp, xstar, V, seed):
    """Largest beta certifiable for Prop 2 (Lie <= -beta (V - V*)) on the rho=1.0
    N-D annulus, same audited certify_box bisection E3 rung2 used to get the CEGIS
    beta (up to 3.97). analytic path, the number of record."""
    ctrl = LinearDroop(s)
    beta_lo, beta_hi, beta_max = 0.0, 4.0, 0.0
    xL, xU = _box(sp, xstar, 1.0)
    for _ in range(7):                       # bisection on beta, matching E3
        beta = 0.5 * (beta_lo + beta_hi)
        cond = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
        rr = certify_box(cond, xL, xU, eps=0.0, method="CROWN",
                         min_width=0.04, time_budget=30, seed=seed)
        ok = rr["certified"] and audit_verified(cond, xL, xU, 0.0, seed=seed + 7) >= -1e-3
        if ok:
            beta_max, beta_lo = beta, beta
        else:
            beta_hi = beta
    return round(beta_max, 4)


def max_rho_verifier(cond, sp, xstar, seed, rho_grid=RHO_GRID, eval_cond=None):
    """Largest certifiable rho for one verifier (analytic or JacobianOP), N-D box,
    same certify_box params. eval_cond routes the counterexample search to the
    analytic function when cond is the JacobianOP graph."""
    rho_max = 0.0
    for rho in rho_grid:
        xL, xU = _box(sp, xstar, rho)
        r = certify_box(cond, xL, xU, eps=0.0, method="CROWN", min_width=0.03,
                        time_budget=45, seed=seed, eval_cond=eval_cond)
        if not r["certified"]:
            break
        rho_max = rho
    return rho_max


def soundness_scan_nd(ana, jac, sp, xstar, seed, n_boxes=24):
    """On random N-D boxes across the active region, both verifiers bound the SAME F,
    so a sound lb from one must never exceed a sound ub from the other. Count
    contradictions (must be zero). Generalizes verifier_crosscheck.soundness_scan to
    any slice dimension by drawing an offset and width per active coordinate."""
    g = torch.Generator().manual_seed(seed + 3)
    contradictions, worst, worst_case = 0, 0.0, None
    ad = sp.active_dims
    for _ in range(n_boxes):
        xL = xstar.clone(); xU = xstar.clone()
        offs, wids = [], []
        for d in ad:
            o = -0.4 + 2.2 * float(torch.rand(1, generator=g))
            w = 0.1 + 0.4 * float(torch.rand(1, generator=g))
            xL[0, d] = xstar[0, d] + o; xU[0, d] = xstar[0, d] + o + w
            offs.append(round(o, 3)); wids.append(round(w, 3))
        la, ua = bound_interval(ana, xL, xU)
        lj, uj = bound_interval(jac, xL, xU)
        gap = max(la - uj, lj - ua)          # > 0 means a sound-bound contradiction
        if gap > 1e-3:
            contradictions += 1
            if gap > worst:
                worst = gap
                worst_case = dict(offsets=offs, widths=wids, lb_ana=round(la, 4),
                                  ub_ana=round(ua, 4), lb_jac=round(lj, 4), ub_jac=round(uj, 4))
    return dict(n_boxes=n_boxes, contradictions=contradictions,
                worst_gap=round(max(worst, 0.0), 5), worst_case=worst_case)


def dreal_crosscheck(s, sp, xstar, V, rho, seed, delta=1e-3, budget=600):
    """Encode the SAME (4b) property over the certified N-D region for the
    certified-trained V and hand its negation to dReal. build_symbolic loops over the
    free indices, so it is already dimension-agnostic. On the Windows host HAVE_DREAL
    is False and this records dreal_unavailable; the WSL venv runs it for real."""
    rho_enc = rho if rho and rho > 0 else 1.0
    free = list(sp.active_dims)
    out = dict(condition="4b", solver="dReal", delta=delta,
               region=f"slice buses {sp.active_buses} box [x*+{INNER}, x*+{INNER}+{rho_enc}]^{sp.slice_dim}",
               free_idx=free)
    xs = xstar.numpy().ravel()
    lo = [xs[i] + INNER for i in free]
    hi = [xs[i] + INNER + rho_enc for i in free]
    if not HAVE_DREAL:
        out["result"] = "dreal_unavailable"
        out["note"] = ("dReal has no Windows wheel; run in the WSL venv "
                       "(LD_LIBRARY_PATH=~/drealpkg/runlibs). The encoding is built from the "
                       "analytic V/grad in src/graphs.py, so it certifies the identical function "
                       "CROWN does. No number fabricated.")
        return out
    cons, lie = build_symbolic(s, V, xstar, free, lo, hi)
    cfg = Config(); cfg.precision = delta
    formula = logical_and(*cons, lie >= 0.0)          # negation of (4b) over the region
    t0 = time.time()
    res = CheckSatisfiability(formula, delta)
    dt = time.time() - t0
    out["seconds"] = round(dt, 2)
    if res is None:
        out["result"] = "certified"; out["note"] = "delta-unsat: no state with Lie>=0 in region"
    else:
        out["result"] = "counterexample"; out["note"] = "delta-sat"; out["model"] = str(res)
    if dt >= budget:
        out["result"] = "timeout"
    return out


def cegis_reference(seed, slice_dim):
    """Pull the committed CEGIS numbers for a side-by-side. CEGIS was only run at 2-D
    (the gen-5 slice), so above 2-D there is no CEGIS number, which is itself the point:
    this is territory CEGIS never reached."""
    ref = {}
    if slice_dim > 2:
        ref["note"] = "CEGIS was only run at 2-D (gen-5 slice); no CEGIS baseline exists above 2-D"
        return ref
    e4 = os.path.join(ROOT, "results", f"e4_seed{seed}.json")
    e3 = os.path.join(ROOT, "results", f"e3_seed{seed}.json")
    if os.path.exists(e4):
        with open(e4) as f:
            ref["cegis_final_certified_rho"] = json.load(f).get("final_certified_rho")
    if os.path.exists(e3):
        with open(e3) as f:
            ref["cegis_prop2_beta_max"] = json.load(f).get("rung2", {}).get("cegis_prop2_beta_max")
    return ref


def _tag(slice_dim):
    return "" if slice_dim == 2 else f"_{slice_dim}d"

def _ckpt_path(slice_dim, seed):
    return os.path.join(ROOT, "results", f"lyap_certtrain{_tag(slice_dim)}_seed{seed}.pt")

def _info_path(slice_dim, seed):
    return os.path.join(ROOT, "results", f"_e7{_tag(slice_dim)}_traininfo_seed{seed}.json")

def _out_path(slice_dim, seed):
    return os.path.join(ROOT, "results", f"e7{_tag(slice_dim)}_seed{seed}.json")


def train_stage(s, seed, cfg, active_buses, steps):
    """Train V, save the checkpoint and a sidecar with the training info the measure
    stage needs. This runs as its OWN process so its memory (the batched BoundedModules
    over the training grid, the optimizer, the PGD graphs) is fully reclaimed before
    measurement. At 4-D, training + measurement in one process exhausts memory and the
    C++ layer hard-crashes; separating the stages is the fix."""
    slice_dim = 2 * len(active_buses)
    xstar_np = np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy"))
    warm = os.path.join(ROOT, "results", f"lyap_seed{seed}.pt")
    sl = cfg["slice"]; tr = cfg["train"]; bab = cfg["bab"]
    V, hist = train(
        s, xstar_np, active_buses=active_buses, seed=seed,
        warmstart=warm, require_warmstart=True,        # never a fresh net
        inner=float(sl["inner_offset"]), rho_target=float(sl["rho_target"]),
        init_max_side=float(bab["init_max_side"]), max_cells=int(bab["max_cells"]),
        split_every=int(bab["split_every"]), steps=steps, lr=float(tr["lr"]),
        eps=float(tr["eps"]), margin_4a=float(tr["margin_4a"]),
        w_4a=float(tr["w_4a"]), w_pgd=float(tr["w_pgd"]), method=tr["method"], verbose=True)
    torch.save(V.state_dict(), _ckpt_path(slice_dim, seed))
    last = hist["history"][-1] if hist["history"] else {}
    info = dict(seed=seed, slice_dim=slice_dim, active_buses=active_buses,
                active_dims=hist["active_dims"], warmstart=hist["warmstart"],
                train_seconds=hist["train_seconds"], train_steps=hist["steps"],
                init_cells=hist["init_cells"], final_cells=hist["final_cells"],
                frac_4b_verified_traincells=last.get("frac_4b_verified"),
                min_lb_4b_traincells=last.get("min_lb_4b"))
    with open(_info_path(slice_dim, seed), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[train] seed {seed} slice_dim {slice_dim}: saved {os.path.basename(_ckpt_path(slice_dim, seed))}, "
          f"train_seconds {hist['train_seconds']}, warmstart {hist['warmstart']['warmstart_loaded']}", flush=True)


def measure_stage(s, seed, active_buses):
    """Load the trained checkpoint (no training in this process) and run every
    measurement: headline rho, Prop-2 beta, JacobianOP cross-check. Writes the result
    JSON. Fresh process, so no training memory is carried in."""
    slice_dim = 2 * len(active_buses)
    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                         dtype=torch.float32).reshape(1, -1)
    with open(_info_path(slice_dim, seed)) as f:
        info = json.load(f)
    V = LyapunovOnState(s); V.load_state_dict(torch.load(_ckpt_path(slice_dim, seed))); V.eval()
    sp = SliceSpec(s, active_buses); ctrl = LinearDroop(s)
    ana = LyapunovCondition(s, V, ctrl, mode="4b", x_star=xstar)

    t0 = time.time()
    rho_max, sweep = certified_rho_sweep(ana, sp, xstar, seed)
    rho_seconds = round(time.time() - t0, 1)
    max_subdomains = max([r["subdomains"] for r in sweep if r.get("subdomains")] or [0])
    wall = next((r for r in sweep if not r["certified"] or r.get("audit_rejected")), None)

    t0 = time.time()
    beta_max = audited_prop2_beta(s, sp, xstar, V, seed)
    beta_seconds = round(time.time() - t0, 1)

    jac = LieJacobianCondition(s, V, ctrl, mode="4b", x_star=xstar)
    ra = max_rho_verifier(ana, sp, xstar, seed)
    rj = max_rho_verifier(jac, sp, xstar, seed, eval_cond=ana)
    scan = soundness_scan_nd(ana, jac, sp, xstar, seed)
    dis = []
    if scan["contradictions"] > 0:
        dis.append("soundness scan found bound contradictions")
    if rj > ra:
        dis.append("JacobianOP certified a larger rho than the analytic path (looser must be smaller)")
    jac_crosscheck = dict(rho_4b=dict(analytic=ra, jacobian=rj),
                          soundness_scan=scan, agreement=(len(dis) == 0), disagreements=dis)

    dreal = dreal_crosscheck(s, sp, xstar, V, rho_max, seed)

    train_diag = dict(init_cells=info["init_cells"], final_cells=info["final_cells"],
                      frac_4b_verified_traincells=info.get("frac_4b_verified_traincells"),
                      min_lb_4b_traincells=info.get("min_lb_4b_traincells"),
                      note="training-time BaB is coarser than the verifier; diagnostic only")
    out = dict(
        experiment="e7_certified_train", seed=seed, method_name="CT-BaB (Shi et al. 2411.18235)",
        slice_dim=slice_dim, active_buses=active_buses, active_dims=info["active_dims"],
        inner_offset=INNER,
        region=f"slice buses {active_buses} box [x*+INNER, x*+INNER+rho]^{slice_dim}",
        warmstart=info["warmstart"],
        certified_rho=rho_max, certified_rho_sweep=sweep, certified_rho_seconds=rho_seconds,
        bab_max_subdomains=max_subdomains, bab_wall=wall,
        prop2_beta_max=beta_max, prop2_beta_seconds=beta_seconds,
        headline_verifier="src/verify.py::certify_box, CROWN, eps=0, min_width=0.03/0.04, "
                          "audited by PGD; identical to E4/E3",
        jacobian_crosscheck=jac_crosscheck, dreal_crosscheck=dreal,
        train_seconds=info["train_seconds"], train_steps=info["train_steps"],
        train_diagnostics=train_diag,
        cegis_reference=cegis_reference(seed, slice_dim),
        checkpoint=os.path.relpath(_ckpt_path(slice_dim, seed), ROOT))
    with open(_out_path(slice_dim, seed), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== E7 seed {seed} (slice_dim={slice_dim}, buses={active_buses}) ===")
    print(json.dumps({k: out[k] for k in ["certified_rho", "prop2_beta_max", "bab_max_subdomains",
          "train_seconds", "cegis_reference"]}, indent=2))
    print("jacobian rho analytic/jac:", ra, "/", rj, "| agreement:", jac_crosscheck["agreement"],
          "| soundness contradictions:", scan["contradictions"], "| dreal:", dreal["result"])
    if wall:
        print("bab wall at rho", wall["rho"], "->", wall["verdict"],
              "reason", wall.get("reason"), "subdomains", wall.get("subdomains"))
    return out


def run(seed, cfg, steps_override=None, buses_override=None, max_dim=2, stage="full"):
    active_buses = list(buses_override) if buses_override else list(cfg["slice"]["active_buses"])
    slice_dim = 2 * len(active_buses)
    if slice_dim > max_dim:
        raise SystemExit(f"E7 gate: active_buses={active_buses} is slice_dim={slice_dim}, above "
                         f"--max-dim {max_dim}. Climbing requires raising --max-dim explicitly so "
                         f"no dimension runs by accident.")
    s = load_system()
    steps = steps_override if steps_override is not None else int(cfg["train"]["steps"])
    # At 4-D and above, training + measurement in one process exhausts memory and the
    # C++ layer hard-crashes, so run the two as separate processes (stage=train then
    # stage=measure). At 2-D "full" is fine and reproduces the committed result.
    if stage in ("full", "train"):
        train_stage(s, seed, cfg, active_buses, steps)
    if stage in ("full", "measure"):
        measure_stage(s, seed, active_buses)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="run seeds from the config's seeds list")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--buses", type=str, default=None,
                    help="comma-separated 1-indexed generator buses, overrides the config "
                         "(e.g. --buses 5,9 for the 4-D two-generator slice)")
    ap.add_argument("--max-dim", type=int, default=2, dest="max_dim",
                    help="gate: refuse slice_dim above this (default 2). Raise it to climb.")
    ap.add_argument("--stage", choices=["full", "train", "measure"], default="full",
                    help="full does both in one process (fine at 2-D); at 4-D+ run train then "
                         "measure as separate processes so training memory is reclaimed first.")
    a = ap.parse_args()
    cfg = load_cfg()
    buses = [int(x) for x in a.buses.split(",")] if a.buses else None
    seeds = cfg.get("seeds", [0, 1, 2, 3, 4]) if a.all else [a.seed]
    for k in seeds:
        run(k, cfg, steps_override=a.steps, buses_override=buses, max_dim=a.max_dim, stage=a.stage)
