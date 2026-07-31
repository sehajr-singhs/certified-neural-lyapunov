"""E9 - retrain V so the certified region covers the OPERATING neighbourhood.

E8 established where the E7 certified region sits: an offset box reaching 0.05 to
2.55 Hz in frequency and 26 to 170 degrees in angle, not containing the equilibrium,
with the Lyapunov conditions genuinely violated on about half the operating
envelope. The region is in the wrong place. This experiment tries to move it.

Three changes from E7, each of which is load-bearing and each of which is reported
separately so a partial success cannot be read as a whole one:

  1. TARGET BOX. E7 optimizes over [x* + 0.05, x* + 0.05 + 2.5], which excludes x*.
     Here the box is CENTERED on x*: x* +/- (0.3 rad, 0.4 Hz) per active generator.
     Those two numbers are the per-generator standard deviations of the disturbance
     experiments/e6_algorithm2.py simulates (`ang=0.3, freq=0.4`, applied as
     `ang * randn`), so the target is the 1-sigma disturbance box. It is a scale
     taken from the repo, not a grid operating standard, and is labelled that way.

  2. CONDITION. E7 certifies strict decrease (4b), F = -Lie. That is FALSE on any
     region containing x*, because Lie(x*) = 0 exactly (probe: F(x*) = -3.5e-07).
     Here the condition is Proposition 2, F = -(Lie + beta (V - V*)), which holds
     with equality at x* and so is admissible there. Both the training loss and the
     verifier use the Prop-2 form; there is no place where one uses (4b) and the
     other Prop-2.

  3. POSITIVE DEFINITENESS. (4a), V - V* >= 0, is in the objective and is verified
     over the same region, because a certified region containing x* is worthless if
     V is not positive definite at x*, which E2 found it was not on the as-trained
     net (34% of directions in a 0.02 ball had V < V*).

THE TOLERANCE POINT, which governs how every number below must be read. Both
certified conditions hold with EQUALITY at x*: Lie(x*) = 0 and V(x*) - V* = 0. So
over any box containing x* the true infimum of F is exactly 0, and every SOUND
lower bound on that infimum is therefore <= 0. F >= 0 can NEVER be certified at zero
tolerance on a region containing the equilibrium. That is a property of the problem,
not a limitation of CROWN, and no amount of branch-and-bound removes it. So the
region is measured two ways and both are reported:

  TRACK A, tolerance:  certify F >= -eps over the full centered box, and report the
                       smallest eps that certifies. Sound, but it is a statement
                       about F >= -eps, NOT about F >= 0.
  TRACK B, zero tolerance: certify F >= 0 exactly, over the centered box with a
                       small box around x* removed (SliceSpec.punctured, an exact
                       tiling). Report the smallest removed box that certifies.
                       This is a genuine eps=0 certificate, and the size of the hole
                       says how close to the operating point it reaches.

Neither track is allowed to stand in for the other in the reporting.

Verifier cross-check is maintained at the E7 standard: the analytic CROWN path, the
independent JacobianOP gradient path, a soundness scan for bound contradictions
between them, and the dReal SMT encoding (Prop-2 form, run in WSL).

Run:  KMP_DUPLICATE_LIB_OK=TRUE python experiments/e9_operating_region.py --all
      (--stage train | measure | full, as E7; 2-D runs fine as one process)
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
from verifier_crosscheck import bound_interval
from dreal_baseline import build_symbolic, HAVE_DREAL
if HAVE_DREAL:
    from dreal import logical_and, CheckSatisfiability, Config

CFG_PATH = os.path.join(ROOT, "configs", "operating_region.yaml")

# Certification tolerance for TRACK A. 1e-3 is the delta the dReal baseline already
# runs at everywhere in this repo, so the two solvers are compared at one tolerance.
EPS_TOL = 1e-3
# Scales of the operating box to sweep. 1.0 is the full 1-sigma disturbance box.
SCALE_GRID = [0.1, 0.25, 0.5, 0.75, 1.0]
# Removed-hole fractions for TRACK B, smallest first: the smallest that certifies wins.
INNER_FRAC_GRID = [0.05, 0.10, 0.20, 0.40]


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def half_widths(cfg, active_buses):
    """Per active coordinate half widths, in slice order (delta_b, omega_b, ...)."""
    a = float(cfg["operating"]["angle_std_rad"])
    w = float(cfg["operating"]["freq_std_hz"])
    out = []
    for _ in active_buses:
        out += [a, w]
    return out


def _tag(slice_dim):
    return "" if slice_dim == 2 else f"_{slice_dim}d"

def _ckpt(slice_dim, seed):
    return os.path.join(ROOT, "results", f"lyap_opreg{_tag(slice_dim)}_seed{seed}.pt")

def _info(slice_dim, seed):
    return os.path.join(ROOT, "results", f"_e9{_tag(slice_dim)}_traininfo_seed{seed}.json")

def _out(slice_dim, seed):
    return os.path.join(ROOT, "results", f"e9{_tag(slice_dim)}_seed{seed}.json")


# ------------------------------------------------------- TRACK A: full box, tolerance
def certify_scaled(cond, sp, xstar, half, scale, eps, seed, min_width=0.02, budget=15,
                   eval_cond=None):
    """Certify F >= -eps over the centered box x* +/- scale*half. Returns the raw
    verifier record plus the PGD audit. The audit rejects the certificate if it finds
    F below -eps by more than a float-noise margin, exactly as E7 audits.

    eval_cond supplies the true function VALUE for the counterexample search and the
    audit, and must be passed whenever `cond` is the JacobianOP graph: that graph is a
    symbolic placeholder whose eager forward returns zeros and has no backward, so
    running gradient search on it raises. Bounds come from `cond`, values from
    `eval_cond`. This is the same split E7 makes via certify_box(eval_cond=...)."""
    hs = [scale * h for h in half]
    xL, xU = sp.box(xstar, [-h for h in hs], hs)
    r = certify_box(cond, xL, xU, eps=eps, method="CROWN", min_width=min_width,
                    time_budget=budget, seed=seed, eval_cond=eval_cond)
    rec = dict(scale=scale, eps=eps, verdict=r["verdict"], certified=bool(r["certified"]),
               subdomains=r.get("subdomains"), seconds=r.get("seconds"),
               certified_lower_bound_F=r.get("certified_lower_bound_F"),
               worst_lower_bound=r.get("worst_lower_bound", r.get("worst_intermediate_lb")),
               reason=r.get("reason"))
    if r["certified"]:
        a = float(audit_verified(eval_cond if eval_cond is not None else cond,
                                 xL, xU, eps=eps, seed=seed + 7))
        rec["audit_min_F"] = round(a, 5)
        if a < -(eps + 1e-3):
            rec["certified"] = False
            rec["audit_rejected"] = True
    return rec


def max_scale(cond, sp, xstar, half, eps, seed, grid=SCALE_GRID, eval_cond=None):
    """Largest scale of the operating box certifiable at tolerance eps. Monotone:
    stops at the first scale that fails, and records where and why it failed."""
    best, sweep = 0.0, []
    for s in grid:
        rec = certify_scaled(cond, sp, xstar, half, s, eps, seed, eval_cond=eval_cond)
        sweep.append(rec)
        if not rec["certified"]:
            break
        best = s
    return best, sweep


def min_eps(cond, sp, xstar, half, scale, seed, lo=0.0, hi=1.0, iters=6):
    """Smallest tolerance eps that certifies the full centered box at this scale.
    Bisection. Reports None if even the loosest tolerance tried (hi) fails, which
    means the failure is NOT a tolerance issue and must not be reported as one."""
    top = certify_scaled(cond, sp, xstar, half, scale, hi, seed)
    if not top["certified"]:
        return None, top
    best, best_rec = hi, top
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rec = certify_scaled(cond, sp, xstar, half, scale, mid, seed)
        if rec["certified"]:
            best, best_rec, hi = mid, rec, mid
        else:
            lo = mid
    return round(best, 6), best_rec


# --------------------------------------------- TRACK B: punctured region, zero tolerance
def certify_punctured(cond, sp, xstar, half, scale, inner_frac, seed,
                      min_width=0.02, budget=15):
    """Certify F >= 0 EXACTLY (eps=0) over the centered box minus the small centered
    box of half width inner_frac*scale*half. The region is tiled exactly by
    SliceSpec.punctured, and EVERY tile must certify; one unresolved tile fails the
    whole region. Each certified tile is independently PGD-audited."""
    hs = [scale * h for h in half]
    boxes = sp.punctured(xstar, hs, inner_frac)
    subs, worst_lb, seconds = 0, float("inf"), 0.0
    margin = float("inf")
    for i, (xL, xU) in enumerate(boxes):
        r = certify_box(cond, xL, xU, eps=0.0, method="CROWN", min_width=min_width,
                        time_budget=budget, seed=seed + i)
        subs += r.get("subdomains", 0) or 0
        seconds += r.get("seconds", 0.0) or 0.0
        if not r["certified"]:
            return dict(scale=scale, inner_frac=inner_frac, eps=0.0, certified=False,
                        failed_tile=i, n_tiles=len(boxes), verdict=r["verdict"],
                        reason=r.get("reason"),
                        worst_lower_bound=r.get("worst_lower_bound",
                                                r.get("worst_intermediate_lb")),
                        counterexample=r.get("counterexample"), F_at_ce=r.get("F_at_ce"),
                        subdomains=subs, seconds=round(seconds, 1))
        margin = min(margin, r.get("certified_lower_bound_F", 0.0))
        a = float(audit_verified(cond, xL, xU, eps=0.0, seed=seed + 7 + i))
        worst_lb = min(worst_lb, a)
        if a < -1e-3:
            return dict(scale=scale, inner_frac=inner_frac, eps=0.0, certified=False,
                        audit_rejected=True, failed_tile=i, n_tiles=len(boxes),
                        audit_min_F=round(a, 5), subdomains=subs, seconds=round(seconds, 1))
    return dict(scale=scale, inner_frac=inner_frac, eps=0.0, certified=True,
                n_tiles=len(boxes), certified_margin=round(float(margin), 5),
                audit_min_F=round(float(worst_lb), 5),
                subdomains=subs, seconds=round(seconds, 1),
                removed_half_widths=[round(inner_frac * scale * h, 5) for h in half])


def min_hole(cond, sp, xstar, half, scale, seed, grid=INNER_FRAC_GRID):
    """Smallest removed hole for which the punctured region certifies at eps=0.
    Smallest first, so the first success is the answer and the sweep records the
    failures below it."""
    sweep = []
    for f in grid:
        rec = certify_punctured(cond, sp, xstar, half, scale, f, seed)
        sweep.append(rec)
        if rec["certified"]:
            return f, sweep
    return None, sweep


# ------------------------------------------------------------------ beta and diagnostics
def max_beta(s, sp, xstar, V, half, scale, seed, lo=0.0, hi=4.0, iters=7):
    """Largest Prop-2 rate certifiable on the centered box at tolerance EPS_TOL,
    same audited bisection shape E3/E7 used for beta."""
    ctrl = LinearDroop(s)
    best = 0.0
    for _ in range(iters):
        b = 0.5 * (lo + hi)
        cond = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=b)
        rec = certify_scaled(cond, sp, xstar, half, scale, EPS_TOL, seed)
        if rec["certified"]:
            best, lo = b, b
        else:
            hi = b
    return round(best, 4)


def dense_diagnostic(s, sp, xstar, V, half, beta, m=41):
    """Dense evaluation over the operating box. Not verification, and labelled so
    everywhere it is reported. Directly comparable to the E8 diagnostic."""
    ctrl = LinearDroop(s)
    c4b = LyapunovCondition(s, V, ctrl, mode="4b", x_star=xstar)
    cp2 = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    c4a = LyapunovCondition(s, V, ctrl, mode="4a", x_star=xstar)
    axes = [np.linspace(xstar[0, d].item() - half[k], xstar[0, d].item() + half[k], m)
            for k, d in enumerate(sp.active_dims)]
    mesh = np.meshgrid(*axes, indexing="ij")
    X = xstar.repeat(mesh[0].size, 1).clone()
    for j, d in enumerate(sp.active_dims):
        X[:, d] = torch.tensor(mesh[j].reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        lie = c4b.lie(X).squeeze(-1).numpy()
        f2 = cp2(X).squeeze(-1).numpy()
        va = c4a(X).squeeze(-1).numpy()
    return dict(method="DENSE EVALUATION, not verification", points=int(X.shape[0]),
                grid_per_axis=m, beta=beta,
                frac_lie_ge_0=float((lie >= 0).mean()), max_lie=float(lie.max()),
                frac_prop2_violated=float((f2 < 0).mean()), min_prop2_F=float(f2.min()),
                frac_4a_violated=float((va < 0).mean()), min_4a=float(va.min()))


def jac_crosscheck(s, sp, xstar, V, half, beta, seed, n_boxes=24):
    """The E7 cross-check, on the Prop-2 condition and the centered geometry: the
    analytic CROWN path against the independent JacobianOP gradient path, plus a
    soundness scan for bound contradictions. A sound lb from one path may never
    exceed a sound ub from the other."""
    ctrl = LinearDroop(s)
    ana = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    jac = LieJacobianCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    sa, _ = max_scale(ana, sp, xstar, half, EPS_TOL, seed)
    # counterexample search and audit must run on the analytic function: the
    # JacobianOP eager forward is a zero placeholder with no backward
    sj, _ = max_scale(jac, sp, xstar, half, EPS_TOL, seed, eval_cond=ana)
    g = torch.Generator().manual_seed(seed + 3)
    contra, worst, wcase = 0, 0.0, None
    for _ in range(n_boxes):
        xL = xstar.clone(); xU = xstar.clone()
        offs, wids = [], []
        for k, d in enumerate(sp.active_dims):
            o = -half[k] + 2 * half[k] * float(torch.rand(1, generator=g))
            w = 0.05 * half[k] + 0.35 * half[k] * float(torch.rand(1, generator=g))
            xL[0, d] = xstar[0, d] + o; xU[0, d] = xstar[0, d] + o + w
            offs.append(round(o, 4)); wids.append(round(w, 4))
        la, ua = bound_interval(ana, xL, xU)
        lj, uj = bound_interval(jac, xL, xU)
        gap = max(la - uj, lj - ua)
        if gap > 1e-3:
            contra += 1
            if gap > worst:
                worst, wcase = gap, dict(offsets=offs, widths=wids, lb_ana=round(la, 4),
                                         ub_ana=round(ua, 4), lb_jac=round(lj, 4),
                                         ub_jac=round(uj, 4))
    dis = []
    if contra > 0:
        dis.append("soundness scan found bound contradictions")
    if sj > sa:
        dis.append("JacobianOP certified a larger scale than the analytic path "
                   "(the looser bound must certify no more)")
    return dict(condition="prop2", beta=beta,
                max_scale=dict(analytic=sa, jacobian=sj),
                soundness_scan=dict(n_boxes=n_boxes, contradictions=contra,
                                    worst_gap=round(max(worst, 0.0), 5), worst_case=wcase),
                agreement=(len(dis) == 0), disagreements=dis)


def dreal_crosscheck(s, sp, xstar, V, half, beta, scale, inner_frac, delta=1e-3):
    """The SMT leg, on the Prop-2 condition over the PUNCTURED region, matching what
    TRACK B certifies with CROWN. The puncture is not optional here: over a region
    containing x* the negation `Lie + beta (V - V*) >= 0` is SATISFIED at x* itself
    (both terms are 0), so dReal would return delta-sat with the equilibrium as its
    model, which is the structural equality, not a counterexample to anything. Every
    tile must come back delta-unsat."""
    out = dict(condition="prop2", solver="dReal", delta=delta, beta=beta,
               region=(f"centered box x* +/- {scale}*half, minus the inner box at "
                       f"inner_frac={inner_frac}, tiled exactly"),
               free_idx=list(sp.active_dims))
    if not HAVE_DREAL:
        out["result"] = "dreal_unavailable"
        out["note"] = ("dReal has no Windows wheel; run in the WSL venv "
                       "(LD_LIBRARY_PATH=~/drealpkg/runlibs). The encoding is built from the "
                       "analytic V/grad in src/graphs.py, so it certifies the identical "
                       "function CROWN does. No number fabricated.")
        return out
    hs = [scale * h for h in half]
    boxes = sp.punctured(xstar, hs, inner_frac)
    free = list(sp.active_dims)
    cfg = Config(); cfg.precision = delta
    t0 = time.time(); n_unsat = 0
    for i, (xL, xU) in enumerate(boxes):
        lo = [float(xL[0, d]) for d in free]
        hi = [float(xU[0, d]) for d in free]
        cons, lie, dV = build_symbolic(s, V, xstar, free, lo, hi, with_V=True)
        formula = logical_and(*cons, (lie + beta * dV) >= 0.0)   # negation of Prop 2
        res = CheckSatisfiability(formula, delta)
        if res is not None:
            out.update(result="counterexample", note="delta-sat", failed_tile=i,
                       n_tiles=len(boxes), model=str(res),
                       seconds=round(time.time() - t0, 2))
            return out
        n_unsat += 1
    out.update(result="certified", note="delta-unsat on every tile", n_tiles=len(boxes),
               tiles_unsat=n_unsat, seconds=round(time.time() - t0, 2))
    return out


# ------------------------------------------------------------------------- stages
def train_stage(s, seed, cfg, active_buses):
    slice_dim = 2 * len(active_buses)
    xstar_np = np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy"))
    warm = os.path.join(ROOT, "results", f"lyap_seed{seed}.pt")
    half = half_widths(cfg, active_buses)
    tr, bab = cfg["train"], cfg["bab"]
    V, hist = train(
        s, xstar_np, active_buses=active_buses, seed=seed,
        warmstart=warm, require_warmstart=True,
        box="centered", half_widths=half,
        cond_mode="prop2", beta_train=float(cfg["condition"]["beta_train"]),
        puncture_frac=cfg["train"].get("puncture_frac"),
        init_max_side=float(bab["init_max_side"]), max_cells=int(bab["max_cells"]),
        split_every=int(bab["split_every"]), steps=int(tr["steps"]), lr=float(tr["lr"]),
        eps=float(tr["eps"]), margin_4a=float(tr["margin_4a"]),
        w_4a=float(tr["w_4a"]), w_pgd=float(tr["w_pgd"]), method=tr["method"], verbose=True)
    torch.save(V.state_dict(), _ckpt(slice_dim, seed))
    last = hist["history"][-1] if hist["history"] else {}
    info = dict(seed=seed, slice_dim=slice_dim, active_buses=active_buses,
                active_dims=hist["active_dims"], half_widths=half,
                box=hist["box"], cond_mode=hist["cond_mode"], beta_train=hist["beta_train"],
                puncture_frac=hist["puncture_frac"],
                warmstart=hist["warmstart"], train_seconds=hist["train_seconds"],
                train_steps=hist["steps"], init_cells=hist["init_cells"],
                final_cells=hist["final_cells"], history=hist["history"],
                frac_verified_traincells=last.get("frac_4b_verified"),
                min_lb_traincells=last.get("min_lb_4b"))
    with open(_info(slice_dim, seed), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[train] seed {seed}: saved {os.path.basename(_ckpt(slice_dim, seed))}, "
          f"{hist['train_seconds']}s, warmstart {hist['warmstart']['warmstart_loaded']}", flush=True)


def measure_stage(s, seed, cfg, active_buses):
    slice_dim = 2 * len(active_buses)
    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                         dtype=torch.float32).reshape(1, -1)
    with open(_info(slice_dim, seed)) as f:
        info = json.load(f)
    half = info["half_widths"]
    beta = float(info["beta_train"])
    V = LyapunovOnState(s); V.load_state_dict(torch.load(_ckpt(slice_dim, seed))); V.eval()
    sp = SliceSpec(s, active_buses); ctrl = LinearDroop(s)
    p2 = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    c4a = LyapunovCondition(s, V, ctrl, mode="4a", x_star=xstar)

    t0 = time.time()
    s_p2, sweep_p2 = max_scale(p2, sp, xstar, half, EPS_TOL, seed)
    s_4a, sweep_4a = max_scale(c4a, sp, xstar, half, EPS_TOL, seed)
    eps_p2, eps_p2_rec = min_eps(p2, sp, xstar, half, 1.0, seed)
    eps_4a, eps_4a_rec = min_eps(c4a, sp, xstar, half, 1.0, seed)
    track_a_s = round(time.time() - t0, 1)

    t0 = time.time()
    hole_p2, hole_p2_sweep = min_hole(p2, sp, xstar, half, 1.0, seed)
    hole_4a, hole_4a_sweep = min_hole(c4a, sp, xstar, half, 1.0, seed)
    track_b_s = round(time.time() - t0, 1)

    s_joint = min(s_p2, s_4a)
    beta_max = max_beta(s, sp, xstar, V, half, s_joint if s_joint > 0 else SCALE_GRID[0], seed)
    jac = jac_crosscheck(s, sp, xstar, V, half, beta, seed)
    dre = dreal_crosscheck(s, sp, xstar, V, half, beta, 1.0,
                           hole_p2 if hole_p2 else INNER_FRAC_GRID[0])

    dense_now = dense_diagnostic(s, sp, xstar, V, half, beta)
    V0 = LyapunovOnState(s)
    V0.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_seed{seed}.pt")))
    V0.eval()
    dense_before = dense_diagnostic(s, sp, xstar, V0, half, beta)

    # Exact per-variable certified ranges, the E8 read-out applied to this region.
    # The headline scale is the JOINT one, min(prop2, 4a): a decrease certificate on a
    # region where V is not certified positive definite does not establish stability,
    # so the region that is actually certified is the intersection of the two.
    n = s["n"]
    ranges = {}
    for j, b in enumerate(active_buses):
        di, oi = b - 1, b - 1 + n
        hd, hw = half[2 * j], half[2 * j + 1]
        ranges[f"gen{b}"] = dict(
            delta=dict(unit="rad", equilibrium=float(xstar[0, di]),
                       certified_min=float(xstar[0, di] - s_joint * hd),
                       certified_max=float(xstar[0, di] + s_joint * hd),
                       operating_min=float(xstar[0, di] - hd),
                       operating_max=float(xstar[0, di] + hd)),
            omega=dict(unit="Hz", equilibrium=float(xstar[0, oi]),
                       certified_min=float(xstar[0, oi] - s_joint * hw),
                       certified_max=float(xstar[0, oi] + s_joint * hw),
                       operating_min=float(xstar[0, oi] - hw),
                       operating_max=float(xstar[0, oi] + hw)))

    out = dict(
        experiment="e9_operating_region", seed=seed, slice_dim=slice_dim,
        active_buses=active_buses, active_dims=info["active_dims"],
        target_region=dict(
            form="centered box x* +/- half_widths (contains the equilibrium)",
            half_widths=half, angle_unit="rad", freq_unit="Hz",
            provenance=("per-generator standard deviations of the disturbance in "
                        "experiments/e6_algorithm2.py::disturbances(ang=0.3, freq=0.4), "
                        "applied as ang*randn, so this is the 1-sigma disturbance box. "
                        "A repo scale, not a grid operating standard.")),
        condition=dict(certified="prop2: Lie <= -beta (V - V*)", beta_train=beta,
                       also_certified="4a: V - V* >= 0",
                       why_not_4b=("strict (4b) is FALSE on any region containing x*, "
                                   "since Lie(x*) = 0 exactly")),
        equilibrium_in_target_box=True,
        tolerance_note=("Both conditions hold with EQUALITY at x*, so the true infimum of F "
                        "over any box containing x* is exactly 0 and every sound lower bound "
                        "is <= 0. F >= 0 therefore cannot be certified at zero tolerance on "
                        "such a box, by the structure of the problem and not by any weakness "
                        "of the verifier. Track A reports F >= -eps; Track B removes a small "
                        "box around x* and reports a genuine eps = 0 certificate."),
        track_a=dict(
            label="TOLERANCE: certifies F >= -eps, NOT F >= 0",
            eps=EPS_TOL,
            prop2=dict(max_scale=s_p2, sweep=sweep_p2,
                       certified_half_widths=[round(s_p2 * h, 5) for h in half],
                       min_eps_full_box=eps_p2, min_eps_record=eps_p2_rec),
            cond_4a=dict(max_scale=s_4a, sweep=sweep_4a,
                         certified_half_widths=[round(s_4a * h, 5) for h in half],
                         min_eps_full_box=eps_4a, min_eps_record=eps_4a_rec),
            seconds=track_a_s),
        track_b=dict(
            label="ZERO TOLERANCE: certifies F >= 0 exactly, on the region minus a hole at x*",
            scale=1.0,
            prop2=dict(min_inner_frac=hole_p2, sweep=hole_p2_sweep),
            cond_4a=dict(min_inner_frac=hole_4a, sweep=hole_4a_sweep),
            seconds=track_b_s),
        prop2_beta_max=beta_max,
        certified_scale_joint=s_joint,
        certified_scale_note=("headline scale is min(prop2, 4a): a decrease certificate on a "
                              "region where V is not certified positive definite does not "
                              "establish stability, so the certified region is the intersection"),
        certified_ranges=ranges,
        jacobian_crosscheck=jac, dreal_crosscheck=dre,
        dense_diagnostic=dict(after_retrain=dense_now, before_retrain_as_trained=dense_before,
                              note="dense evaluation only; certifies nothing either way"),
        train_puncture_frac=info.get("puncture_frac"),
        warmstart=info["warmstart"], train_seconds=info["train_seconds"],
        train_steps=info["train_steps"],
        train_diagnostics=dict(init_cells=info["init_cells"], final_cells=info["final_cells"],
                               frac_verified_traincells=info.get("frac_verified_traincells"),
                               min_lb_traincells=info.get("min_lb_traincells"),
                               history=info.get("history"),
                               note="training-time BaB is coarser than the verifier; diagnostic only"),
        headline_verifier=("src/verify.py::certify_box, CROWN + input-space BaB, PGD-audited; "
                           "same driver as E7/E4, only the region and condition changed"),
        checkpoint=os.path.relpath(_ckpt(slice_dim, seed), ROOT))
    with open(_out(slice_dim, seed), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== E9 seed {seed} (slice_dim={slice_dim}) ===")
    print(f"TRACK A (eps={EPS_TOL}): prop2 max scale {s_p2}, 4a max scale {s_4a}, "
          f"min eps on full box prop2={eps_p2} 4a={eps_4a}")
    print(f"TRACK B (eps=0):  prop2 min hole {hole_p2}, 4a min hole {hole_4a}")
    print(f"beta_max {beta_max} | jac agree {jac['agreement']} "
          f"contradictions {jac['soundness_scan']['contradictions']} | dreal {dre['result']}")
    print(f"dense over operating box: prop2 violated {dense_now['frac_prop2_violated']:.3f} "
          f"(was {dense_before['frac_prop2_violated']:.3f}), "
          f"4a violated {dense_now['frac_4a_violated']:.3f} "
          f"(was {dense_before['frac_4a_violated']:.3f})", flush=True)
    return out


def run(seed, cfg, buses_override=None, max_dim=2, stage="full"):
    active_buses = list(buses_override) if buses_override else list(cfg["slice"]["active_buses"])
    slice_dim = 2 * len(active_buses)
    if slice_dim > max_dim:
        raise SystemExit(f"E9 gate: active_buses={active_buses} is slice_dim={slice_dim}, "
                         f"above --max-dim {max_dim}. Raise it explicitly to climb.")
    s = load_system()
    if stage in ("full", "train"):
        train_stage(s, seed, cfg, active_buses)
    if stage in ("full", "measure"):
        measure_stage(s, seed, cfg, active_buses)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--buses", type=str, default=None)
    ap.add_argument("--max-dim", type=int, default=2, dest="max_dim")
    ap.add_argument("--stage", choices=["full", "train", "measure"], default="full")
    a = ap.parse_args()
    cfg = load_cfg()
    buses = [int(x) for x in a.buses.split(",")] if a.buses else None
    seeds = cfg.get("seeds", [0, 1, 2, 3, 4]) if a.all else [a.seed]
    for k in seeds:
        run(k, cfg, buses_override=buses, max_dim=a.max_dim, stage=a.stage)
