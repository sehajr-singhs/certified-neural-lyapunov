"""E10 - positive-definite-by-construction V on the operating neighbourhood.

E9 established that on a region containing the operating point the binding constraint
is (4a), not decrease: the verifier returned GENUINE counterexamples (V < V* by up to
9.2e-4 at states as far out as +/- (0.06 rad, 0.08 Hz)), and during training the (4a)
and Prop-2 objectives were in active tension on every seed. E10 removes (4a) from the
fight by construction rather than by tuning:

    V(x) = || g(z) - g(z*) ||^2 + c || z - z* ||^2,     z = x R

so V(x*) = 0 exactly and V - V* >= c || z - z* ||^2 > 0 whenever z != z*. See
src/lyapunov.py::LyapunovPDOnState for why the g(z*) and z* subtractions are both
required here (our equilibrium is not at the origin of the reduced coordinates).

Two measured consequences, both established by probe before this file was written:
  - (4a) certifies at eps = 0 over the FULL operating box INCLUDING x*, in 1 subdomain,
    because V is a sum of squares so CROWN's relaxation of it is structurally >= 0. The
    obstruction that forced E9's zero-tolerance certificates to cut a hole for (4a) is
    gone.
  - c barely affects the Prop-2 bound (CROWN lb moves 324 -> 340 over a 20x range of c),
    because the inherited g contributes the dominant term. So c is chosen for margin
    quality: c = 0.5 guarantees V >= 8.8e-4 at the location of E9's worst observed (4a)
    violation (9.2e-4), i.e. the structural margin covers the failures it replaces.

What this experiment therefore actually tests. (4a) is settled by construction. The open
question is whether PROP 2 can be certified on the operating neighbourhood once (4a) is
no longer fighting it, and in particular whether the seed-2-style genuine Prop-2 violation
survives. That is the headline question, and it is answered per seed, not on average.

Protocol fixes carried over from E9's gaps, deliberately:
  - The verifier runs at settings chosen BY MEASUREMENT on this network (see the METHOD
    block below), with real budgets, from the start. E9's five-seed table used a 15 s
    budget and reported Track A zeros that a tighter, equally sound verifier later
    overturned completely. No headline here rests on a short-budget protocol, and the
    method is re-measured per problem rather than assumed to carry over.
  - beta is MEASURED by audited bisection and reported as a number. E9 left a stale 0.0
    standing in as though it were a result; it was not.
  - dReal runs on more than one seed, so the soundness claim covers the seeds the
    headline rests on.

Run: KMP_DUPLICATE_LIB_OK=TRUE python experiments/e10_pd_operating.py --seed 0 --stage full
"""
import os, sys, json, time, argparse
import numpy as np, torch, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from data import load_system
from lyapunov import LyapunovPDOnState
from controller import LinearDroop
from graphs import LyapunovCondition
from graphs_jacobian import LieJacobianCondition
from verify import certify_box, audit_verified
from certified_train import train
from slice import SliceSpec
from verifier_crosscheck import bound_interval

CFG_PATH = os.path.join(ROOT, "configs", "pd_operating.yaml")

# Verifier settings, used for EVERY number in this experiment, and CHOSEN BY
# MEASUREMENT on this network rather than carried over from E9. Measured on the trained
# seed-0 V, Prop 2 at eps=1e-3:
#
#   method / min_width      scale 0.5              scale 1.0 (full box)
#   CROWN / 0.005           verified, 128 sub, 38s  verified, 174 sub, 55s
#   CROWN / 0.01            unknown,  123 sub, 265s unknown,  174 sub, 83s
#   CROWN-Optimized / 0.005 (scale 0.25) unknown, 6 sub, 234s, then a native abort
#
# So on THIS graph plain CROWN with a fine min_width both certifies more and costs less,
# because branch-and-bound depth beats per-bound tightness once V carries the extra
# product nodes of the sum-of-squares form. That is the OPPOSITE of the E9 finding,
# where CROWN-Optimized was what overturned a false negative, so the method is recorded
# as a measured choice per problem and not as a fixed ladder. Both methods are sound;
# nothing here trades soundness for speed. min_width 0.01 is worse than 0.005 because
# boxes hit the width floor and fall into the expensive counterexample search instead
# of splitting further.
METHOD = "CROWN"
MIN_WIDTH = 0.005
BUDGET = 300.0
EPS_TOL = 1e-3
SCALE_GRID = [0.25, 0.5, 0.75, 1.0]
# Extended DOWNWARD from [0.05, ...]. E10 seed 0 reported a minimum hole of exactly
# 0.05, which was the smallest value in the old grid, so that number was a floor of the
# search and not a measurement. Smaller fractions are strictly harder (the tiles sit
# closer to the equilibrium, where the Prop-2 residual goes to 0), so if 0.01 or 0.02
# certifies, the region is correspondingly larger; if they fail, the 0.05 result becomes
# a measured minimum rather than an artifact.
INNER_FRAC_GRID = [0.01, 0.02, 0.05, 0.10, 0.20]


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def half_widths(cfg, active_buses):
    a = float(cfg["operating"]["angle_std_rad"])
    w = float(cfg["operating"]["freq_std_hz"])
    out = []
    for _ in active_buses:
        out += [a, w]
    return out


def _ckpt(seed):
    return os.path.join(ROOT, "results", f"lyap_pd_seed{seed}.pt")

def _info(seed):
    return os.path.join(ROOT, "results", f"_e10_traininfo_seed{seed}.json")

def _out(seed):
    return os.path.join(ROOT, "results", f"e10_seed{seed}.json")

def _resume(seed):
    return os.path.join(ROOT, "results", f"_e10_resume_seed{seed}.pt")


def build_V(s, xstar, c, seed=None, load=True):
    V = LyapunovPDOnState(s, xstar, c=c)
    if load:
        V.load_state_dict(torch.load(_ckpt(seed)))
    V.eval()
    return V


# ------------------------------------------------------------------ certification
def certify_scaled(cond, sp, xstar, half, scale, eps, seed, eval_cond=None, budget=BUDGET):
    hs = [scale * h for h in half]
    xL, xU = sp.box(xstar, [-h for h in hs], hs)
    t0 = time.time()
    r = certify_box(cond, xL, xU, eps=eps, method=METHOD, min_width=MIN_WIDTH,
                    time_budget=budget, seed=seed, eval_cond=eval_cond)
    rec = dict(scale=scale, eps=eps, verdict=r["verdict"], certified=bool(r["certified"]),
               subdomains=r.get("subdomains"), seconds=round(time.time() - t0, 1),
               certified_lower_bound_F=r.get("certified_lower_bound_F"),
               worst_lower_bound=r.get("worst_lower_bound", r.get("worst_intermediate_lb")),
               reason=r.get("reason"), F_at_ce=r.get("F_at_ce"))
    if r["certified"]:
        a = float(audit_verified(eval_cond if eval_cond is not None else cond,
                                 xL, xU, eps=eps, seed=seed + 7))
        rec["audit_min_F"] = round(a, 7)
        if a < -(eps + 1e-3):
            rec["certified"] = False; rec["audit_rejected"] = True
    return rec


def max_scale(cond, sp, xstar, half, eps, seed, eval_cond=None, grid=SCALE_GRID):
    best, sweep = 0.0, []
    for sc in grid:
        rec = certify_scaled(cond, sp, xstar, half, sc, eps, seed, eval_cond=eval_cond)
        sweep.append(rec)
        if not rec["certified"]:
            break
        best = sc
    return best, sweep


def certify_punctured(cond, sp, xstar, half, scale, frac, seed, budget=120.0):
    """eps = 0 over the centered box minus the hole at x*, tiled exactly."""
    hs = [scale * h for h in half]
    boxes = sp.punctured(xstar, hs, frac)
    subs, secs, margin, worst = 0, 0.0, float("inf"), float("inf")
    for i, (xL, xU) in enumerate(boxes):
        t0 = time.time()
        r = certify_box(cond, xL, xU, eps=0.0, method=METHOD, min_width=MIN_WIDTH,
                        time_budget=budget, seed=seed + i)
        subs += r.get("subdomains", 0) or 0; secs += time.time() - t0
        if not r["certified"]:
            return dict(scale=scale, inner_frac=frac, certified=False, failed_tile=i,
                        n_tiles=len(boxes), verdict=r["verdict"], reason=r.get("reason"),
                        worst_lower_bound=r.get("worst_lower_bound",
                                                r.get("worst_intermediate_lb")),
                        F_at_ce=r.get("F_at_ce"), subdomains=subs, seconds=round(secs, 1))
        margin = min(margin, r.get("certified_lower_bound_F", 0.0))
        a = float(audit_verified(cond, xL, xU, eps=0.0, seed=seed + 7 + i))
        worst = min(worst, a)
        if a < -1e-3:
            return dict(scale=scale, inner_frac=frac, certified=False, audit_rejected=True,
                        failed_tile=i, audit_min_F=round(a, 7), n_tiles=len(boxes),
                        subdomains=subs, seconds=round(secs, 1))
    return dict(scale=scale, inner_frac=frac, certified=True, n_tiles=len(boxes),
                certified_margin=round(float(margin), 7), audit_min_F=round(float(worst), 7),
                subdomains=subs, seconds=round(secs, 1),
                removed_half_widths=[round(frac * scale * h, 5) for h in half])


def min_hole(cond, sp, xstar, half, seed, grid=INNER_FRAC_GRID):
    """Smallest hole certifying at eps = 0. Tries NO HOLE first: for a V that is
    positive definite by construction the (4a) bound is structurally >= 0, so the full
    box including x* can certify with no puncture at all, which E9 could never do."""
    full = certify_scaled(cond, sp, xstar, half, 1.0, 0.0, seed)
    if full["certified"]:
        return 0.0, [dict(inner_frac=0.0, note="FULL box, no hole, eps=0", **full)]
    sweep = [dict(inner_frac=0.0, note="FULL box, no hole, eps=0", **full)]
    for f in grid:
        rec = certify_punctured(cond, sp, xstar, half, 1.0, f, seed)
        sweep.append(rec)
        if rec["certified"]:
            return f, sweep
    return None, sweep


def measured_beta(s, sp, xstar, V, half, seed, lo=0.0, hi=4.0, iters=6, budget=300.0):
    """Largest Prop-2 rate certifiable on the FULL operating box at tolerance EPS_TOL,
    by audited bisection.

    The number this returns is a LOWER BOUND on the certifiable rate, and the reason it
    stopped where it did is recorded, because those are different claims:

      limited_by "violation" : the verifier found a genuine counterexample at the next
                               rate up, so the rate really is bounded there
      limited_by "unknown"   : the verifier ran out of budget without deciding, so the
                               bound is the VERIFIER's limit, not the system's, and the
                               true rate may be higher
      limited_by "grid_top"  : hi itself certified, so the rate is at least hi and the
                               search never found a ceiling

    This distinction is not cosmetic. Measured on seed 0, an identical rerun of the same
    checkpoint returned 3.9375 once and 1.9375 another time, purely because the first
    bisection step timed out under machine load in the second run. Reporting either number
    as "the certified rate" would be reporting a scheduling artifact. The budget here is
    therefore generous, and any result whose limiting verdict is "unknown" must be quoted
    as ">= x, verifier-limited" rather than as a measured ceiling."""
    ctrl = LinearDroop(s)

    def can(b):
        cond = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=b)
        return certify_scaled(cond, sp, xstar, half, 1.0, EPS_TOL, seed, budget=budget)

    trail = []
    top = can(hi)
    trail.append(dict(beta=round(hi, 5), certified=top["certified"], verdict=top["verdict"],
                      seconds=top["seconds"]))
    if top["certified"]:
        return round(hi, 5), trail, "grid_top"

    best, limiting = 0.0, top["verdict"]
    for _ in range(iters):
        b = 0.5 * (lo + hi)
        rec = can(b)
        trail.append(dict(beta=round(b, 5), certified=rec["certified"], verdict=rec["verdict"],
                          seconds=rec["seconds"]))
        if rec["certified"]:
            best, lo = b, b
        else:
            hi, limiting = b, rec["verdict"]
    return round(best, 5), trail, limiting


def dense_diagnostic(s, sp, xstar, V, half, beta, m=41):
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
    return dict(method="DENSE EVALUATION, not verification", points=int(X.shape[0]), beta=beta,
                frac_lie_ge_0=float((lie >= 0).mean()), max_lie=float(lie.max()),
                frac_prop2_violated=float((f2 < 0).mean()), min_prop2_F=float(f2.min()),
                frac_4a_violated=float((va < 0).mean()), min_4a=float(va.min()))


def jac_crosscheck(s, sp, xstar, V, half, beta, seed, n_boxes=24):
    ctrl = LinearDroop(s)
    ana = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    jac = LieJacobianCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    sa, _ = max_scale(ana, sp, xstar, half, EPS_TOL, seed, grid=[0.5, 1.0])
    sj, _ = max_scale(jac, sp, xstar, half, EPS_TOL, seed, eval_cond=ana, grid=[0.5, 1.0])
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
                worst, wcase = gap, dict(offsets=offs, widths=wids, lb_ana=round(la, 5),
                                         ub_ana=round(ua, 5), lb_jac=round(lj, 5),
                                         ub_jac=round(uj, 5))
    dis = []
    if contra > 0:
        dis.append("soundness scan found bound contradictions")
    if sj > sa:
        dis.append("JacobianOP certified more than the analytic path")
    return dict(condition="prop2", beta=beta, max_scale=dict(analytic=sa, jacobian=sj),
                soundness_scan=dict(n_boxes=n_boxes, contradictions=contra,
                                    worst_gap=round(max(worst, 0.0), 6), worst_case=wcase),
                agreement=(len(dis) == 0), disagreements=dis)


# ----------------------------------------------------------------------- stages
def train_stage(s, seed, cfg, active_buses):
    xstar_np = np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy"))
    warm = os.path.join(ROOT, "results", f"lyap_seed{seed}.pt")
    half = half_widths(cfg, active_buses)
    tr, bab = cfg["train"], cfg["bab"]
    V, hist = train(
        s, xstar_np, active_buses=active_buses, seed=seed,
        warmstart=warm, require_warmstart=True,
        box="centered", half_widths=half,
        cond_mode="prop2", beta_train=float(cfg["condition"]["beta_train"]),
        puncture_frac=tr.get("puncture_frac"),
        v_kind="pd", pd_c=float(cfg["condition"]["pd_c"]),
        init_max_side=float(bab["init_max_side"]), max_cells=int(bab["max_cells"]),
        split_every=int(bab["split_every"]), steps=int(tr["steps"]), lr=float(tr["lr"]),
        eps=float(tr["eps"]), margin_4a=float(tr["margin_4a"]),
        w_4a=float(tr["w_4a"]), w_pgd=float(tr["w_pgd"]), method=tr["method"], verbose=True,
        # Optional convergence-based stopping. Absent from configs/pd_operating.yaml, so
        # plateau_window stays None there and the 2-D run reproduces its fixed 250 steps
        # bit-for-bit. Set in configs/pd_operating_4d.yaml, where a fixed 2-D step count
        # was measured to cut training off mid-descent.
        check_every=int(tr.get("check_every", 25)),
        plateau_window=(int(tr["plateau_window"]) if tr.get("plateau_window") else None),
        plateau_tol=float(tr.get("plateau_tol", 0.005)),
        min_steps=(int(tr["min_steps"]) if tr.get("min_steps") else None),
        # Refuse to train with training-time BaB silently disabled. See the guard in
        # certified_train.train; this is what the first 4-D attempt needed and lacked.
        require_splitting=bool(bab.get("require_splitting", False)),
        # Checkpoint/resume. Absent from configs/pd_operating.yaml, so checkpoint_every
        # stays None there and 2-D reproduces bit-for-bit (train() only touches
        # resume_path when checkpoint_every is also set).
        resume_path=_resume(seed),
        checkpoint_every=(int(tr["checkpoint_every"]) if tr.get("checkpoint_every") else None))
    torch.save(V.state_dict(), _ckpt(seed))
    info = dict(seed=seed, active_buses=active_buses, half_widths=half,
                v_kind=hist["v_kind"], pd_c=hist["pd_c"], beta_train=hist["beta_train"],
                puncture_frac=hist["puncture_frac"], warmstart=hist["warmstart"],
                train_seconds=hist["train_seconds"], train_steps=hist["steps"],
                train_steps_max=hist.get("steps_max"), stop_reason=hist.get("stop_reason"),
                max_cells=hist.get("max_cells"), splitting_active=hist.get("splitting_active"),
                convergence=hist.get("convergence"),
                init_cells=hist["init_cells"], final_cells=hist["final_cells"],
                history=hist["history"])
    with open(_info(seed), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[train] seed {seed}: saved {os.path.basename(_ckpt(seed))}, "
          f"{hist['train_seconds']}s, warmstart {hist['warmstart']['warmstart_loaded']}", flush=True)


def measure_stage(s, seed, cfg, active_buses, resume_path=None):
    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")),
                         dtype=torch.float32).reshape(1, -1)
    with open(_info(seed)) as f:
        info = json.load(f)
    half = info["half_widths"]; beta = float(info["beta_train"]); c = float(info["pd_c"])
    V = build_V(s, xstar, c, seed)
    sp = SliceSpec(s, active_buses); ctrl = LinearDroop(s)
    p2 = LyapunovCondition(s, V, ctrl, mode="prop2", x_star=xstar, beta=beta)
    c4a = LyapunovCondition(s, V, ctrl, mode="4a", x_star=xstar)

    # Block-level checkpointing. Off unless resume_path is given, so 2-D E10 is
    # unaffected. Measure has no single trainable loop to checkpoint mid-call the way
    # train() does; instead each of the independent, expensive sub-computations below
    # (Track A x2, Track B x2, beta bisection, Jacobian crosscheck) is memoized to disk
    # as it completes, so a kill that lands between blocks loses at most one block, not
    # the whole measure stage. This exists because this host has killed the 4-D measure
    # stage repeatedly and unpredictably -- see NOTES.md E11 -- and unlike training,
    # measure has no natural per-step checkpoint granularity to hook into.
    mstate = {}
    if resume_path and os.path.exists(resume_path):
        with open(resume_path) as f:
            mstate = json.load(f)
        print(f"[measure resume] loaded {len(mstate)} completed block(s) from {resume_path}: "
              f"{sorted(mstate)}", flush=True)

    def checkpoint(key, compute_fn):
        if key in mstate:
            return mstate[key]
        result = compute_fn()
        mstate[key] = result
        if resume_path:
            tmp = resume_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(mstate, f)
            os.replace(tmp, resume_path)
        return result

    # structural guarantee, checked rather than asserted
    with torch.no_grad():
        v_at_star = float(V(xstar))
    g = torch.Generator().manual_seed(seed + 11)
    Xs = sp.sample(xstar, sp.box(xstar, [-h for h in half], half), 20000, generator=g)
    with torch.no_grad():
        Vs = V(Xs).squeeze(-1)
        zeta = (Xs @ V.R) - V.z_star
        quad = c * (zeta * zeta).sum(-1)
    pd_check = dict(V_at_xstar=v_at_star, min_V_over_box=float(Vs.min()),
                    min_V_minus_quadratic=float((Vs - quad).min()),
                    frac_V_negative=float((Vs < 0).float().mean()),
                    guaranteed_margin_at_e9_violation=c * 1.769e-3,
                    note=("V(x*) must be exactly 0 and V - c||zeta||^2 must be >= 0 everywhere; "
                          "this is the structural (4a) guarantee, checked numerically"))

    t0 = time.time()
    sA_p2, sweep_p2 = checkpoint("trackA_p2", lambda: list(max_scale(p2, sp, xstar, half, EPS_TOL, seed)))
    sA_4a, sweep_4a = checkpoint("trackA_4a", lambda: list(max_scale(c4a, sp, xstar, half, EPS_TOL, seed)))
    ta = round(time.time() - t0, 1)

    t0 = time.time()
    hole_p2, hole_p2_sweep = checkpoint("trackB_p2", lambda: list(min_hole(p2, sp, xstar, half, seed)))
    hole_4a, hole_4a_sweep = checkpoint("trackB_4a", lambda: list(min_hole(c4a, sp, xstar, half, seed)))
    tb = round(time.time() - t0, 1)

    beta_max, beta_trail, beta_limited_by = checkpoint(
        "beta", lambda: list(measured_beta(s, sp, xstar, V, half, seed)))
    jac = checkpoint("jacobian", lambda: jac_crosscheck(s, sp, xstar, V, half, beta, seed))
    dense = checkpoint("dense", lambda: dense_diagnostic(s, sp, xstar, V, half, beta))

    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)          # finished normally; no interruption to resume from

    holes = [h for h in (hole_p2, hole_4a) if h is not None]
    joint_hole = max(holes) if len(holes) == 2 else None
    n = s["n"]
    ranges = {}
    for j, b in enumerate(active_buses):
        di, oi = b - 1, b - 1 + n
        hd, hw = half[2 * j], half[2 * j + 1]
        ranges[f"gen{b}"] = dict(
            delta=dict(unit="rad", equilibrium=float(xstar[0, di]),
                       operating_min=float(xstar[0, di] - hd),
                       operating_max=float(xstar[0, di] + hd),
                       excluded_hole_half_width=(joint_hole * hd) if joint_hole is not None else None),
            omega=dict(unit="Hz", equilibrium=float(xstar[0, oi]),
                       operating_min=float(xstar[0, oi] - hw),
                       operating_max=float(xstar[0, oi] + hw),
                       excluded_hole_half_width=(joint_hole * hw) if joint_hole is not None else None))

    out = dict(
        experiment="e10_pd_operating", seed=seed, slice_dim=2 * len(active_buses),
        active_buses=active_buses,
        V_form="V = ||g(z) - g(z*)||^2 + c ||z - z*||^2, positive definite by construction",
        pd_c=c, pd_structural_check=pd_check,
        target_region=dict(form="centered box x* +/- half_widths (contains the equilibrium)",
                           half_widths=half, angle_unit="rad", freq_unit="Hz"),
        condition=dict(certified="prop2: Lie <= -beta (V - V*)", beta_train=beta,
                       cond_4a="structural, not trained: V - V* >= c||z - z*||^2"),
        verifier_settings=dict(method=METHOD, min_width=MIN_WIDTH, budget=BUDGET,
                               eps_tolerance=EPS_TOL,
                               note="used for EVERY number here, not only as a later re-check",
                               selection_evidence=(
                                   "chosen by measurement on the trained seed-0 V: CROWN/0.005 "
                                   "verified the full box in 174 subdomains / 55 s, CROWN/0.01 "
                                   "returned unknown, and CROWN-Optimized/0.005 returned unknown "
                                   "on a quarter-size box after 234 s and then aborted natively. "
                                   "Both methods are sound; depth beats tightness on this graph.")),
        track_a=dict(label="TOLERANCE: certifies F >= -eps, NOT F >= 0", eps=EPS_TOL,
                     prop2=dict(max_scale=sA_p2, sweep=sweep_p2),
                     cond_4a=dict(max_scale=sA_4a, sweep=sweep_4a), seconds=ta),
        track_b=dict(label="ZERO TOLERANCE: certifies F >= 0 exactly; inner_frac 0.0 means "
                           "the FULL box including the equilibrium",
                     prop2=dict(min_inner_frac=hole_p2, sweep=hole_p2_sweep),
                     cond_4a=dict(min_inner_frac=hole_4a, sweep=hole_4a_sweep),
                     joint_inner_frac=joint_hole, seconds=tb),
        certified_contains_operating_point=(joint_hole == 0.0),
        prop2_beta_max=beta_max, prop2_beta_bisection=beta_trail,
        prop2_beta_limited_by=beta_limited_by,
        prop2_beta_is_lower_bound=(beta_limited_by != "violation"),
        prop2_beta_note=(
            "Measured by audited bisection on the full operating box at eps=%g. This is a "
            "LOWER BOUND on the certifiable rate. limited_by='violation' means the rate is "
            "genuinely bounded there; 'unknown' means the verifier ran out of budget and the "
            "true rate may be higher, so quote it as '>= x, verifier-limited'; 'grid_top' "
            "means the top of the search range certified and no ceiling was found. An "
            "identical rerun of seed 0 gave 3.9375 and then 1.9375 purely because one "
            "bisection step timed out under load, which is why the limiting verdict is "
            "recorded alongside the number." % EPS_TOL),
        certified_ranges=ranges,
        jacobian_crosscheck=jac,
        dense_diagnostic=dense,
        warmstart=info["warmstart"], train_seconds=info["train_seconds"],
        train_steps=info["train_steps"],
        train_diagnostics=dict(init_cells=info["init_cells"], final_cells=info["final_cells"],
                               max_cells=info.get("max_cells"),
                               # splitting_active is the check that the training-time BaB
                               # actually ran. It is False exactly when max_cells <= the
                               # initial grid, the confound that invalidated the first 4-D
                               # attempt while every other number still looked plausible.
                               splitting_active=info.get("splitting_active"),
                               cells_grew=(info["final_cells"] > info["init_cells"]),
                               steps_max=info.get("train_steps_max"),
                               stop_reason=info.get("stop_reason"),
                               convergence=info.get("convergence"),
                               history=info["history"],
                               note="training-time BaB is coarser than the verifier; diagnostic only"),
        checkpoint=os.path.relpath(_ckpt(seed), ROOT))
    with open(_out(seed), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== E10 seed {seed} ===")
    print(f"PD check: V(x*)={v_at_star:g}  min V={pd_check['min_V_over_box']:g}  "
          f"min(V-c|z|^2)={pd_check['min_V_minus_quadratic']:g}  frac V<0={pd_check['frac_V_negative']:g}")
    print(f"TRACK A (eps={EPS_TOL}): prop2 max scale {sA_p2}, 4a max scale {sA_4a}")
    print(f"TRACK B (eps=0):  prop2 hole {hole_p2}, 4a hole {hole_4a}, joint {joint_hole}")
    print(f"CONTAINS OPERATING POINT AT ZERO TOLERANCE: {out['certified_contains_operating_point']}")
    print(f"beta_max {beta_max} (limited_by {beta_limited_by}) | jac agree {jac['agreement']} "
          f"contradictions {jac['soundness_scan']['contradictions']}")
    print(f"dense: prop2 violated {dense['frac_prop2_violated']:.4f} (min F {dense['min_prop2_F']:.5f}), "
          f"4a violated {dense['frac_4a_violated']:.4f}", flush=True)
    return out


def run(seed, cfg, stage="full"):
    active_buses = list(cfg["slice"]["active_buses"])
    s = load_system()
    if stage in ("full", "train"):
        train_stage(s, seed, cfg, active_buses)
    if stage in ("full", "measure"):
        measure_stage(s, seed, cfg, active_buses)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stage", choices=["full", "train", "measure"], default="full")
    a = ap.parse_args()
    cfg = load_cfg()
    seeds = cfg.get("seeds", [0, 1, 2, 3, 4]) if a.all else [a.seed]
    for k in seeds:
        run(k, cfg, stage=a.stage)
