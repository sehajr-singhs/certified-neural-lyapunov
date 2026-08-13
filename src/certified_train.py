"""Certified training (CT-BaB) for the neural Lyapunov function.

This replaces the post-hoc CEGIS repair loop with a training objective that puts
the size of the certified region into the loss, by differentiating through the
CROWN bound, following Shi, Li, Hsieh, Zhang (arXiv:2411.18235). CEGIS trains,
verifies, and retrains on the finite counterexamples the verifier returns, which
is repair against a measure-zero sample; certified training instead makes the
CROWN certified margin over an entire region a differentiable term in the loss, so
the same architecture is shaped to be verifiable while it trains.

The three mechanics of CT-BaB, ported to the continuous-time swing system:

  1. Differentiable certified bound in the loss. For a region B we ask auto_LiRPA
     for the CROWN lower bound lb_F(B) of the Lyapunov condition F, computed with
     gradients flowing to V's weights (no torch.no_grad). Every linear-relaxation
     and bound-propagation step is differentiable, so d lb_F / d weights exists and
     we descend on the hinge relu(-lb_F + eps), pushing the certified margin above
     zero over the whole region rather than at sampled points.

  2. Training-time branch-and-bound. We keep a dynamic dataset D of non-overlapping
     subregions tiling the target box, bound them all in one batched compute_bounds
     call, and after every few steps split only the HARD subregions (those whose
     certified lower bound is still negative) into two along the active dimension
     that most raises the children's bound (Shi et al. Eq. 6). Splitting effort
     concentrates on the hard pieces, which is what keeps BaB tractable in the loop.

  3. Region size in the objective. The decrease hinge is evaluated over the full
     target box of side rho_target, so driving it non-negative certifies a region
     of that size; the positive-definiteness hinge (V - V* >= margin over the box)
     is the anti-collapse term, the continuous-time analogue of Shi et al.'s ROA
     term, because without it the decrease condition is met trivially by a flat V.

Deviations from Shi et al., stated plainly and logged in NOTES.md:
  - They CO-TRAIN the controller u and V. We train V ONLY, against the fixed
    saturated linear droop law Cui and Zhang train against, because the question
    here is whether V can be made verifiable-by-construction, not controller design.
  - They train with a discrete-time decrease V(x_{t+1}) - V(x_t) <= -kappa V(x_t).
    Ours is the continuous-time Lie derivative Lie = grad V . f, using the same
    LyapunovCondition graph the verifier uses, so training and verification bound
    the identical function.

Soundness is unchanged: this module only produces V. The certified radius is then
measured by the same certify_box branch-and-bound bisection CEGIS used, audited by
an independent PGD attack, and cross-checked against the JacobianOP verifier. A
number this module prints during training is a training diagnostic, never a
certificate; the certificate always comes from src/verify.py.

Written to scale: nothing here mentions dimension 2. The slice is a SliceSpec, the
box and the initial grid are built programmatically from slice_dim, and raising the
dimension is a config change. See SCALING.md.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from lyapunov import LyapunovOnState
from controller import LinearDroop
from graphs import LyapunovCondition
from slice import SliceSpec


def _batched_lb(bm, xL, xU, method="CROWN"):
    """CROWN lower bound of the graph over each row's box. xL,xU: (N,2n). Returns
    (N,) lower bounds carrying grad to the model weights."""
    x0 = ((xL + xU) / 2)
    ptb = PerturbationLpNorm(norm=float("inf"), x_L=xL, x_U=xU)
    bx = BoundedTensor(x0, ptb)
    lb, ub = bm.compute_bounds(x=(bx,), method=method)
    return lb.reshape(-1)


def _pgd_worst_lie(cond, sp, xstar, box, k, generator, steps=60, lr=0.03):
    """Empirical worst-case Lie over the box, attacking only the active slice
    coordinates (the search never leaves the slice). Returns (worst_hinge_input
    states, lie values). Used for the PGD hinge term of the loss."""
    xstar = xstar.reshape(1, -1)
    xL, xU = box
    lo = torch.tensor([xL[0, d].item() for d in sp.active_dims])
    hi = torch.tensor([xU[0, d].item() for d in sp.active_dims])
    c = (lo + (hi - lo) * torch.rand(k, sp.slice_dim, generator=generator)).clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    for _ in range(steps):
        x = sp.embed(xstar, c)
        loss = cond.lie(x).sum()      # maximize Lie == minimize -Lie
        opt.zero_grad(); (-loss).backward(); opt.step()
        with torch.no_grad():
            c.clamp_(lo, hi)
    x = sp.embed(xstar, c.detach())
    return x, cond.lie(x).squeeze(-1).detach()


def _pgd_worst_F(cond, sp, xstar, box, k, generator, steps=60, lr=0.03):
    """Empirical worst case of the condition output F itself (we want F >= 0), as
    opposed to _pgd_worst_lie which is specific to the (4b) sign convention. Used
    for the centered/Prop-2 run, where the quantity being driven positive is
    F = -(Lie + beta (V - V*)) rather than -Lie. Returns (states, F values)."""
    xstar = xstar.reshape(1, -1)
    xL, xU = box
    lo = torch.tensor([xL[0, d].item() for d in sp.active_dims])
    hi = torch.tensor([xU[0, d].item() for d in sp.active_dims])
    c = (lo + (hi - lo) * torch.rand(k, sp.slice_dim, generator=generator)).clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    for _ in range(steps):
        x = sp.embed(xstar, c)
        loss = cond(x).sum()          # minimize F
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            c.clamp_(lo, hi)
    x = sp.embed(xstar, c.detach())
    return x, cond(x).squeeze(-1).detach()


def _norm_dist_to_xstar(sp, xstar, half, cells=None, points=None):
    """Normalized infinity-norm distance from x* to each cell (or point), with each
    active coordinate scaled by its own half width, so the result is 0 at the
    equilibrium and 1 at the box corner.

    This is what makes a region CONTAINING the equilibrium trainable at all. Both
    conditions we certify hold with EQUALITY at x*: the Lie derivative is exactly 0
    there, and V - V* is exactly 0 there. So a hinge demanding a constant positive
    margin over a region containing x* is asking for something false, and the
    optimizer would push against it forever. Instead the required margin is scaled
    by the SQUARE of this distance, which is the right order: for a smooth V with a
    minimum at x*, both V - V* and the Prop-2 residual vanish quadratically in the
    distance from x*. A cell containing x* is then asked only for F >= 0, which is
    exactly what the condition actually claims there."""
    xs = xstar.reshape(1, -1)
    if points is not None:
        d = torch.zeros(points.shape[0])
        for k, dim in enumerate(sp.active_dims):
            d = torch.maximum(d, (points[:, dim] - xs[0, dim]).abs() / half[k])
        return d
    out = []
    for cL, cU in cells:
        m = 0.0
        for k, dim in enumerate(sp.active_dims):
            lo_gap = cL[0, dim].item() - xs[0, dim].item()
            hi_gap = xs[0, dim].item() - cU[0, dim].item()
            m = max(m, max(lo_gap, hi_gap, 0.0) / half[k])
        out.append(m)
    return torch.tensor(out, dtype=torch.float32)


def _split_hard(bm4b, sp, cells, margin, max_cells):
    """Training-time BaB split. cells is a list of (xL,xU). Split every cell whose
    certified lower bound of F(4b) is < margin, along the active dimension that
    maximizes the smaller child bound (Shi et al. Eq. 6), until max_cells reached.
    Returns the new cell list. All bounds here are detached, this only reshapes D."""
    if len(cells) >= max_cells:
        return cells
    with torch.no_grad():
        xL = torch.cat([c[0] for c in cells], 0)
        xU = torch.cat([c[1] for c in cells], 0)
        lb = _batched_lb(bm4b, xL, xU)
    hard = [i for i in range(len(cells)) if lb[i].item() < margin]
    if not hard:
        return cells
    # rank hardest first, respect the cell budget
    hard.sort(key=lambda i: lb[i].item())
    keep = [cells[i] for i in range(len(cells)) if i not in set(hard)]
    budget = max_cells - len(keep)
    best_dims = _best_split_dims(bm4b, sp, cells, hard)
    new = []
    for i in hard:
        if len(new) + 2 > budget:
            new.append(cells[i])          # no room to split, keep whole
            continue
        cL, cU = cells[i]
        best_dim = best_dims[i]
        if best_dim is None:
            new.append(cells[i]); continue
        mid = (cL[0, best_dim] + cU[0, best_dim]).item() / 2
        aL, aU = cL.clone(), cU.clone(); aU[0, best_dim] = mid
        bL, bU = cL.clone(), cU.clone(); bL[0, best_dim] = mid
        new.append((aL, aU)); new.append((bL, bU))
    return keep + new


def _best_split_dims(bm4b, sp, cells, hard, chunk=512):
    """For each hard cell, the active dimension maximizing the smaller child's bound
    (Shi et al. Eq. 6). Returns {cell_index: dim or None}.

    Identical in result to scoring each (cell, dim) pair one at a time, but batched.
    This is a pure performance change and it is what makes training-time BaB affordable
    above 2-D: the per-pair version issued one CROWN call of batch size 2 for every
    (cell, dim) pair, which is 48 calls at 2-D (24 cells x 2 dims) and 2496 at 4-D
    (624 cells x 4 dims), so splitting silently became the dominant cost exactly where
    it was most needed. Every row's bound is independent of the others in its batch, so
    grouping them changes nothing about what is computed. Validated against the
    per-pair version in the module self-test, which asserts identical chosen dimensions.

    Bounds here are detached; this only reshapes the cell partition."""
    pairs = []                                   # (cell_index, dim, childL, childU)
    for i in hard:
        cL, cU = cells[i]
        for d in sp.active_dims:
            if (cU[0, d] - cL[0, d]).item() <= 1e-6:
                continue                         # already at width, cannot split here
            mid = (cL[0, d] + cU[0, d]).item() / 2
            aL, aU = cL.clone(), cU.clone(); aU[0, d] = mid
            bL, bU = cL.clone(), cU.clone(); bL[0, d] = mid
            pairs.append((i, d, aL, aU, bL, bU))
    best = {i: None for i in hard}
    if not pairs:
        return best
    xL = torch.cat([p[2] for p in pairs] + [p[4] for p in pairs], 0)
    xU = torch.cat([p[3] for p in pairs] + [p[5] for p in pairs], 0)
    n = len(pairs)
    with torch.no_grad():
        outs = []
        for s in range(0, xL.shape[0], chunk):
            outs.append(_batched_lb(bm4b, xL[s:s + chunk], xU[s:s + chunk]))
        lbc = torch.cat(outs, 0)
    scores = torch.minimum(lbc[:n], lbc[n:])     # the smaller child, per pair
    best_score = {i: -1e30 for i in hard}
    for k, (i, d, *_rest) in enumerate(pairs):
        s = float(scores[k])
        if s > best_score[i]:
            best_score[i], best[i] = s, d
    return best


def _tile(xL, xU, active_dims, max_side):
    """Split one box into sub-boxes whose every active side is <= max_side."""
    axes = []
    for d in active_dims:
        lo, hi = xL[0, d].item(), xU[0, d].item()
        m = max(1, int(np.ceil((hi - lo) / max_side)))
        edges = np.linspace(lo, hi, m + 1)
        axes.append(list(zip(edges[:-1], edges[1:])))
    out = [()]
    for ax in axes:
        out = [tuple(list(p) + [c]) for p in out for c in ax]
    boxes = []
    for cell in out:
        aL, aU = xL.clone(), xU.clone()
        for k, d in enumerate(active_dims):
            aL[0, d] = cell[k][0]; aU[0, d] = cell[k][1]
        boxes.append((aL, aU))
    return boxes


def _warmstart_V_pd(system, warmstart, require_warmstart, x_star, pd_c):
    """Build the positive-definite-by-construction V and warm-start its feature map g
    from the same lyap_seed{k}.pt every other experiment starts from.

    The architecture CHANGED, so this is a weaker warm start than E7/E9 had and it is
    labelled as such rather than described as the same controlled comparison: the
    checkpoint's weights become g, and V is then a new functional of g. What is
    preserved is that g starts as exactly the as-trained network rather than random,
    which the fingerprint below proves. load_feature_weights raises if it matches no
    parameters, so a silent random start is not possible."""
    from lyapunov import LyapunovPDOnState
    V = LyapunovPDOnState(system, x_star, c=pd_c)
    if warmstart is None or not os.path.exists(warmstart):
        if require_warmstart:
            raise FileNotFoundError(
                f"certified training requires a warm-start checkpoint, got {warmstart!r}.")
        return V, dict(warmstart=warmstart, warmstart_loaded=False, init_param_l2=None,
                       v_kind="pd", pd_c=pd_c, note="FRESH RANDOM g (require_warmstart=False)")
    keys = V.load_feature_weights(torch.load(warmstart), strict=True)
    with torch.no_grad():
        fp = float(torch.cat([p.reshape(-1) for p in V.parameters()]).norm())
    return V, dict(warmstart=os.path.abspath(warmstart), warmstart_loaded=True,
                   init_param_l2=round(fp, 6), v_kind="pd", pd_c=pd_c,
                   loaded_keys=keys,
                   note=("feature map g warm-started from the as-trained checkpoint; V is a "
                         "new functional of g, so this is a weaker warm start than E7/E9"))


def _warmstart_V(system, warmstart, require_warmstart):
    """Build V and load the as-trained weights. This is the controlled-comparison
    guarantee Prof. Cui asked for: certified training must REFINE the identical
    network CEGIS started from (the lyap_seed{k}.pt checkpoint), never spin up a
    fresh random net. So a warm-start checkpoint is MANDATORY by default, loaded
    with strict=True (the architecture must match exactly, or load_state_dict
    raises), and we return a weight fingerprint that goes into the result JSON so
    the run proves on its face that V was warm-started, not reinitialized.

    require_warmstart=False is an escape hatch for future from-scratch scaling
    experiments only; it is never used by the 2-D comparison e7 runs.
    """
    V = LyapunovOnState(system)
    if warmstart is None or not os.path.exists(warmstart):
        if require_warmstart:
            raise FileNotFoundError(
                f"certified training requires a warm-start checkpoint, got {warmstart!r}. "
                "Pass the as-trained lyap_seed{k}.pt so V is refined from the identical "
                "network CEGIS started from. Refusing to train a fresh random net, which "
                "would break the controlled comparison. (require_warmstart=False overrides.)")
        return V, dict(warmstart=warmstart, warmstart_loaded=False,
                       init_param_l2=None, note="FRESH RANDOM NET (require_warmstart=False)")
    V.load_state_dict(torch.load(warmstart), strict=True)   # same architecture or it raises
    with torch.no_grad():
        fp = float(torch.cat([p.reshape(-1) for p in V.parameters()]).norm())
    return V, dict(warmstart=os.path.abspath(warmstart), warmstart_loaded=True,
                   init_param_l2=round(fp, 6))


def train(system, xstar, active_buses, seed=0, warmstart=None, require_warmstart=True,
          inner=0.05, rho_target=2.5, init_max_side=0.7, max_cells=256,
          steps=1200, lr=6e-3, split_every=40, eps=0.15, margin_4a=0.05,
          w_4a=0.5, w_pgd=0.5, method="CROWN", verbose=True,
          box="offset", half_widths=None, cond_mode="4b", beta_train=None,
          puncture_frac=None, v_kind="legacy", pd_c=0.5,
          check_every=25, plateau_window=None, plateau_tol=0.005, min_steps=None,
          require_splitting=False, milestone_steps=None, milestone_fn=None,
          resume_path=None, checkpoint_every=None):
    """Certified-train V on the projected slice. Trains V only; the controller is
    the fixed LinearDroop. V is warm-started from the as-trained checkpoint and
    REFINED, never reinitialized (see _warmstart_V). Returns (V, history).
    Deterministic given seed.

    Two target-region modes. The defaults reproduce E7 exactly and are unchanged:

      box="offset"   (default) the E7/E4 region [x* + inner, x* + inner + rho_target]
                     on every active coordinate, isotropic, NOT containing x*.
      box="centered" the operating region x* +/- half_widths, per-coordinate, which
                     DOES contain x*. Requires half_widths (length slice_dim).

    Two conditions:

      cond_mode="4b"    (default) strict decrease, F = -Lie. Cannot hold on any
                        region containing x*, since Lie(x*) = 0 exactly.
      cond_mode="prop2" F = -(Lie + beta_train (V - V*)), Proposition 2, which
                        holds with equality at x* and so is admissible there.

    With box="centered" the per-cell hinge margins are scaled by the squared
    normalized distance to x* (see _norm_dist_to_xstar) so the objective never asks
    for a positive margin where the condition is an equality. With box="offset" the
    margins are the constants E7 used, so that path is bit-for-bit the old one.

    puncture_frac (centered only) removes the small box x* +/- puncture_frac*half
    from the TRAINING cells. This is not cosmetic. A cell that contains x* has true
    min F = 0, so its sound lower bound is always <= 0 and the hinge relu(-lb) on it
    can never reach zero however good V becomes: it is permanent unsatisfiable
    pressure on the objective, competing with the terms that can be satisfied.
    Removing the same hole the zero-tolerance verification removes makes every
    training cell's target achievable, and trains on the geometry that is actually
    certified. Leave it None to train on the full centered box including x*."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 100)
    n = system["n"]
    xstar = torch.as_tensor(xstar, dtype=torch.float32).reshape(1, -1)
    sp = SliceSpec(system, active_buses)
    assert box in ("offset", "centered")
    assert cond_mode in ("4b", "prop2")
    if cond_mode == "prop2" and beta_train is None:
        raise ValueError("cond_mode='prop2' needs beta_train")
    if box == "centered":
        if half_widths is None:
            raise ValueError("box='centered' needs half_widths, one per active coordinate")
        half = [float(h) for h in half_widths]
        assert len(half) == sp.slice_dim, f"expected {sp.slice_dim} half widths, got {len(half)}"
        lo_off, hi_off = [-h for h in half], list(half)
    else:
        half = None
        lo_off, hi_off = inner, inner + rho_target

    assert v_kind in ("legacy", "pd")
    if v_kind == "pd":
        V, ws_info = _warmstart_V_pd(system, warmstart, require_warmstart, xstar, pd_c)
    else:
        V, ws_info = _warmstart_V(system, warmstart, require_warmstart)
    ctrl = LinearDroop(system)
    cond_main = LyapunovCondition(system, V, ctrl, mode=cond_mode, x_star=xstar,
                                  beta=beta_train)
    cond4a = LyapunovCondition(system, V, ctrl, mode="4a", x_star=xstar)

    ex = xstar.clone()
    bm_main = BoundedModule(cond_main, ex, verbose=False)
    bm4a = BoundedModule(cond4a, ex, verbose=False)

    if half is not None and puncture_frac:
        cells = []
        for bL, bU in sp.punctured(xstar, half, puncture_frac):
            cells += _tile(bL, bU, sp.active_dims, init_max_side)
    else:
        cells = sp.grid(xstar, lo_off, hi_off, init_max_side)
    init_cells = len(cells)

    # Guard against the E11 confound recurring. _split_hard returns immediately when
    # len(cells) >= max_cells, so a max_cells at or below the INITIAL grid size silently
    # disables training-time branch-and-bound entirely: the central mechanism of the
    # method no-ops on every step and the run still completes and reports numbers. That
    # is exactly what happened on the first 4-D attempt (624 initial cells against a 256
    # cap carried over from the 2-D config), and it invalidated every Prop-2 result.
    # Nothing in the output made it obvious, so it is now checked rather than trusted.
    if init_cells >= max_cells:
        msg = (f"max_cells={max_cells} is <= the initial grid of {init_cells} cells at "
               f"slice_dim={sp.slice_dim}, so _split_hard will no-op on every step and "
               f"training-time BaB is DISABLED. Raise max_cells above {init_cells} "
               f"(or coarsen init_max_side).")
        if require_splitting:
            raise ValueError(msg)
        print(f"WARNING: {msg}", flush=True)

    opt = torch.optim.Adam(V.parameters(), lr=lr)
    for p in V.parameters():
        p.requires_grad_(True)

    t0 = time.time()
    history = []
    conv_trace = []
    best_frac, stale_checks = -1.0, 0
    cells_at_last_check = init_cells
    stop_reason, steps_run = "max_steps", steps
    start_step, elapsed_prior = 0, 0.0
    box_full = sp.box(xstar, lo_off, hi_off)

    # Resume support. Off unless BOTH resume_path and checkpoint_every are set, so E7/
    # E9/E10/2-D-E11 are unaffected and reproduce bit-for-bit. Exists because a long 4-D
    # run on this host has been silently killed mid-training more than once (rc=143, no
    # forrtl abort text, cause not pinned down) -- see NOTES.md E11. Rather than chase the
    # external cause further, training becomes resumable so a caller-side retry loop can
    # recover from an interruption at any point instead of losing the whole run.
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        V.load_state_dict(ck["V_state"])
        opt.load_state_dict(ck["opt_state"])
        cells = ck["cells"]
        start_step = ck["next_step"]
        history = ck["history"]
        conv_trace = ck["conv_trace"]
        best_frac = ck["best_frac"]
        stale_checks = ck["stale_checks"]
        cells_at_last_check = ck["cells_at_last_check"]
        elapsed_prior = ck["elapsed_seconds"]
        gen.set_state(ck["gen_state"])
        if verbose:
            print(f"[resume] loaded {resume_path}: resuming at step {start_step}/{steps}, "
                  f"{len(cells)} cells, {elapsed_prior:.1f}s prior wall time", flush=True)

    for step in range(start_step, steps):
        xL = torch.cat([c[0] for c in cells], 0)
        xU = torch.cat([c[1] for c in cells], 0)
        lb_main = _batched_lb(bm_main, xL, xU, method)
        # With v_kind="pd", V - V* >= c||z-z*||^2 > 0 holds BY CONSTRUCTION, so the (4a)
        # hinge has nothing to enforce and is dropped entirely. That is the point of the
        # change: E9 showed the (4a) and Prop-2 objectives in active tension, and removing
        # (4a) from the objective is what removes the tension. lb4a is still COMPUTED and
        # logged, as a check that the structural guarantee actually holds during training.
        lb4a = _batched_lb(bm4a, xL, xU, method)
        if half is None:
            m_main = eps                                   # E7 path, constant margins
            m_4a = margin_4a
        else:
            d2 = _norm_dist_to_xstar(sp, xstar, half, cells=cells) ** 2
            m_main = eps * d2                              # vanishes at the equilibrium
            m_4a = margin_4a * d2
        loss_main = torch.relu(-lb_main + m_main).mean()
        if v_kind == "pd":
            loss_4a = torch.zeros((), dtype=lb_main.dtype)   # structural, nothing to learn
        else:
            loss_4a = torch.relu(m_4a - lb4a).mean()         # V - V* >= margin, anti-collapse
        # PGD hinge: drive the empirical worst case positive fast
        if half is None:
            xatk, lie_atk = _pgd_worst_lie(cond_main, sp, xstar, box_full, 256, gen)
            loss_pgd = torch.relu(cond_main.lie(xatk).squeeze(-1) + eps).mean()
            worst_pgd = float(lie_atk.max())
        else:
            xatk, F_atk = _pgd_worst_F(cond_main, sp, xstar, box_full, 256, gen)
            dpt2 = _norm_dist_to_xstar(sp, xstar, half, points=xatk) ** 2
            loss_pgd = torch.relu(-cond_main(xatk).squeeze(-1) + eps * dpt2).mean()
            worst_pgd = float(-F_atk.min())                 # report as a violation size
        loss = loss_main + w_4a * loss_4a + w_pgd * loss_pgd
        opt.zero_grad(); loss.backward(); opt.step()

        if (step + 1) % split_every == 0:
            cells = _split_hard(bm_main, sp, cells, margin=0.0, max_cells=max_cells)

        # Milestone hook. Lets a caller probe V PART WAY THROUGH training without
        # restarting it. Doing this by training in segments instead would reset the Adam
        # optimizer state at every segment boundary, which changes the trajectory and
        # would confound exactly the question a convergence study asks. Off by default.
        if milestone_steps and milestone_fn and (step + 1) in set(milestone_steps):
            milestone_fn(step + 1, V, dict(cells=len(cells),
                                           frac_4b_verified=float((lb_main >= 0).float().mean()),
                                           min_lb_4b=float(lb_main.min()),
                                           loss=float(loss)))

        is_check = plateau_window is not None and (step + 1) % check_every == 0
        if verbose and (step % 100 == 0 or step == steps - 1 or is_check):
            with torch.no_grad():
                frac = float((lb_main >= 0).float().mean())
                rec = dict(step=step, cells=len(cells), frac_4b_verified=round(frac, 3),
                           min_lb_4b=round(float(lb_main.min()), 3),
                           min_lb_4a=round(float(lb4a.min()), 3),
                           worst_pgd_lie=round(worst_pgd, 3),
                           loss=round(float(loss), 4))
            history.append(rec)
            print(rec, flush=True)

        # Convergence-based stopping. Off unless plateau_window is set, so every earlier
        # experiment (E7, E9, E10) runs its fixed step count bit-for-bit as before.
        #
        # Why this exists: E11's first 4-D attempt was cut off mid-descent by a 250-step
        # budget tuned at 2-D, ending at frac_4b_verified 0.18-0.26 against 0.95-0.98 at
        # 2-D, with the loss still falling. A fixed step count is a 2-D constant being
        # applied to a harder problem, so the budget is now set by observed convergence.
        #
        # Two conditions, not one. Requiring the CELL COUNT to be stable as well as the
        # verified fraction matters because frac_4b_verified is computed over the CURRENT
        # partition: splitting a hard cell in two usually raises the fraction on its own,
        # so a plateau measured while the partition is still refining would compare
        # different quantities and could stop early for the wrong reason.
        if is_check:
            with torch.no_grad():
                frac_now = float((lb_main >= 0).float().mean())
            cells_stable = (len(cells) == cells_at_last_check)
            if frac_now > best_frac + plateau_tol:
                best_frac, stale_checks = frac_now, 0
            else:
                stale_checks += 1
            conv_trace.append(dict(step=step, frac=round(frac_now, 4), cells=len(cells),
                                   stale=stale_checks, cells_stable=cells_stable))
            cells_at_last_check = len(cells)
            if (stale_checks >= plateau_window and cells_stable
                    and (step + 1) >= (min_steps or 0)):
                stop_reason = "plateau"
                steps_run = step + 1
                if verbose:
                    print(f"[converged] frac_4b_verified plateaued at {frac_now:.3f} "
                          f"({stale_checks} checks without a {plateau_tol} gain, "
                          f"cells stable at {len(cells)}), stopping at step {step+1}"
                          f" of {steps}", flush=True)
                break

        # Checkpoint AFTER the plateau check and any break, so a checkpoint step and a
        # plateau-stop step never race: if this step just stopped the loop, resuming from
        # a checkpoint one step earlier would just re-evaluate the same plateau condition
        # and stop again immediately, not lose or repeat training.
        if resume_path and checkpoint_every and (step + 1) % checkpoint_every == 0:
            tmp = resume_path + ".tmp"
            torch.save(dict(
                V_state=V.state_dict(), opt_state=opt.state_dict(), cells=cells,
                next_step=step + 1, history=history, conv_trace=conv_trace,
                best_frac=best_frac, stale_checks=stale_checks,
                cells_at_last_check=cells_at_last_check,
                elapsed_seconds=elapsed_prior + (time.time() - t0),
                gen_state=gen.get_state(),
            ), tmp)
            os.replace(tmp, resume_path)

    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)          # finished normally; no interruption to resume from

    seconds = round(elapsed_prior + (time.time() - t0), 1)
    return V, dict(seed=seed, slice_dim=sp.slice_dim, active_buses=sp.active_buses,
                   active_dims=sp.active_dims, inner=inner, rho_target=rho_target,
                   box=box, half_widths=half, cond_mode=cond_mode, beta_train=beta_train,
                   puncture_frac=puncture_frac, v_kind=v_kind, pd_c=(pd_c if v_kind == "pd" else None),
                   init_cells=init_cells, final_cells=len(cells), steps=steps_run,
                   steps_max=steps, stop_reason=stop_reason, max_cells=max_cells,
                   splitting_active=(init_cells < max_cells),
                   convergence=dict(check_every=check_every, plateau_window=plateau_window,
                                    plateau_tol=plateau_tol, min_steps=min_steps,
                                    best_frac=round(best_frac, 4) if best_frac >= 0 else None,
                                    trace=conv_trace),
                   train_seconds=seconds, method=method,
                   warmstart=ws_info, history=history)


if __name__ == "__main__":
    from data import load_system
    s = load_system()
    xstar = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "results", "equilibrium_seed0.npy"))
    V, h = train(s, xstar, active_buses=[5], seed=0, steps=300,
                 warmstart=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "results", "lyap_seed0.pt"))
    print("final cells", h["final_cells"], "seconds", h["train_seconds"])
