"""E17: sound branch-and-bound verification of the 6-D ROA-trained neural Lyapunov function.

V(e) = |e L|^2 + 1e-6 |e|^2 + |phi(e) - phi(0)|^2 on the 6-D slice buses [4, 5, 9]
(the exact network trained by experiments/e14/roa_train.py, checkpoint results/e14/roa_4_5_9.pt).

Prop 2 (beta = 1): F(x) = -(dV/dt + V) >= 0 wherever V(x) < 1, with the sliding slice
dynamics built exactly as in roa_train.py (SwingDynamics + saturating LinearDroop on the
active coordinates, other generators pinned at x*).

Sound branch-and-bound over the operating box (half widths 0.3 rad delta, 0.4 Hz omega):
  For each cell:
    - if the CROWN lower bound of V on the cell is >= 1: the cell is OUTSIDE {V < 1} (done).
    - else if the CROWN lower bound of F on the cell is >= 0: the cell is PROVED.
    - else split the widest dimension, up to max_depth.
    - cells still unresolved at max_depth are reported as UNPROVED, never counted as proved.
Boundary: the set {V < 1} must stay inside the box. Every one of the 12 boundary faces is
covered by the same branch-and-bound and must have CROWN lower bound of V >= 1 everywhere.

Fallback level: if unresolved cells remain, c = min over unresolved cells of the CROWN lower
bound of V. Then every unresolved cell has V >= c, so {V < c} is proved (sound).
The box half-width that fits inside {V < c} is found by sampling (a search estimate, labelled
as such, not a certificate).

The gradient of V is written analytically in boundable ops (verified against autograd in the
same run), so CROWN bounds it directly. The PGD audit uses the original float64 network.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e13"))
from data import load_system
from dynamics import SwingDynamics
from controller import LinearDroop
import quad_cert as qc
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from verify import audit_verified

BUSES = [4, 5, 9]
HALF = (0.3, 0.4)          # box half widths: delta [rad], omega [Hz] (same as quad_cert)
BETA = 1.0
EPS = 1e-6


class ROAV(nn.Module):
    """V(e) = |e L|^2 + eps|e|^2 + |phi(e) - phi(0)|^2 with analytic gradient."""

    def __init__(self, state_dict, k):
        super().__init__()
        self.k = k
        self.eps = EPS
        self.register_buffer("L", state_dict["L"].detach().to(torch.float32).clone())
        self.register_buffer("W1", state_dict["phi.0.weight"].detach().to(torch.float32).clone())
        self.register_buffer("b1", state_dict["phi.0.bias"].detach().to(torch.float32).clone())
        self.register_buffer("W2", state_dict["phi.2.weight"].detach().to(torch.float32).clone())
        self.register_buffer("b2", state_dict["phi.2.bias"].detach().to(torch.float32).clone())
        self.register_buffer("W3", state_dict["phi.4.weight"].detach().to(torch.float32).clone())
        self.register_buffer("b3", state_dict["phi.4.bias"].detach().to(torch.float32).clone())
        with torch.no_grad():
            zero = torch.zeros(1, k, dtype=torch.float32)
            self.register_buffer("phi0", self._phi(zero).reshape(-1))

    def _phi(self, e):
        a1 = e @ self.W1.t() + self.b1
        h1 = torch.tanh(a1)
        a2 = h1 @ self.W2.t() + self.b2
        h2 = torch.tanh(a2)
        return h2 @ self.W3.t() + self.b3

    def forward(self, e):
        z = self._phi(e) - self.phi0
        Le = e @ self.L
        return (Le ** 2).sum(1, keepdim=True) + self.eps * (e ** 2).sum(1, keepdim=True) \
            + (z ** 2).sum(1, keepdim=True)

    def grad(self, e):
        """Analytic gradient of V (boundable ops, exact for this V)."""
        Le = e @ self.L
        g_quad = 2.0 * (Le @ self.L.t()) + 2.0 * self.eps * e
        a1 = e @ self.W1.t() + self.b1
        h1 = torch.tanh(a1)
        a2 = h1 @ self.W2.t() + self.b2
        h2 = torch.tanh(a2)
        z = h2 @ self.W3.t() + self.b3 - self.phi0
        g_out = 2.0 * z
        g_h2 = g_out @ self.W3
        g_a2 = g_h2 * (1.0 - h2 ** 2)
        g_h1 = g_a2 @ self.W2
        g_a1 = g_h1 * (1.0 - h1 ** 2)
        g_phi = g_a1 @ self.W1
        return g_quad + g_phi


class SliceDynamics(nn.Module):
    """f(x* + e) on the active slice coordinates, same math as SwingDynamics + LinearDroop.

    e: (N, 2m) = [e_delta(m), e_omega(m)] for the active generators. Returns (N, 2m).
    Pinned generators stay at x*. All ops are boundable (linear, sin, cos, relu).
    """

    def __init__(self, system, buses, xstar):
        super().__init__()
        n = system["n"]
        act = [b - 1 for b in buses]
        m = len(act)
        self.m = m
        self.n = n
        self.register_buffer("M", torch.as_tensor(system["M"], dtype=torch.float32))
        self.register_buffer("Pm", torch.as_tensor(system["Pm"], dtype=torch.float32))
        self.register_buffer("F", torch.as_tensor(system["F"], dtype=torch.float32))
        self.register_buffer("G", torch.as_tensor(system["G"], dtype=torch.float32))
        self.register_buffer("eye", torch.eye(n, dtype=torch.float32))
        self.register_buffer("coff", torch.as_tensor(system["linear_coff"], dtype=torch.float32))
        self.register_buffer("umax", torch.as_tensor(system["max_action"], dtype=torch.float32))
        self.register_buffer("d0", torch.as_tensor(xstar[:n], dtype=torch.float32).reshape(n))
        self.register_buffer("om0", torch.as_tensor(xstar[n:], dtype=torch.float32).reshape(n))
        # selector from slice e (2m) to full delta / omega offsets (n)
        Sd = torch.zeros(2 * m, n); Sw = torch.zeros(2 * m, n)
        for j, a in enumerate(act):
            Sd[j, a] = 1.0
            Sw[m + j, a] = 1.0
        self.register_buffer("Sd", Sd)
        self.register_buffer("Sw", Sw)
        # selector from full derivative (2n) to slice output (2m)
        So = torch.zeros(2 * n, 2 * m)
        for j, a in enumerate(act):
            So[a, j] = 1.0
            So[n + a, m + j] = 1.0
        self.register_buffer("So", So)
        self.register_buffer("act", torch.tensor(act, dtype=torch.long))

    def forward(self, e):
        delta = self.d0 + e @ self.Sd
        omega = self.om0 + e @ self.Sw
        dij = delta.unsqueeze(-1) - delta.unsqueeze(-2)
        sin_term = (self.F * torch.sin(dij)).sum(-1)
        cos_term = (self.G * (torch.cos(dij) - self.eye)).sum(-1)
        a = self.coff * omega
        u = self.umax - torch.relu(self.umax - a) + torch.relu(-self.umax - a)
        omega_dot = (self.Pm - u - sin_term - cos_term) / self.M
        delta_dot = 2.0 * np.pi * omega
        xdot = torch.cat([delta_dot, omega_dot], dim=-1)
        return xdot @ self.So


class FGraph(nn.Module):
    """F(e) = -(grad_e V(e) . f_slice(e) + V(e)) (Prop 2, beta = 1)."""

    def __init__(self, V, dyn_slice):
        super().__init__()
        self.V = V
        self.dyn = dyn_slice

    def forward(self, e):
        g = self.V.grad(e)
        f = self.dyn(e)
        v = self.V(e)
        return -(g * f).sum(1, keepdim=True) - BETA * v


def lb_many(bm, xL, xU, chunk=512, method="CROWN"):
    """CROWN lower bound of the scalar output for each row's own box. Returns (N,) numpy."""
    out = []
    N = xL.shape[0]
    for s in range(0, N, chunk):
        sL, sU = xL[s:s + chunk], xU[s:s + chunk]
        x0 = (sL + sU) / 2
        ptb = PerturbationLpNorm(norm=float("inf"), x_L=sL, x_U=sU)
        lb, ub = bm.compute_bounds(x=(BoundedTensor(x0, ptb),), method=method)
        out.append(lb.reshape(-1).detach().cpu().numpy())
    return np.concatenate(out, 0)


def make_boxes(half):
    half = np.asarray(half, dtype=np.float64)
    return torch.tensor(-half, dtype=torch.float32).reshape(1, -1), \
        torch.tensor(half, dtype=torch.float32).reshape(1, -1)


def bab(bv, bf, xL0, xU0, max_depth, method="CROWN", verbose=False, free_dims=None,
        f_budget=None, time_budget=None):
    """Sound branch-and-bound over one box (or one face when free_dims is given).

    Classification uses only sound CROWN lower bounds. Returns lists of (xL, xU, lbV, lbF, depth)
    for outside, proved and unresolved leaves. f_budget caps the number of F bounds computed;
    cells left without an F bound are recorded as unresolved with their sound lbV.
    """
    t0 = time.time()
    dims = list(range(xL0.shape[1])) if free_dims is None else list(free_dims)
    frontier = [(xL0.clone(), xU0.clone(), 0)]
    outside, proved, unresolved = [], [], []
    total_cells = 0
    n_f_eval = 0
    stopped_reason = "depth_complete"
    for depth in range(max_depth + 1):
        if not frontier:
            stopped_reason = "all_resolved"
            break
        L = torch.cat([c[0] for c in frontier], 0)
        U = torch.cat([c[1] for c in frontier], 0)
        total_cells += L.shape[0]
        lbV = lb_many(bv, L, U, method=method)
        if time_budget is not None and (time.time() - t0) > time_budget:
            for i in range(len(frontier)):
                lo, hi, d = frontier[i]
                if lbV[i] >= 1.0:
                    outside.append((lo, hi, float(lbV[i]), float("inf"), d))
                else:
                    unresolved.append((lo, hi, float(lbV[i]), float("nan"), d))
            stopped_reason = "time_budget"
            if verbose:
                print(f"[bab] time budget hit at depth {depth}; marking frontier as leaves", flush=True)
            frontier = []
            break
        is_out = lbV >= 1.0
        for i in np.where(is_out)[0]:
            lo, hi, d = frontier[i]
            outside.append((lo, hi, float(lbV[i]), float("inf"), d))
        inside_idx = np.where(~is_out)[0]
        nxt = []
        if inside_idx.size:
            # spend the F budget on the cells with the largest lbV first (nearest the {V=1}
            # boundary, where F is largest and a proof is most likely)
            order = inside_idx[np.argsort(-lbV[inside_idx])]
            if f_budget is not None:
                left = max(0, f_budget - n_f_eval)
                eval_idx = order[:left]
                no_f_idx = order[left:]
            else:
                eval_idx = order
                no_f_idx = np.array([], dtype=int)
            fvals = {}
            if eval_idx.size:
                fv = lb_many(bf, L[eval_idx], U[eval_idx], method=method)
                n_f_eval += int(eval_idx.size)
                for j, i in enumerate(eval_idx):
                    fvals[int(i)] = float(fv[j])
            for i in no_f_idx:
                lo, hi, d = frontier[int(i)]
                unresolved.append((lo, hi, float(lbV[int(i)]), float("nan"), d))
            for i in eval_idx:
                i = int(i)
                lo, hi, d = frontier[i]
                lF = fvals[i]
                rec = (lo, hi, float(lbV[i]), lF, d)
                if lF >= 0.0:
                    proved.append(rec)
                elif d >= max_depth:
                    unresolved.append(rec)
                else:
                    widths = (hi - lo).reshape(-1)
                    best, bw = None, -1.0
                    for dd in dims:
                        w = widths[dd].item()
                        if w > bw + 1e-12:
                            bw, best = w, dd
                    if best is None or bw <= 1e-9:
                        unresolved.append(rec)
                        continue
                    mid = 0.5 * (lo[0, best] + hi[0, best])
                    aL, aU = lo.clone(), hi.clone(); aU[0, best] = mid
                    bL, bU = lo.clone(), hi.clone(); bL[0, best] = mid
                    nxt.append((aL, aU, d + 1))
                    nxt.append((bL, bU, d + 1))
        if verbose:
            print(f"[bab] depth {depth}: {len(frontier)} cells, outside+={len(outside)}, "
                  f"proved+={len(proved)}, unresolved+={len(unresolved)}, frontier={len(nxt)}, "
                  f"f_evals={n_f_eval}, t={time.time()-t0:.1f}s", flush=True)
        frontier = nxt
    return dict(outside=outside, proved=proved, unresolved=unresolved,
                total_cells=total_cells, f_evals=n_f_eval, stopped_reason=stopped_reason,
                seconds=round(time.time() - t0, 2))


def vol(lo, hi):
    return float(torch.prod((hi - lo).reshape(-1)).item())


# ---- float64 ground-truth evaluation for validation and the PGD audit ----
class TrueV:
    def __init__(self, state_dict, k):
        self.L = state_dict["L"].detach().to(torch.float64).clone()
        self.W1 = state_dict["phi.0.weight"].detach().to(torch.float64).clone()
        self.b1 = state_dict["phi.0.bias"].detach().to(torch.float64).clone()
        self.W2 = state_dict["phi.2.weight"].detach().to(torch.float64).clone()
        self.b2 = state_dict["phi.2.bias"].detach().to(torch.float64).clone()
        self.W3 = state_dict["phi.4.weight"].detach().to(torch.float64).clone()
        self.b3 = state_dict["phi.4.bias"].detach().to(torch.float64).clone()
        e0 = torch.zeros(1, k, dtype=torch.float64)
        self.phi0 = self.phi(e0)

    def phi(self, e):
        a1 = e @ self.W1.t() + self.b1
        h1 = torch.tanh(a1)
        a2 = h1 @ self.W2.t() + self.b2
        h2 = torch.tanh(a2)
        return h2 @ self.W3.t() + self.b3

    def V(self, e):
        z = self.phi(e) - self.phi0
        Le = e @ self.L
        return (Le ** 2).sum(1, keepdim=True) + EPS * (e ** 2).sum(1, keepdim=True) \
            + (z ** 2).sum(1, keepdim=True)


def true_F(trueV, dyn_double, e):
    e = e.detach().clone().requires_grad_(True)
    v = trueV.V(e)
    g = torch.autograd.grad(v.sum(), e, create_graph=False)[0]
    f = dyn_double(e)
    return -(g * f).sum(1, keepdim=True) - BETA * v.detach()


def cond_true_F(trueV, dyn_double):
    """Differentiable F(e) for PGD (create_graph keeps grad_e V in the graph)."""
    def cond(e):
        v = trueV.V(e)
        g = torch.autograd.grad(v.sum(), e, create_graph=True)[0]
        f = dyn_double(e)
        return -(g * f).sum(1, keepdim=True) - BETA * v
    return cond


def pgd_F(trueV, dyn_double, xL, xU, steps=200, restarts=8, seed=0, lr=0.02):
    """PGD attack minimising F inside [xL, xU]; returns the minimum F found."""
    g = torch.Generator().manual_seed(seed)
    lo = xL.to(torch.float64); hi = xU.to(torch.float64)
    best = float("inf")
    for r in range(restarts):
        e = (lo + (hi - lo) * torch.rand(lo.shape, generator=g, dtype=torch.float64)).clone()
        e.requires_grad_(True)
        opt = torch.optim.Adam([e], lr=lr)
        for _ in range(steps):
            v = trueV.V(e)
            grad_e = torch.autograd.grad(v.sum(), e, create_graph=True)[0]
            f = dyn_double(e)
            loss = (-(grad_e * f).sum(1) - BETA * v).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                e.clamp_(lo, hi)
        e_det = e.detach()
        Fv = float(true_F(trueV, dyn_double, e_det).min())
        best = min(best, Fv)
    return best


def sampling_box_alpha(trueV, c, half, alpha_max=1.0, n=20000, seed=0, tol=1e-3):
    """Largest alpha in (0, alpha_max] such that all n sampled points in alpha*box have V < c."""
    g = torch.Generator().manual_seed(seed)
    # keep the same random directions across scales for a smoother test
    dirs = (torch.rand(n, len(half), generator=g, dtype=torch.float64) * 2 - 1)
    half64 = torch.tensor(half, dtype=torch.float64).reshape(1, -1)

    def ok(a):
        e = dirs * half64 * a
        with torch.no_grad():
            return bool(float(trueV.V(e).max()) < c)

    if not ok(1e-6):
        return 0.0, (0.0 if True else None)
    lo, hi = 1e-6, 1.0
    if ok(alpha_max):
        return alpha_max, alpha_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(lo), float(lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--method", default="CROWN")
    ap.add_argument("--audit-cells", type=int, default=120)
    ap.add_argument("--f-budget", type=int, default=300000,
                    help="max number of CROWN F-bound cell evaluations in the main B&B")
    ap.add_argument("--time-budget", type=float, default=1e9,
                    help="wall-clock seconds cap for the main B&B")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e17", "verify_roa6d.json"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.max_depth = min(args.max_depth, 2)
        args.audit_cells = 8

    torch.set_default_dtype(torch.float32)
    t_start = time.time()
    system = load_system()
    n = system["n"]
    xstar = np.load(os.path.join(ROOT, "results", "equilibrium_seed0.npy")).reshape(-1)
    act = [b - 1 for b in BUSES]
    k = 2 * len(act)
    idx = act + [n + i for i in act]
    half = [HALF[0]] * len(act) + [HALF[1]] * len(act)

    # load e14 checkpoint
    sd = torch.load(os.path.join(ROOT, "results", "e14", "roa_4_5_9.pt"), map_location="cpu")
    V = ROAV(sd, k)
    dyn_slice = SliceDynamics(system, BUSES, xstar)
    F = FGraph(V, dyn_slice)

    # ---------- validation: graph equals the roa_train math ----------
    e_test = (torch.rand(64, k, dtype=torch.float64) * 2 - 1) * torch.tensor(half).reshape(1, -1)
    sd64 = {kk: vv.detach().to(torch.float64) for kk, vv in sd.items()}
    trueV = TrueV(sd64, k)
    dyn_full = SwingDynamics(system).double()
    ctrl_full = LinearDroop(system).double()
    xstar_t = torch.tensor(xstar, dtype=torch.float64).reshape(1, -1)

    # analytic grad of the float32 ROAV vs autograd on the same float32 V
    e32 = e_test.to(torch.float32)
    e32r = e32.clone().requires_grad_(True)
    v32 = V(e32r)
    g_auto32 = torch.autograd.grad(v32.sum(), e32r)[0].detach()
    g_ana32 = V.grad(e32)
    grad_err = float((g_auto32 - g_ana32).abs().max().item())

    # slice dynamics vs full SwingDynamics+LinearDroop on the slice
    e_d = e_test[:16]
    X = xstar_t.repeat(e_d.shape[0], 1).clone()
    X[:, idx] = X[:, idx] + e_d
    f_full = (dyn_full(X, ctrl_full(X))[:, idx]).to(torch.float32)
    f_slice = dyn_slice(e_d.to(torch.float32)).detach()
    dyn_err = float((f_full - f_slice).abs().max().item())

    # F graph (float32) vs float64 autograd F at sample points
    F32 = F(e32).detach().to(torch.float64)
    dyn_slice64 = SliceDynamics(system, BUSES, xstar).double()
    F64 = true_F(trueV, dyn_slice64, e_test).detach()
    F_err = float((F32 - F64).abs().max().item())

    validation = dict(grad_analytic_vs_autograd_max_err=grad_err,
                      slice_dynamics_vs_full_max_err=dyn_err,
                      F_graph_vs_float64_max_err=F_err)
    print("validation:", json.dumps(validation), flush=True)

    # ---------- main branch-and-bound over the operating box ----------
    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    print("device:", device, flush=True)
    xL0, xU0 = make_boxes(half)
    xL0, xU0 = xL0.to(device), xU0.to(device)
    Vd = V.to(device); dsd = dyn_slice.to(device)
    Fd = FGraph(Vd, dsd)
    bv = BoundedModule(Vd, xL0.clone(), verbose=False)
    bf = BoundedModule(Fd, xL0.clone(), verbose=False)
    res = bab(bv, bf, xL0, xU0, args.max_depth, method=args.method, verbose=True,
              f_budget=args.f_budget, time_budget=args.time_budget)
    box_volume = vol(xL0, xU0)
    out_volume = sum(vol(r[0], r[1]) for r in res["outside"])
    proved_volume = sum(vol(r[0], r[1]) for r in res["proved"])
    unres_volume = sum(vol(r[0], r[1]) for r in res["unresolved"])
    inside_upper = proved_volume + unres_volume       # cells with CROWN lb(V) < 1 cover {V<1}
    print(f"[main] outside={len(res['outside'])} ({out_volume/box_volume:.4f} of box), "
          f"proved={len(res['proved'])} ({proved_volume/box_volume:.4f}), "
          f"unresolved={len(res['unresolved'])} ({unres_volume/box_volume:.4f}), "
          f"cells={res['total_cells']}, t={res['seconds']}s", flush=True)

    # ---------- boundary faces ----------
    faces = []
    t_face = time.time()
    n_dims = k
    for d in range(n_dims):
        for sgn in (-1.0, 1.0):
            L = xL0.clone(); U = xU0.clone()
            L[0, d] = sgn * half[d]
            U[0, d] = sgn * half[d]
            free = [dd for dd in range(n_dims) if dd != d]
            fr = bab(bv, bf, L, U, args.max_depth, method=args.method, verbose=False, free_dims=free)
            # only the V bound matters on faces; proved/proved F irrelevant. Use outside + proved + unresolved V
            # A face is fully outside {V<1} only if all leaves are outside (lbV >= 1).
            n_bad = len(fr["proved"]) + len(fr["unresolved"])
            min_lbV = min([r[2] for r in fr["outside"] + fr["proved"] + fr["unresolved"]] or [float("inf")])
            faces.append(dict(dim=d, side=("+" if sgn > 0 else "-"), cells=fr["total_cells"],
                              leaves_outside=len(fr["outside"]), leaves_not_outside=n_bad,
                              min_lbV_on_face=min_lbV, passed=(n_bad == 0),
                              seconds=fr["seconds"]))
            print(f"[face] dim {d} {faces[-1]['side']}: outside {len(fr['outside'])}, "
                  f"not_outside {n_bad}, min_lbV {min_lbV:.4f}, t={fr['seconds']}s", flush=True)
    boundary_passed = all(f["passed"] for f in faces)
    print(f"[boundary] passed={boundary_passed}, total {time.time()-t_face:.1f}s", flush=True)

    # ---------- fallback level c and sampled box ----------
    if res["unresolved"]:
        c = float(min(r[2] for r in res["unresolved"]))
        c_is_one = False
    else:
        c = 1.0
        c_is_one = True
    alpha, _ = sampling_box_alpha(trueV, c, half, n=20000, seed=0)
    # extra diagnostic (NOT the brief's c): the same level excluding unresolved cells whose box
    # contains the equilibrium x*=0, where V=0 and F=0 by equality so no cell containing it can
    # ever have a strict lower bound above 0.
    def contains_zero(r):
        lo = r[0].reshape(-1); hi = r[1].reshape(-1)
        return bool(torch.all((lo <= 0.0) & (hi >= 0.0)).item())
    unres_nz = [r for r in res["unresolved"] if not contains_zero(r)]
    unres_z = [r for r in res["unresolved"] if contains_zero(r)]
    c_excl = float(min(r[2] for r in unres_nz)) if unres_nz else (1.0 if not res["unresolved"] else 0.0)
    alpha_excl, _ = sampling_box_alpha(trueV, c_excl, half, n=20000, seed=0)
    mc_V_lt_c = 0.0
    g = torch.Generator().manual_seed(1)
    e_mc = (torch.rand(200000, k, generator=g, dtype=torch.float64) * 2 - 1) * \
        torch.tensor(half, dtype=torch.float64).reshape(1, -1)
    with torch.no_grad():
        vs = trueV.V(e_mc).reshape(-1)
        mc_V_lt_1 = float((vs < 1.0).double().mean())
        mc_V_lt_c = float((vs < c).double().mean())
    print(f"[level] unresolved cells: {len(res['unresolved'])}, c={c:.6f}, "
          f"alpha fitting box inside {{V<c}}={alpha:.6f}, MC V<1 frac={mc_V_lt_1:.6f}", flush=True)
    print(f"[level-extra] unresolved containing equilibrium: {len(unres_z)}, "
          f"not containing: {len(unres_nz)}, c_excl={c_excl:.6f}, alpha_excl={alpha_excl:.6f}", flush=True)

    # ---------- PGD audit on proved cells ----------
    rng = np.random.default_rng(0)
    pcells = res["proved"]
    if len(pcells) > args.audit_cells:
        pick = rng.choice(len(pcells), size=args.audit_cells, replace=False)
        pcells = [pcells[i] for i in sorted(pick)]
    audit_min = float("inf")
    n_audit = 0
    t_aud = time.time()
    cond_audit = cond_true_F(trueV, dyn_slice64)
    for r in pcells:
        # src/verify.py audit_verified-style PGD: gradient ascent on -F inside the proved cell
        fmin = audit_verified(cond_audit, r[0].detach().cpu().to(torch.float64),
                              r[1].detach().cpu().to(torch.float64),
                              eps=0.0, n_starts=2000, steps=150, seed=n_audit)
        audit_min = min(audit_min, fmin)
        n_audit += 1
    audit_violations = int(audit_min < 0.0) if n_audit else 0
    audit = dict(n_cells_audited=n_audit, total_proved_cells=len(res["proved"]),
                 pgd_min_F=(audit_min if n_audit else None), violations_found=audit_violations,
                 seconds=round(time.time() - t_aud, 2))
    print("[audit]", json.dumps(audit), flush=True)

    out = dict(
        experiment="E17 sound verification of the 6-D ROA-trained neural Lyapunov function",
        buses=BUSES, dim=k, half_widths=half, beta=BETA, method=args.method,
        max_depth=args.max_depth,
        validation=validation,
        counts=dict(total_cells=res["total_cells"], outside=len(res["outside"]),
                    proved=len(res["proved"]), unresolved=len(res["unresolved"]),
                    f_evals=res["f_evals"]),
        volume=dict(box_volume=box_volume, outside_share_of_box=out_volume / box_volume,
                    proved_share_of_box=proved_volume / box_volume,
                    unresolved_share_of_box=unres_volume / box_volume,
                    proved_share_of_inside_upper=proved_volume / inside_upper if inside_upper > 0 else 0.0,
                    mc_inside_share_V_lt_1=mc_V_lt_1),
        seconds=res["seconds"] + sum(f["seconds"] for f in faces),
        boundary=dict(passed=boundary_passed, faces=faces),
        fallback_level=dict(c=c, c_is_one=c_is_one,
                            min_lbV_unresolved=(min(r[2] for r in res["unresolved"])
                                                if res["unresolved"] else None),
                            sampling_box_alpha_fraction_of_half=alpha,
                            sampling_box_half_delta=HALF[0] * alpha,
                            sampling_box_half_omega=HALF[1] * alpha,
                            sampling_n=20000,
                            mc_share_V_lt_c=mc_V_lt_c,
                            note="sampled fit, not a certificate"),
        extra_diagnostics=dict(
            unresolved_containing_equilibrium=len(unres_z),
            unresolved_not_containing_equilibrium=len(unres_nz),
            c_excluding_equilibrium_cells=c_excl,
            sampling_box_alpha_excluding_equilibrium=alpha_excl,
            sampling_box_half_delta_excluding_equilibrium=HALF[0] * alpha_excl,
            sampling_box_half_omega_excluding_equilibrium=HALF[1] * alpha_excl,
            note=("NOT part of the brief's c; the equilibrium x*=0 has V=0 and F=0 by equality, "
                  "so any cell containing it has V lower bound <= 0 and can never be proved by "
                  "a strict bound. Reported only to show the level away from x*.")),
        unresolved_cells=[dict(lo=r[0].reshape(-1).tolist(), hi=r[1].reshape(-1).tolist(),
                               lbV=r[2], lbF=r[3], depth=r[4]) for r in res["unresolved"][:500]],
        audit=audit,
        wall_seconds=round(time.time() - t_start, 1),
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out, flush=True)
    print(json.dumps(dict(counts=out["counts"], volume=out["volume"],
                          boundary_passed=boundary_passed,
                          fallback_c=c, alpha=alpha, audit=audit,
                          wall_seconds=out["wall_seconds"]), indent=1), flush=True)


if __name__ == "__main__":
    main()
