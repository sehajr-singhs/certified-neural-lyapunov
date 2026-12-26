"""E14 prototype: grow the certified region with a learned correction, trained in the ROA (sublevel-set) form.

V(e) = e^T P e / rho_q + |phi(e) - phi(0)|^2 on the active coordinates (e = x - x*), with P and rho_q from the sound
quadratic certificate (E13b), so the starting V is exactly the certified ellipsoid as {V < 1}, and V is positive
definite by construction. Training (samples + PGD, not a certificate):
  decrease  relu(-F(x) + m) on states with V(x) < 1   (Prop 2, beta = 1, the repo's own dynamics and droop)
  inside    relu(1 - V(x)) on the box boundary         (keeps {V < 1} inside the box)
  grow      relu(V(x) - 1) on a target box alpha * box, alpha raised whenever the other two terms are clean
Reported: the largest alpha whose target box is inside {V < 1} by sampling, with PGD finding no decrease violation in
{V < 1}. This is an ESTIMATE to decide whether the formulation grows the region; soundness needs the verifier.
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e13"))
from data import load_system
from dynamics import SwingDynamics
from controller import LinearDroop
from scipy.linalg import solve_continuous_lyapunov
import quad_cert as qc

torch.set_default_dtype(torch.float64)
torch.set_num_threads(max(1, os.cpu_count() - 2))
s = load_system(); n = s["n"]
dyn, ctrl = SwingDynamics(s).double(), LinearDroop(s).double()
BETA = 1.0


class V_net(nn.Module):
    def __init__(self, P, rho_q, k, h=32):
        super().__init__()
        # learnable quadratic part L L^T + eps I, initialised at the certified P / rho_q, so V can also DROP below the
        # starting quadratic (the first version only added |z|^2 >= 0, so {V < 1} could never grow past the ellipsoid)
        self.L = nn.Parameter(torch.tensor(np.linalg.cholesky(P / rho_q)))
        self.eps = 1e-6
        self.phi = nn.Sequential(nn.Linear(k, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 8))
        nn.init.zeros_(self.phi[-1].weight); nn.init.zeros_(self.phi[-1].bias)   # starts exactly at the quadratic
    def forward(self, e):
        z = self.phi(e) - self.phi(torch.zeros(1, e.shape[1]))
        Le = e @ self.L
        return (Le ** 2).sum(1) + self.eps * (e ** 2).sum(1) + (z ** 2).sum(1)


def run(buses, steps=3000, seed=0, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    act = [b - 1 for b in buses]; idx = act + [n + i for i in act]; k = len(idx)
    q = qc.certify(buses); A = qc.jacobian_full()[np.ix_(idx, idx)]
    P = solve_continuous_lyapunov((A + 0.5 * BETA * np.eye(k)).T, -np.eye(k)); P = 0.5 * (P + P.T)
    V = V_net(P, q["rho"], k)
    xs = torch.tensor(qc.xstar, dtype=torch.float64).reshape(1, -1)
    half = torch.tensor([qc.HALF[0]] * len(act) + [qc.HALF[1]] * len(act))

    def F(e):
        e = e.requires_grad_(True) if not e.requires_grad else e
        X = xs.repeat(e.shape[0], 1).clone(); X[:, idx] = X[:, idx] + e
        f = dyn(X, ctrl(X))[:, idx]
        v = V(e)
        g = torch.autograd.grad(v.sum(), e, create_graph=True)[0]
        return -((g * f).sum(1) + BETA * v), v

    def box_samples(N, scale=1.0):
        return (torch.rand(N, k) * 2 - 1) * half * scale

    def boundary_samples(N):
        e = box_samples(N); f = torch.randint(0, k, (N,)); sgn = torch.randint(0, 2, (N,)) * 2 - 1
        e[torch.arange(N), f] = sgn * half[f]; return e

    def pgd_viol(N=512, it=40):
        e = box_samples(N, 0.6).requires_grad_(True); opt = torch.optim.Adam([e], lr=0.01)
        for _ in range(it):
            opt.zero_grad(); f, v = F(e); (f + 10 * torch.relu(v - 1)).sum().backward(); opt.step()
            with torch.no_grad(): e.data = torch.max(torch.min(e.data, half), -half)
        return e.detach()

    opt = torch.optim.Adam(V.parameters(), lr=float(os.environ.get("E14_LR", 2e-3)))
    alpha = float(q["min_extent_frac_of_half"]) * 0.8
    hist = []; t0 = time.time()
    for it in range(steps):
        eb = box_samples(2048, min(1.0, alpha * 1.5))
        if it % 10 == 0:
            ep = pgd_viol()
        e = torch.cat([eb, ep])
        f, v = F(e)
        inside = (v < 1).double()
        l_dec = (inside * torch.relu(-f + 1e-3)).mean()
        l_in = torch.relu(1.2 - V(boundary_samples(1024))).mean()
        l_grow = torch.relu(V(box_samples(1024, alpha)) - 0.9).mean()
        loss = 100 * l_dec + 10 * l_in + l_grow
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0:
            with torch.no_grad():
                grow_ok = float((V(box_samples(8192, alpha)) < 1).double().mean())
            if l_dec.item() < 1e-7 and l_in.item() < 1e-7 and grow_ok > 0.999:
                alpha = min(1.0, alpha * 1.05)
            hist.append(dict(it=it, alpha=alpha, l_dec=l_dec.item(), l_in=l_in.item(), l_grow=l_grow.item(), grow_ok=grow_ok))
            if log: print(json.dumps(dict(buses=buses, **hist[-1], sec=round(time.time() - t0))), flush=True)
    # final estimate: largest alpha with its box inside {V<1}, and a PGD hunt for violations inside {V<1}
    with torch.no_grad():
        alphas = np.linspace(0.02, 1.0, 50)
        fits = [float((V(box_samples(20000, a)) < 1).double().mean()) for a in alphas]
    a_fit = max([a for a, fr in zip(alphas, fits) if fr >= 0.9999] or [0.0])
    worst = 1e9
    for r in range(8):
        e = pgd_viol(2048, 150); f, v = F(e)
        m = v < 1
        if m.any(): worst = min(worst, float(f[m].min()))
    out = dict(buses=buses, dim=k, quad_min_extent=q["min_extent_frac_of_half"], quad_geo_extent=q["box_volume_share"] ** (1 / k),
               alpha_box_inside_sublevel=float(a_fit), pgd_min_F_inside=worst, pgd_violation_found=bool(worst < 0),
               steps=steps, seconds=round(time.time() - t0))
    return out, V


if __name__ == "__main__":
    buses = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4, 5, 9]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    out, V = run(buses, steps, log=True)
    print(json.dumps(out), flush=True)
    os.makedirs(os.path.join(ROOT, "results", "e14"), exist_ok=True)
    tag = "_".join(map(str, buses))
    json.dump(out, open(os.path.join(ROOT, "results", "e14", f"roa_{tag}.json"), "w"), indent=1)
    torch.save(V.state_dict(), os.path.join(ROOT, "results", "e14", f"roa_{tag}.pt"))
