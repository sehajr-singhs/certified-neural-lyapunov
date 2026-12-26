"""E13b: a sound quadratic ROA certificate for the lossy NE39 slices, in closed form, at any dimension.

Slice: active generators vary, the rest are pinned at x* (the same slice convention as every rung). e = x - x* on the
active coordinates (delta_a, omega_a). Dynamics (src/dynamics.py) with the droop controller u = sat(coff * omega):
    delta_i' = 2 pi omega_i
    M_i omega_i' = Pm_i - u_i - sum_j F_ij sin(d_i - d_j) - sum_j G_ij (cos(d_i - d_j) - [i==j])
Near x* the droop is unsaturated (checked below), so  f_a(x) = A e + r(e)  with A the Jacobian on the active block and
the remainder only in the omega rows:
    |r_i| <= (1 / (2 M_i)) sum_j (|F_ij| + |G_ij|) (e_di - e_dj)^2        (|sin/cos(a+h) - first order| <= h^2/2)
with e_dj = 0 for pinned j. Using (e_di - e_dj)^2 <= 2|e|^2 for active j and <= |e|^2 for pinned j:
    ||r|| <= a |e|^2,  a = sqrt(sum_i (sum_j (|F_ij|+|G_ij|) c_j / (2 M_i))^2),  c_j = 2 if j active else 1.
Prop 2 (the decrease condition with rate beta) for V = e^T P e:  F(x) = -(dV/dt + beta V) >= 0. With
    (A + beta/2 I)^T P + P (A + beta/2 I) = -Q,
    dV/dt + beta V = -e^T Q e + 2 e^T P r <= -lam_min(Q)|e|^2 + 2 ||P|| a |e|^3,
so F >= 0 whenever |e| <= r* = lam_min(Q) / (2 ||P|| a), and the sublevel set {V <= rho}, rho = lam_min(P) r*^2,
is certified (V decreases at rate beta inside it, so it is invariant and every state in it converges to x*).
Extra checks: the droop stays unsaturated on the set (|coff_i omega_i| <= max_action_i), and the set lies inside the
operating box x* +/- (0.3 rad, 0.4 Hz) per generator, so it is comparable with the neural rungs.
Sound up to floating point; every quantity is computed in float64 and the margins are reported.
"""
import itertools, json, os, sys
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_system

s = load_system()
n, M, F, G, coff, umax = s["n"], s["M"], s["F"], s["G"], s["linear_coff"], s["max_action"]
xstar = np.load(os.path.join(ROOT, "results", "equilibrium_seed0.npy")).reshape(-1)
d0 = xstar[:n]
BETA = 1.0
HALF = (0.3, 0.4)


def jacobian_full():
    """Jacobian of f at x* (droop unsaturated): rows [delta; omega], cols [delta; omega]."""
    J = np.zeros((2 * n, 2 * n))
    J[:n, n:] = 2 * np.pi * np.eye(n)
    dij = d0[:, None] - d0[None, :]
    # d/dd_k of -sum_j F_ij sin(d_i-d_j) - sum_j G_ij cos(d_i-d_j)
    C = F * np.cos(dij) - G * np.sin(dij)          # coefficient of (dd_i - dd_j)
    for i in range(n):
        for k in range(n):
            if k == i:
                J[n + i, i] = -(C[i].sum() - C[i, i]) / M[i]
            else:
                J[n + i, k] = C[i, k] / M[i]
    J[n:, n:] = -np.diag(coff / M)
    return J


def certify(buses, Q_scale=None):
    act = [b - 1 for b in buses]
    idx = act + [n + i for i in act]               # active coordinates in the full state
    J = jacobian_full()
    A = J[np.ix_(idx, idx)]
    k = len(idx)
    shift = A + 0.5 * BETA * np.eye(k)
    eig = np.linalg.eigvals(shift)
    if np.max(eig.real) >= 0:
        return dict(buses=buses, dim=k, ok=False, reason="A + beta/2 I not Hurwitz on this slice", max_real=float(np.max(eig.real)))
    Q = np.eye(k) if Q_scale is None else np.diag(Q_scale)
    P = solve_continuous_lyapunov(shift.T, -Q)
    P = 0.5 * (P + P.T)
    lamP = np.linalg.eigvalsh(P); lamQ = np.linalg.eigvalsh(Q)
    w = np.abs(F) + np.abs(G)
    c = np.ones(n); c[act] = 2.0
    a = np.sqrt(sum((sum(w[i, j] * c[j] for j in range(n) if j != i) / (2 * M[i])) ** 2 for i in act))
    r_star = lamQ.min() / (2 * lamP.max() * a)
    rho = lamP.min() * r_star ** 2
    Pinv = np.linalg.inv(P)
    ext = np.sqrt(rho * np.diag(Pinv))             # max |e_k| over the ellipsoid {e^T P e <= rho}
    half = np.array([HALF[0]] * len(act) + [HALF[1]] * len(act))
    # droop saturation on the set: |coff_i omega_i| <= umax_i, with |omega_i - omega_i*| <= ext and omega_i* = 0 at x*
    om_star = xstar[n:][act]
    sat_ok = bool(np.all(np.abs(coff[act]) * (np.abs(om_star) + ext[len(act):]) <= umax[act]))
    # volume of the ellipsoid as a share of the operating box
    from math import gamma, pi
    vol_ell = (pi ** (k / 2) / gamma(k / 2 + 1)) * np.sqrt(np.prod(rho / lamP_full(P)))
    vol_box = np.prod(2 * half)
    return dict(buses=buses, dim=k, ok=True, rho=float(rho), r_star=float(r_star), a=float(a),
                max_extent_frac_of_half=float(np.max(ext / half)), min_extent_frac_of_half=float(np.min(ext / half)),
                inside_box=bool(np.all(ext <= half)), droop_unsaturated=sat_ok,
                box_volume_share=float(vol_ell / vol_box), lam_min_P=float(lamP.min()), lam_max_P=float(lamP.max()))


def lamP_full(P):
    return np.linalg.eigvalsh(P)


if __name__ == "__main__":
    out = []
    ladders = {2: [[5]], 4: [[5, 9]], 6: [[4, 5, 9]], 8: [[4, 5, 8, 9]],
               10: [sorted([4, 5, 8, 9, b]) for b in (2, 3, 6, 7)] + [[1, 4, 5, 8, 9], [4, 5, 8, 9, 10]],
               20: [list(range(1, 11))]}
    for dim, sets in ladders.items():
        for b in sets:
            r = certify(b)
            out.append(r)
            if r["ok"]:
                print(f"{dim:>2}-D buses {b}: certified rho={r['rho']:.3e}, radius |e|<={r['r_star']:.4f}, extent {r['min_extent_frac_of_half']:.4f}-{r['max_extent_frac_of_half']:.4f} of half-width, "
                      f"inside box {r['inside_box']}, droop unsaturated {r['droop_unsaturated']}, box volume share {r['box_volume_share']:.2e}")
            else:
                print(f"{dim:>2}-D buses {b}: NOT certifiable this way ({r['reason']}, max real {r['max_real']:.3f})")
    os.makedirs(os.path.join(ROOT, "results", "e13"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "e13", "quad_cert.json"), "w"), indent=1)
